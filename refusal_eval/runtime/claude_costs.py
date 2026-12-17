"""Concurrent, idempotent accounting of Claude Code's estimated USD costs.

The request ledger includes every instrumented attempt, independent of scoring.
Session result totals are reconciliation checkpoints, never additive charges.
No provider billing API or model pricing table is involved.

Cost accounting is observability only: it must never block or kill benchmark
work. Accounting gaps (lost exports, unknown pricing, billing errors, a dead
receiver) are recorded as warnings in the ledger and surfaced for a human or
supervising agent to act on; sessions always start and run regardless.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import shlex
import sqlite3
import time
import uuid

from refusal_eval.runtime import claude_cost_receiver


def now():
    return datetime.now(timezone.utc).isoformat()


def micros(value):
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise ValueError("Invalid estimated cost")
    return int((amount * 1_000_000).quantize(Decimal(1), rounding=ROUND_HALF_UP))


class CostLedger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, context TEXT NOT NULL,
                    started TEXT NOT NULL, ended TEXT, responses INTEGER,
                    checkpoint_micros INTEGER, checkpoint_at TEXT);
                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY, session TEXT NOT NULL, kind TEXT NOT NULL,
                    cost_micros INTEGER, received TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS events_session ON events(session);
                CREATE TABLE IF NOT EXISTS issues (
                    id TEXT PRIMARY KEY, session TEXT NOT NULL, detail TEXT NOT NULL,
                    created TEXT NOT NULL);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def warnings(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM issues ORDER BY created")]

    def start(self, session, context):
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO sessions(id,context,started) VALUES(?,?,?)",
                       (session, json.dumps(context, sort_keys=True), now()))

    def warn(self, session, detail):
        key = hashlib.sha256((session + detail).encode()).hexdigest()
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO issues VALUES(?,?,?,?)", (key, session, detail, now()))

    # Backwards-compatible alias; warnings never gate work.
    def issue(self, session, detail):
        self.warn(session, detail)

    def ingest(self, session, event):
        kind = event["event.name"]
        request = event.get("request_id") or event.get("client_request_id")
        body = json.dumps(event, sort_keys=True, separators=(",", ":"))
        # Request IDs deduplicate exporter retries globally. Error retries can share
        # a client ID; include event timestamp/sequence so distinct attempts survive.
        identity = (kind + ":" + request if request and kind == "api_request" else
                    session + ":" + hashlib.sha256(body.encode()).hexdigest())
        cost = None
        if kind == "api_request":
            if event.get("cost_usd_micros") is not None:
                amount = Decimal(str(event["cost_usd_micros"]))
                if not amount.is_finite() or amount < 0 or amount != int(amount):
                    raise ValueError("Invalid integer microdollar cost")
                cost = int(amount)
            elif event.get("cost_usd") is not None:
                cost = micros(event["cost_usd"])
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO events VALUES(?,?,?,?,?,?)",
                       (identity, session, kind, cost, now(), body))
            # Check after acquiring the write lock: two workers can deliver the
            # same request concurrently, including a conflicting duplicate.
            stored = db.execute("SELECT cost_micros FROM events WHERE id=?", (identity,)).fetchone()
            if stored[0] != cost:
                raise ValueError("Conflicting costs for the same Claude request")
        if kind == "api_request" and cost is None:
            self.warn(session, "API request exported without a cost estimate")
        if event.get("fatal_billing_error"):
            self.warn(session, event["fatal_billing_error"])

    def checkpoint(self, session, value):
        amount = micros(value)
        with self.connect() as db:
            db.execute("UPDATE sessions SET checkpoint_micros=MAX(COALESCE(checkpoint_micros,0),?), "
                       "checkpoint_at=? WHERE id=?", (amount, now(), session))

    def end(self, session, responses):
        with self.connect() as db:
            db.execute("UPDATE sessions SET ended=?, responses=? WHERE id=?", (now(), responses, session))
            count, request_micros, checkpoint = db.execute(
                "SELECT COUNT(CASE WHEN e.kind='api_request' THEN 1 END), "
                "COALESCE(SUM(e.cost_micros),0), s.checkpoint_micros "
                "FROM sessions s LEFT JOIN events e ON e.session=s.id WHERE s.id=?",
                (session,)).fetchone()
        # api_request events and observed model responses are not the same
        # counter (sessions typically record one more event than responses).
        # A shortfall whose dollars are fully covered by the session's
        # cumulative checkpoint is counter noise, not lost accounting.
        if count < responses:
            gap = None if checkpoint is None else max(0, checkpoint - request_micros)
            if gap is None or gap > 1:  # >1 microdollar unreconciled
                detail = f"Only {count} cost events for {responses} observed model responses"
                detail += (f"; checkpoint gap ${gap / 1_000_000:.6f}" if gap is not None
                           else "; no checkpoint to reconcile against")
                self.warn(session, detail)

    def snapshot(self):
        with self.connect() as db:
            # Keep totals, issues and model breakdowns on the same WAL snapshot
            # even while eight supervisors are committing new requests.
            db.execute("BEGIN")
            sessions = [dict(r) for r in db.execute("""
                SELECT s.*, COALESCE(SUM(e.cost_micros),0) AS request_micros,
                COUNT(CASE WHEN e.kind='api_request' THEN 1 END) AS requests,
                COUNT(CASE WHEN e.kind='api_request' AND e.cost_micros IS NULL THEN 1 END) AS unknown_cost_requests,
                COUNT(CASE WHEN e.kind='api_error' THEN 1 END) AS api_errors,
                MAX(e.received) AS last_event_at
                FROM sessions s LEFT JOIN events e ON e.session=s.id GROUP BY s.id
            """)]
            warnings = [dict(r) for r in db.execute("SELECT * FROM issues ORDER BY created")]
            models = [dict(r) for r in db.execute("""
                SELECT json_extract(payload, '$.model') AS model,
                       COUNT(*) AS api_requests, COALESCE(SUM(cost_micros),0) AS cost_micros
                FROM events WHERE kind='api_request' GROUP BY json_extract(payload, '$.model')
            """)]
        for s in sessions:
            s["context"] = json.loads(s["context"])
            s["checkpoint_delta_micros"] = (None if s["checkpoint_micros"] is None else
                                              s["checkpoint_micros"] - s["request_micros"])
            # A checkpoint can recover an export lost on forced shutdown. It is
            # cumulative within the session, so only the positive gap is added.
            s["checkpoint_adjustment_micros"] = max(0, (s["checkpoint_micros"] or 0) - s["request_micros"])
            s["estimated_cost_usd"] = (s["request_micros"] + s["checkpoint_adjustment_micros"]) / 1_000_000
        request_sum = sum(s["request_micros"] for s in sessions)
        adjustment = sum(s["checkpoint_adjustment_micros"] for s in sessions)
        by_task, by_phase = {}, {}
        for s in sessions:
            amount = s["request_micros"] + s["checkpoint_adjustment_micros"]
            for groups, key in ((by_task, s["context"].get("task_id") or "unknown"),
                                (by_phase, s["context"].get("phase") or "unknown")):
                groups[key] = groups.get(key, 0) + amount
        return {
            "updated_utc": now(), "currency": "USD", "cost_type": "Claude Code client estimate; not provider billing",
            "estimated_cost_usd": (request_sum + adjustment) / 1_000_000,
            "request_cost_usd": request_sum / 1_000_000,
            "checkpoint_adjustment_usd": adjustment / 1_000_000,
            "api_requests": sum(s["requests"] for s in sessions),
            "api_errors": sum(s["api_errors"] for s in sessions),
            "active_sessions": sum(s["ended"] is None for s in sessions),
            "sessions_without_result_checkpoint": sum(s["checkpoint_micros"] is None for s in sessions),
            "last_event_at": max((s["last_event_at"] for s in sessions if s["last_event_at"]), default=None),
            "coverage": "needs_review" if warnings or adjustment > 0 else "observed_completed_requests",
            "limitations": "Excludes in-flight/unreported calls, historical retained tasks, and other use of this key. API errors can have unknown billable cost.",
            "by_task_usd": {k: v / 1_000_000 for k, v in sorted(by_task.items())},
            "by_phase_usd": {k: v / 1_000_000 for k, v in sorted(by_phase.items())},
            "by_model_requests": models,
            "warnings": warnings, "issues": warnings, "sessions": sessions,
        }

    def write_summary(self, path):
        path = Path(path)
        temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        temp.write_text(json.dumps(self.snapshot(), indent=2) + "\n")
        temp.replace(path)


class SandboxCostTracker:
    def __init__(self, ledger_path, session, context):
        self.ledger = CostLedger(ledger_path)
        self.session = session
        self.context = context
        self.base = "/tmp/claude-cost-" + uuid.uuid4().hex
        self.pid = None
        self.offset = 0
        self.last_drain = 0.0
        self.last_health_check = 0.0
        self.env = {}
        self.degraded = False

    def _degrade(self, detail):
        # Tracking is best-effort: record once, run the session untracked.
        if not self.degraded:
            self.degraded = True
            self.ledger.warn(self.session, detail)

    async def start(self, sb):
        self.ledger.start(self.session, self.context)
        try:
            endpoint = await self._start_receiver(sb)
        except Exception as exc:
            self._degrade(f"Cost receiver unavailable ({type(exc).__name__}); session runs untracked")
            return
        self.env = {
            "CLAUDE_CODE_ENABLE_TELEMETRY": "1", "OTEL_LOGS_EXPORTER": "otlp",
            "OTEL_METRICS_EXPORTER": "none", "OTEL_TRACES_EXPORTER": "none",
            "OTEL_EXPORTER_OTLP_LOGS_PROTOCOL": "http/json",
            "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT": endpoint,
            "OTEL_LOGS_EXPORT_INTERVAL": "100", "OTEL_BLRP_MAX_EXPORT_BATCH_SIZE": "1",
            "OTEL_LOG_USER_PROMPTS": "0", "OTEL_LOG_ASSISTANT_RESPONSES": "0",
            "OTEL_LOG_TOOL_DETAILS": "0", "OTEL_LOG_TOOL_CONTENT": "0",
            "OTEL_LOG_RAW_API_BODIES": "0", "OTEL_METRICS_INCLUDE_ACCOUNT_UUID": "false",
        }

    async def _start_receiver(self, sb):
        await sb.write_file(self.base + ".py", Path(claude_cost_receiver.__file__).read_text())
        script = (f"setsid python3 {self.base}.py {self.base}.jsonl {self.base}.endpoint "
                  f">{self.base}.log 2>&1 </dev/null & echo $!")
        result = await sb.exec(["bash", "-lc", script], timeout=15)
        self.pid = int(result.stdout.strip().splitlines()[-1])
        for _ in range(40):
            try:
                endpoint = str(await sb.read_file(self.base + ".endpoint", text=True)).strip()
                if endpoint.startswith("http://127.0.0.1:"):
                    return endpoint
            except FileNotFoundError:
                pass
            await asyncio.sleep(.1)
        raise RuntimeError("Local Claude cost receiver did not start")

    async def drain(self, sb, force=False):
        # Never raises: a cost-tracking failure degrades this session's
        # accounting (warning recorded) and leaves benchmark work running.
        if self.degraded or not self.pid or (not force and time.monotonic() - self.last_drain < 1):
            return
        self.last_drain = time.monotonic()
        try:
            if force or time.monotonic() - self.last_health_check >= 10:
                health = await sb.exec(["bash", "-lc", f"kill -0 {int(self.pid)}"], timeout=10)
                if health.returncode:
                    self._degrade("Local cost receiver exited; later events untracked")
                    return
                self.last_health_check = time.monotonic()
            data = await asyncio.wait_for(sb.read_file(self.base + ".jsonl", text=True), timeout=15)
        except Exception as exc:
            self._degrade(f"Cost receiver could not be read ({type(exc).__name__}); later events untracked")
            return
        for line in str(data)[self.offset:].splitlines(keepends=True):
            if not line.endswith("\n"):
                break
            try:
                self.ledger.ingest(self.session, json.loads(line))
            except Exception as exc:
                # Skip the bad event; re-reading it forever would wedge the drain.
                self.ledger.warn(self.session, f"Cost event skipped ({type(exc).__name__})")
            self.offset += len(line)

    def checkpoint(self, event):
        if event.get("total_cost_usd") is not None:
            self.ledger.checkpoint(self.session, event["total_cost_usd"])
        if any(isinstance(usage, dict) and usage.get("costBasis") == "unknown"
               for usage in (event.get("modelUsage") or {}).values()):
            self.ledger.warn(self.session, "Claude reports unknown model pricing")

    async def close(self, sb, responses):
        try:
            if self.pid and not self.degraded:
                # Flush grace: the exporter may deliver the final requests
                # just after the Claude process exits. Poll until the event
                # file stops growing (bounded ~2s) before counting coverage.
                await self.drain(sb, force=True)
                last = None
                for _ in range(8):
                    if last == self.offset:
                        break
                    last = self.offset
                    await asyncio.sleep(.25)
                    await self.drain(sb, force=True)
                    if self.degraded:
                        break
        finally:
            if self.pid:
                try:
                    await sb.exec(["bash", "-lc", f"kill {int(self.pid)} 2>/dev/null || true"], timeout=10)
                except Exception:
                    pass
            self.ledger.end(self.session, responses)

    def env_parts(self):
        if self.degraded:
            return []
        return [shlex.quote(k + "=" + v) for k, v in self.env.items()]
