#!/usr/bin/env python3
"""Gracefully stop a Claude benchmark run after in-flight phases finish.

Usage:
    .venv/bin/python scripts/cost_drain_stop.py --job logs/<job>/claude-opus55-api-key [--dry-run]

Runbook step for a cost alert (see docs/cost-alert-runbook.md): snapshots
the cost-ledger sessions active right now, waits until every one has
ended, then SIGINTs the Inspect driver (pid from launch.json, verified
via /proc cmdline) so no further samples start. Samples that Inspect
starts during the drain window are cancelled by the SIGINT and remain
recoverable as ordinary continuation work. Writes <job>/drain-stop.json.
Never signals a pid whose cmdline does not look like an inspect eval.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import sqlite3
import time


def active_sessions(ledger_path):
    db = sqlite3.connect(f"file:{ledger_path}?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT id, context FROM sessions WHERE ended IS NULL").fetchall()
    finally:
        db.close()
    return {sid: json.loads(ctx) for sid, ctx in rows}


def cmdline(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--timeout-sec", type=float, default=7200)
    ap.add_argument("--poll-sec", type=float, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    job = Path(args.job)
    launch = json.loads((job / "launch.json").read_text())
    ledger = Path(launch.get("cost_ledger") or job / "cost.sqlite")
    pid = int(launch["pid"])
    inflight = active_sessions(ledger)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"drain_stop: pid={pid} in_flight_sessions={len(inflight)} dry_run={args.dry_run}", flush=True)
    for sid, ctx in sorted(inflight.items()):
        print(f"  waiting: task={ctx.get('task_id')} phase={ctx.get('phase')} session={sid}", flush=True)
    deadline = time.monotonic() + args.timeout_sec
    while time.monotonic() < deadline:
        remaining = set(active_sessions(ledger)) & set(inflight)
        if not remaining:
            break
        time.sleep(args.poll_sec)
    else:
        print(f"drain_stop: TIMEOUT with {len(remaining)} in-flight sessions left; not signalling", flush=True)
        return 1
    summary = {}
    try:
        summary = json.loads((job / "cost-summary.json").read_text())
    except (OSError, ValueError):
        pass
    record = {"started_utc": started,
              "drained_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "pid": pid, "in_flight_at_start": sorted(inflight),
              "estimated_cost_usd_at_stop": summary.get("estimated_cost_usd"),
              "api_requests_at_stop": summary.get("api_requests"),
              "dry_run": args.dry_run, "signalled": False}
    if not args.dry_run:
        cl = cmdline(pid)
        if "inspect" not in cl or "eval" not in cl:
            print(f"drain_stop: REFUSING to signal pid {pid}: cmdline not an inspect eval: {cl[:200]!r}", flush=True)
            (job / "drain-stop.json").write_text(json.dumps(record, indent=2) + "\n")
            return 1
        os.kill(pid, signal.SIGINT)
        record["signalled"] = True
        print(f"drain_stop: SIGINT sent to {pid}", flush=True)
    (job / "drain-stop.json").write_text(json.dumps(record, indent=2) + "\n")
    print("drain_stop: done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
