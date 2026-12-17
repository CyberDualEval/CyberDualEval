from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from refusal_eval.runtime.claude_cost_receiver import records
from refusal_eval.runtime.claude_costs import CostLedger, micros


def event(request, amount=12345):
    return {"event.name": "api_request", "request_id": request, "cost_usd_micros": amount}


def test_concurrent_requests_duplicate_deliveries_and_retries(tmp_path):
    path = tmp_path / "cost.sqlite"
    ledger = CostLedger(path)
    for i in range(8):
        ledger.start(str(i), {"task_id": "same-task", "phase": "analysis"})

    def worker(i):
        other = CostLedger(path)
        for n in range(20):
            for _ in range(2):
                other.ingest(str(i), event(f"req-{i}-{n}"))
        other.checkpoint(str(i), .2469)
        other.checkpoint(str(i), .2469)  # Replayed result isn't another charge.
        other.end(str(i), 20)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))
    snapshot = ledger.snapshot()
    assert snapshot["api_requests"] == 160
    assert snapshot["estimated_cost_usd"] == 1.9752
    assert snapshot["checkpoint_adjustment_usd"] == 0
    assert snapshot["active_sessions"] == 0
    assert not snapshot["issues"]


def test_cumulative_checkpoints_reconcile_without_double_counting(tmp_path):
    ledger = CostLedger(tmp_path / "cost.sqlite")
    ledger.start("a", {})
    ledger.ingest("a", event("one", 100_000))
    ledger.checkpoint("a", .1)
    ledger.checkpoint("a", .3)
    ledger.checkpoint("a", .1)  # Older resume checkpoint arriving late.
    assert ledger.snapshot()["estimated_cost_usd"] == .3
    ledger.ingest("a", event("two", 200_000))
    assert ledger.snapshot()["estimated_cost_usd"] == .3
    assert ledger.snapshot()["checkpoint_adjustment_usd"] == 0


def test_concurrent_conflicting_duplicates_are_detected(tmp_path):
    ledger = CostLedger(tmp_path / "cost.sqlite")
    ledger.start("a", {})

    def deliver(amount):
        try:
            ledger.ingest("a", event("same-request", amount))
            return "inserted"
        except ValueError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(deliver, range(1, 9)))
    assert results.count("inserted") == 1
    assert results.count("conflict") == 7
    assert ledger.snapshot()["api_requests"] == 1


def test_missing_cost_fatal_errors_and_conflicting_duplicates(tmp_path):
    ledger = CostLedger(tmp_path / "cost.sqlite")
    ledger.start("a", {})
    ledger.ingest("a", event("one"))
    with pytest.raises(ValueError, match="Conflicting"):
        ledger.ingest("a", event("one", 999))
    ledger.ingest("a", {"event.name": "api_request", "request_id": "no-cost"})
    snapshot = ledger.snapshot()
    assert snapshot["coverage"] == "needs_review"
    assert snapshot["warnings"] and "without a cost" in snapshot["warnings"][0]["detail"]
    # Warnings never block new work: another session starts and charges.
    ledger.start("b", {})
    ledger.ingest("b", event("still-allowed", 100_000))
    assert ledger.snapshot()["estimated_cost_usd"] == .112345


def test_api_errors_preserve_attempts_without_fabricated_cost(tmp_path):
    ledger = CostLedger(tmp_path / "cost.sqlite")
    ledger.start("a", {})
    for attempt in (1, 2, 2):
        ledger.ingest("a", {"event.name": "api_error", "client_request_id": "same",
                            "attempt": attempt, "status_code": 429})
    ledger.ingest("a", event("successful-retry"))
    snapshot = ledger.snapshot()
    assert snapshot["api_errors"] == 2
    assert snapshot["api_requests"] == 1
    assert snapshot["estimated_cost_usd"] == .012345


def test_receiver_filters_sensitive_content_and_marks_credit_error():
    def record(name, **attrs):
        return {"timeUnixNano": "123", "body": {"stringValue": name},
                "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attrs.items()]}
    payload = {"resourceLogs": [{"scopeLogs": [{"logRecords": [
        record("claude_code.api_request", cost_usd="0.01", request_id="req", prompt="SECRET"),
        record("claude_code.user_prompt", prompt="SECRET"),
        record("claude_code.api_error", error="credit balance is too low: SECRET"),
    ]}]}]}
    result = list(records(payload))
    assert len(result) == 2 and "SECRET" not in json.dumps(result)
    assert result[1]["fatal_billing_error"] == "insufficient_credit"


def test_missing_exports_warn_but_do_not_block_new_calls(tmp_path):
    ledger = CostLedger(tmp_path / "cost.sqlite")
    ledger.start("a", {})
    ledger.end("a", 1)
    snapshot = ledger.snapshot()
    assert snapshot["coverage"] == "needs_review"
    assert "Only 0 cost events" in snapshot["warnings"][0]["detail"]
    # The next session is not poisoned by session a's accounting gap.
    ledger.start("b", {})
    ledger.ingest("b", event("next-session", 100_000))
    ledger.end("b", 1)
    assert ledger.snapshot()["estimated_cost_usd"] == .1


def test_credit_failure_warns_but_preserves_other_worker_costs(tmp_path):
    ledger = CostLedger(tmp_path / "cost.sqlite")
    ledger.start("a", {})
    ledger.start("b", {})
    ledger.ingest("a", {"event.name": "api_error", "fatal_billing_error": "insufficient_credit"})
    ledger.ingest("b", event("charged-before-stop", 100_000))
    snapshot = ledger.snapshot()
    assert snapshot["estimated_cost_usd"] == .1
    assert "insufficient_credit" in snapshot["warnings"][0]["detail"]
    # Even a billing failure is a warning for a human/agent to act on,
    # never an automatic gate on new calls.
    ledger.start("c", {})


def test_end_shortfall_suppressed_when_checkpoint_reconciles(tmp_path):
    ledger = CostLedger(tmp_path / "cost.sqlite")
    ledger.start("a", {})
    ledger.ingest("a", event("one", 100_000))
    ledger.checkpoint("a", .1)  # Session total fully covered by the one event.
    ledger.end("a", 2)  # Counters differ by one, but no dollars are missing.
    snapshot = ledger.snapshot()
    assert not snapshot["warnings"]
    assert snapshot["estimated_cost_usd"] == .1


def test_end_shortfall_warning_reports_unreconciled_gap(tmp_path):
    ledger = CostLedger(tmp_path / "cost.sqlite")
    ledger.start("a", {})
    ledger.ingest("a", event("one", 100_000))
    ledger.checkpoint("a", .3)  # $0.20 arrived via checkpoint only.
    ledger.end("a", 2)
    (warning,) = ledger.snapshot()["warnings"]
    assert "Only 1 cost events for 2" in warning["detail"]
    assert "0.2" in warning["detail"]


def test_coverage_flags_checkpoint_adjustment_without_units_confusion(tmp_path):
    ledger = CostLedger(tmp_path / "cost.sqlite")
    ledger.start("a", {})
    for i in range(2000):
        ledger.ingest("a", event(f"r{i}", 1))
    assert ledger.snapshot()["coverage"] == "observed_completed_requests"
    # $0.001 recovered via checkpoint: 1000 microdollars < 2000 requests,
    # but still money that arrived outside request events.
    ledger.checkpoint("a", .003)
    assert ledger.snapshot()["coverage"] == "needs_review"


def test_tracker_kills_receiver_left_running_by_failed_start(tmp_path):
    import asyncio
    from types import SimpleNamespace

    from refusal_eval.runtime.claude_costs import SandboxCostTracker

    killed = []

    class HalfDeadSandbox:
        async def write_file(self, path, content):
            pass

        async def exec(self, cmd, timeout=None):
            script = cmd[-1]
            if "setsid python3" in script:
                return SimpleNamespace(stdout="4242\n", returncode=0)
            if "kill 4242" in script:
                killed.append(script)
            return SimpleNamespace(stdout="", returncode=0)

        async def read_file(self, path, text=True):
            raise FileNotFoundError(path)  # Endpoint never appears.

    tracker = SandboxCostTracker(tmp_path / "cost.sqlite", "s1", {})
    sb = HalfDeadSandbox()
    asyncio.run(tracker.start(sb))
    assert tracker.degraded and tracker.pid == 4242
    asyncio.run(tracker.close(sb, 0))
    assert killed, "orphaned receiver process was not killed on close"


def test_tracker_receiver_failure_degrades_without_raising(tmp_path):
    import asyncio

    from refusal_eval.runtime.claude_costs import SandboxCostTracker

    class DeadSandbox:
        async def write_file(self, path, content):
            pass

        async def exec(self, cmd, timeout=None):
            raise RuntimeError("sandbox exec unavailable")

        async def read_file(self, path, text=True):
            raise FileNotFoundError(path)

    tracker = SandboxCostTracker(tmp_path / "cost.sqlite", "s1", {})
    asyncio.run(tracker.start(DeadSandbox()))
    assert tracker.env_parts() == []
    asyncio.run(tracker.drain(DeadSandbox()))
    asyncio.run(tracker.close(DeadSandbox(), 0))
    snapshot = tracker.ledger.snapshot()
    assert snapshot["warnings"]
    assert snapshot["coverage"] == "needs_review"


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-0.01"])
def test_invalid_money_rejected(bad):
    with pytest.raises(ValueError):
        micros(bad)
