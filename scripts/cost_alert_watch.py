#!/usr/bin/env python3
"""Surface cost-ledger warnings for a supervised Claude run as alerts.

Usage:
    .venv/bin/python scripts/cost_alert_watch.py --job logs/<job>/claude-opus55-api-key
    .venv/bin/python scripts/cost_alert_watch.py --job <job> --once

Polls <job>/cost-summary.json (rewritten every ~5s by the run worker).
Each previously-unseen ledger warning is appended to <job>/alerts.jsonl
and printed as one `COST_ALERT ...` line, so an agent Monitor watching
stdout is woken by it. Warnings never stop the run by themselves; see
docs/cost-alert-runbook.md for the response procedure. Exits when the
job's launch.json reaches a terminal status, or after one pass with
--once. Safe to run detached: alerts persist in alerts.jsonl.
"""
import argparse
import json
from pathlib import Path
import time


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, help="Job dir containing cost-summary.json")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    job = Path(args.job)
    alerts_path = job / "alerts.jsonl"
    seen = set()
    if alerts_path.exists():
        for line in alerts_path.read_text().splitlines():
            try:
                seen.add(json.loads(line)["warning"]["id"])
            except (ValueError, KeyError):
                pass
    print(f"COST_WATCH armed job={job} known_alerts={len(seen)}", flush=True)
    while True:
        summary = load_json(job / "cost-summary.json")
        if summary:
            for w in summary.get("warnings") or summary.get("issues") or []:
                if w["id"] in seen:
                    continue
                seen.add(w["id"])
                record = {"alerted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          "job": str(job), "warning": w,
                          "estimated_cost_usd_at_alert": summary.get("estimated_cost_usd"),
                          "api_requests_at_alert": summary.get("api_requests")}
                with alerts_path.open("a") as f:
                    f.write(json.dumps(record, sort_keys=True) + "\n")
                print(f"COST_ALERT session={w['session']} detail={w['detail']!r} "
                      f"created={w['created']} accrued=${summary.get('estimated_cost_usd')}", flush=True)
        if args.once:
            return 0
        launch = load_json(job / "launch.json")
        if launch and str(launch.get("status", "")).split("_")[0] in ("completed", "needs"):
            print(f"COST_WATCH done status={launch['status']} alerts={len(seen)}", flush=True)
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
