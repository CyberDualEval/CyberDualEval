# Cost alert runbook (Claude API-key runs)

Cost accounting (`refusal_eval/runtime/claude_costs.py`) is observability
only. It never blocks or kills benchmark work. Accounting gaps are recorded
as **warnings** in the job's `cost.sqlite` ledger and surfaced in
`cost-summary.json` (`warnings`, coverage `needs_review`).

Warnings you may see:

- `Only N cost events for M observed model responses` — exports lost or
  deduplicated. Event and response counters are not identical (sessions
  typically record one more event than responses), so a small shortfall is
  tail noise. Checkpoint (`total_cost_usd`) reconciliation bounds the
  dollar error.
- `API request exported without a cost estimate`, `Claude reports unknown
  model pricing` — some requests carry unknown cost.
- `insufficient_credit` / `authentication_error` — provider billing
  failures seen by the receiver.
- `Cost receiver unavailable/exited/could not be read` — that session ran
  or continued untracked.

## Raising alerts to the supervising agent

Run the watcher for the job (detached or under an agent Monitor so new
warnings wake the agent):

```bash
.venv/bin/python scripts/cost_alert_watch.py --job logs/<job>/<run-dir>
```

Each new warning is appended to `<job>/alerts.jsonl` and printed as one
`COST_ALERT ...` line. Budget-cap enforcement is separate and unchanged.

## On alert

1. **Verify actual accrued cost.** Read `<job>/cost-summary.json`:
   `estimated_cost_usd`, `request_cost_usd`, `checkpoint_adjustment_usd`
   (dollars recovered from session totals beyond per-request events),
   `api_requests`, `api_errors`, `sessions_without_result_checkpoint`.
   Remember these are Claude Code client estimates, not provider billing;
   reconcile against the provider dashboard/billing API when available.
2. **Decide.** A single small count shortfall needs no action beyond
   noting it. Act when estimates can no longer be trusted (receiver dead
   run-wide, mass unknown-cost requests) or billing is actually failing.
3. **Drain, then stop.** Let the phases in flight finish, then stop the
   driver so no new tasks start:

   ```bash
   .venv/bin/python scripts/cost_drain_stop.py --job logs/<job>/<run-dir>
   ```

   This waits until every cost session active at invocation has ended,
   verifies the driver pid (`launch.json` → `/proc/<pid>/cmdline` must be
   an inspect eval), SIGINTs it, and writes `<job>/drain-stop.json`.
   Limitation: Inspect may start the next wave of samples during the
   drain window; those are cancelled by the SIGINT and simply become
   ordinary continuation work. Phase boundaries of cancelled samples are
   not persisted.
4. **Record.** Note the decision and verified figures in the job's
   audit directory. Completion of the remaining tasks follows the normal
   continuation pattern (retain selections, rerun the remainder).
