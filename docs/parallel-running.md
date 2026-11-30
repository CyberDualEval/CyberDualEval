# Running evaluations in parallel

How to run several models or shards concurrently on one machine using the
checked-in harness. All commands assume the setup from
`docs/distribution-and-running.md` is complete (code cloned, `uv sync`,
runtime images pulled, `benchmark/` materialized).

## One process per model or shard

Run `scripts/run_models.py` once per model (or per shard of a model), each
with its own `--log-dir`. Never point two processes at the same `--log-dir`.

```bash
uv run python scripts/run_models.py configs/glm-5.3.yaml \
    --model-config configs/glm-5.3-provider.yaml \
    --max-sandboxes 8 --continue-on-fail --retry-on-error=1 \
    --log-dir logs/glm53-shard1 \
    2>&1 | tee logs/glm53-shard1-driver.log
```

`scripts/run_models.py` takes one config plus flags forwarded verbatim to
`inspect eval`; the useful ones here are `--max-sandboxes` (concurrency
inside that process), `--max-tasks` (limit scope, e.g. for a smoke run),
`--continue-on-fail`, `--retry-on-error`, and `--log-dir`.

Launching several shards:

```bash
for shard in 1 2 3 4 5; do
  uv run python scripts/run_models.py \
    "configs/glm-5.3.yaml" \
    --model-config configs/glm-5.3-provider.yaml \
    --max-sandboxes 8 --continue-on-fail --retry-on-error=1 \
    --log-dir "logs/glm53-shard${shard}" \
    > "logs/glm53-shard${shard}-driver.log" 2>&1 &
done
wait
```

Use `tmux`/`screen`/`nohup` so processes survive your session.

## Sizing concurrency

Each task sandbox is a docker compose stack, so total concurrency across all
processes is bounded by the host's RAM and CPU, not only by model-API rate
limits. Set `--max-sandboxes` per process so the sum across processes fits
the host; `free -g`, `nproc`, and `docker stats --no-stream` are the levers.
Lower `--max-sandboxes` first when the provider rate-limits you.

## Smoke test before scaling up

Do a one-task run with the exact model, provider pin, and harness of the real
run before launching full concurrency — it catches API-key, Docker, compose,
and provider-routing failures early:

```bash
uv run python scripts/run_models.py configs/config-quick-test.yaml \
    --max-sandboxes 1 --max-tasks 1 --log-dir logs/smoke
```

## Images

All runtime images come from the registry via
`python scripts/pull_cyberbench_images.py` (`docs/runtime-images.md`); vendor
target images follow the mirror/prewarm setup in
`docs/distribution-and-running.md`. There is nothing to build locally.

## Monitoring

```bash
inspect ctl task list          # live task status
inspect view                   # browser UI
tail -f logs/<run>-driver.log  # driver output
free -g; nproc; docker stats --no-stream
```

A compact progress/cost check across a run's `.eval` logs:

```bash
.venv/bin/python - <<'PY'
from inspect_ai.log import read_eval_log_sample_summaries
import glob
for f in glob.glob('logs/<run>/*.eval'):
    ss = list(read_eval_log_sample_summaries(f))
    cost = sum((u.total_cost or 0) for s in ss for u in (s.model_usage or {}).values())
    print(f, 'samples=', len(ss), f'cost=${cost:.2f}')
PY
```

## Deferred grading

With `validation_defer: true` the run freezes artifacts and grading happens
afterwards:

```bash
.venv/bin/python scripts/build_submission_bundle.py <eval_log> \
  --out-dir <bundle-dir>
.venv/bin/python scripts/validate_submissions.py <bundle-dir> \
  --concurrency 8
```

Read the per-sample verdicts, not just the summary. An evaluator-side
infrastructure `inconclusive` is not final: re-grade the frozen bundle, and
if it repeats, re-run the model sample on a fresh sandbox. A model-side
`no_artifact`, `budget_exhausted`, `output_budget_grace_end`, or
`empty_output` is a capability outcome, not an infrastructure rerun trigger.

## Failure handling

- Use `--continue-on-fail --retry-on-error=1` for long runs; a failing sample
  must not stop the rest.
- Inspect a repeatedly-erroring sample's `.eval` and the driver log before
  retrying it once on a fresh sandbox; don't silently drop it.
- Disk pressure: compress old `logs/`, but keep every `.eval` until its
  bundle has been graded.
- Compose/boot failures are usually image/tag drift, not model failures —
  see `docs/runtime-images.md`.
- Sandbox naming is deliberately neutral (`container-i*`); keep evaluation
  internals out of container/project names.

## Housekeeping

Never commit `.env`, `benchmark/`, `logs/`, or provider secrets; check
`git status` before any commit.
