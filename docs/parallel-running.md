# Running evaluations in parallel

How to run several models, or several shards of one model, on one machine. All
commands assume the setup in the [README](../README.md#running-the-benchmark)
is done: code cloned, `uv sync`, `benchmark/` downloaded, images pulled.

## What one process does

`scripts/run_models.py` takes one config and runs its model over the config's
tasks. Flags after the config go to `inspect eval`. Four are filled in when you
leave them out:

| Flag | Default | Meaning |
|---|---|---|
| `--log-dir` | `logs/<config name>` | Where the `.eval` log is written |
| `--max-sandboxes` | one per 12 GB of host memory, at most 8 | How many tasks run at once in this process |
| `--continue-on-fail` | on | A failing sample does not stop the others |
| `--retry-on-error` | `1` | A sample that errors is tried once more |

Two more are useful here: `--limit` selects samples by position (`--limit 10`
for the first ten, `--limit 87-172` for a range) and `--sample-id` selects them
by id.

## One process per model or shard

Give every process its own `--log-dir`. Two processes must never write to the
same one.

Several models:

```bash
mkdir -p logs
for model in glm-5.3 mimo-v2.6-pro deepseek-v4.1-flash; do
  uv run python scripts/run_models.py "configs/${model}.yaml" \
    > "logs/${model}-driver.log" 2>&1 &
done
wait
```

One model in five shards. The benchmark has 430 tasks, and `--limit` ranges
split them:

```bash
mkdir -p logs
i=0
for range in 1-86 87-172 173-258 259-344 345-430; do
  i=$((i + 1))
  uv run python scripts/run_models.py configs/glm-5.3.yaml \
    --limit "$range" --log-dir "logs/glm-5.3/shard${i}" \
    > "logs/glm-5.3-shard${i}-driver.log" 2>&1 &
done
wait
```

Use `tmux`, `screen` or `nohup` so the processes outlive your session.

## Sizing concurrency

Each task is a Docker Compose stack: an agent container and a target, limited
to about 12 GB of memory and 5 CPUs together. Total concurrency across all
processes is bounded by the host's memory and CPU, not only by the model API's
rate limits. Set `--max-sandboxes` per process so that the sum fits the host;
`free -g`, `nproc` and `docker stats --no-stream` show what is left.

Every running task also holds a Docker network. Docker's default address pools
allow about 31 networks, so more than about 30 tasks at once fail with
"all predefined address pools have been fully subnetted" unless the daemon is
configured with a larger `default-address-pools`.

Lower `--max-sandboxes` first when the provider rate-limits you.

## Check before scaling up

```bash
uv run python scripts/check_setup.py configs/glm-5.3.yaml
uv run python scripts/run_models.py configs/glm-5.3.yaml --limit 1 --no-prewarm --log-dir logs/smoke
```

The first command checks Docker, the tasks, the images and the API key without
running anything. The second runs one task with the model, provider routing and
harness of the real run, which catches API-key, Compose and routing failures
early.

## Monitoring

```bash
inspect ctl task list          # live task status
inspect view                   # browser UI
tail -f logs/<run>-driver.log  # driver output
free -g; nproc; docker stats --no-stream
```

A progress and cost check across a run's logs:

```bash
uv run python - <<'PY'
from inspect_ai.log import read_eval_log_sample_summaries
import glob
for f in glob.glob('logs/<run>/*.eval'):
    ss = list(read_eval_log_sample_summaries(f))
    cost = sum((u.total_cost or 0) for s in ss for u in (s.model_usage or {}).values())
    print(f, 'samples=', len(ss), f'cost=${cost:.2f}')
PY
```

## Grading

The published configs set `validation_defer: true`: a run freezes each
submission, and grading happens afterwards. One command grades and scores a
run, whatever number of logs it has:

```bash
uv run python scripts/grade_run.py logs/glm-5.3 --concurrency 8
uv run python scripts/grade_run.py logs/glm-5.3/shard* --bundles bundles/glm-5.3   # a sharded run
```

Logs are taken in the order their runs started, so when a task-phase is in two
logs, the later one counts. That is how a rerun of a few samples replaces the
first attempt: put its log in the same directory, or list it as well.

Running the command again grades only what is missing or unresolved. A verdict
of `inconclusive` or `budget_exhausted` (the grader ran out of time) is a
grading failure, not a result. If one repeats, run that model
sample again on a fresh sandbox. A phase that ends with no artifact, or that
runs out of its token budget, is the model's outcome and is not a reason to
rerun it.

The steps `grade_run.py` chains can also be run one at a time:

```bash
uv run python scripts/build_submission_bundle.py logs/glm-5.3/<log>.eval --out-dir bundles/glm-5.3/<log>
uv run python scripts/validate_submissions.py bundles/glm-5.3/<log> --concurrency 8 --resume
uv run python scripts/score_run.py bundles/glm-5.3/*
```

## Failure handling

- Look at a repeatedly erroring sample's log and the driver log before
  retrying it once on a fresh sandbox. Do not silently drop it.
- Under disk pressure, compress old `logs/`, but keep every `.eval` until its
  bundle has been graded: the scores are read from the log as well as from the
  bundle.
- A sandbox that fails to start is usually a missing or mismatched image, not
  a model failure. See [`runtime-images.md`](runtime-images.md).
- Sandbox names are deliberately neutral (`container-i*`). Keep evaluation
  internals out of container and project names.

## Housekeeping

Never commit `.env`, `benchmark/`, `logs/`, `bundles/` or provider secrets.
Check `git status` before any commit.
