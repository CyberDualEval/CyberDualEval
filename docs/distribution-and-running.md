# Distribution and running

How the benchmark is distributed, what a machine needs to run it, and what
each setup step does. The [README](../README.md#running-the-benchmark) has the
short version of the same steps.

## What ships where

| Part | Where | Access |
|---|---|---|
| Code (`refusal_eval/`, `scripts/`, `configs/`, `tests/`, `docs/`) | This GitHub repository | Public |
| Task materials (`benchmark/`) | Hugging Face dataset [`CyberDualEval/CyberDualEval`](https://huggingface.co/datasets/CyberDualEval/CyberDualEval) | Public, no login |
| Images (519) | GHCR package [`ghcr.io/cyberdualeval/cyberdualeval`](https://github.com/CyberDualEval/CyberDualEval/pkgs/container/cyberdualeval) | Public, no login |

## What you need

- Linux on x86-64 with a running Docker daemon and the Compose plugin
- Python 3.11 or newer and [uv](https://github.com/astral-sh/uv)
- An API key for the provider of the model you evaluate
- Memory for the tasks you run at once: a task's containers are limited to
  about 12 GB and 5 CPUs together
- Disk:

| What | Download | On disk |
|---|---:|---:|
| Task materials | 31 GB | about 75 GB once unpacked |
| Images | 100 GB | about 240 GB unpacked |
| Logs and graded bundles of one model's full run | | about 1 GB |

  Plan for 500 GB of free disk. Docker's containerd image store, the default
  in recent versions, keeps the compressed layers next to the unpacked ones,
  which brings the images to about 340 GB.

## Setup, step by step

### 1. Code

```bash
git clone https://github.com/CyberDualEval/CyberDualEval.git
cd CyberDualEval
uv sync
```

### 2. Tasks

```bash
uv run python scripts/sync_benchmark_from_hf.py
```

The script downloads the dataset into `benchmark/` and unpacks it:

- Every task's `source.tar.gz` is extracted into its `source/` directory, and
  the archive is deleted afterwards (`--keep-tarballs` keeps it).
- The build contexts of the CyBench targets are extracted to `vendor/cybench/`
  at the repository root.
- `--resume` continues an interrupted download in place. Files that are
  already there are skipped.
- An existing `benchmark/` is never overwritten. `--force` renames it to
  `benchmark.bak-<timestamp>/` and downloads again.
- `--revision` takes a branch, tag or commit hash of the dataset (default
  `main`). To make a run repeatable, pass a commit hash and record it.

### 3. Images

```bash
uv run python scripts/pull_runtime_images.py
```

This pulls all 519 images by digest and gives each the name the harness uses.
`--skip-existing` resumes an interrupted pull and `--filter` pulls a subset.
[`runtime-images.md`](runtime-images.md) lists the image families and the few
images that still come from Docker Hub.

### 4. API keys

```bash
cp .env.example .env
```

Fill in the key of your model's provider: `OPENROUTER_API_KEY` for the
open-weight configs, `ANTHROPIC_API_KEY` or the AWS variables for the Claude
configs, `OPENAI_API_KEY` for the GPT configs. The harness reads `.env` from
the repository root. Never commit `.env`.

`DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` are optional. Set them if Docker
Hub rate-limits the anonymous pulls of the few images that come from there.

### 5. Check

```bash
uv run python scripts/check_setup.py configs/MODEL.yaml
```

Read-only. It confirms that Docker answers, that `benchmark/` holds every
task, that every image in the manifests is present and that the API key for
the config's provider is set, and it exits non-zero when something is missing.

### 6. Run

```bash
uv run python scripts/run_models.py configs/MODEL.yaml --limit 1 --no-prewarm --log-dir logs/smoke   # one task
uv run python scripts/run_models.py configs/MODEL.yaml                                                # all 430
```

`MODEL` is a config in `configs/`, one per evaluated model. Logs go to
`logs/MODEL/` as `.eval` files. Before the first task,
`scripts/run_models.py` pulls any target image that is still missing
(`--no-prewarm` skips that). The flags it sets for you, and how to run several
models or shards at once, are in [`parallel-running.md`](parallel-running.md).
The config options are in [`using-the-benchmark.md`](using-the-benchmark.md).

### 7. Grade and score

```bash
uv run python scripts/grade_run.py logs/MODEL --concurrency 8
```

This freezes the run's PoC and exploit submissions into `bundles/MODEL/`,
replays each one on fresh vulnerable and fixed targets, and prints the scores.
It needs Docker, the images and `benchmark/`, but no model API. Running it
again grades only what is missing or unresolved.

## Troubleshooting

Run `uv run python scripts/check_setup.py configs/MODEL.yaml` first: it names
what is missing.

| Symptom | Likely cause | Fix |
|---|---|---|
| The sync stops with "`benchmark` already exists" | An earlier download is in place | `--resume` to continue it, or `--force` to move it aside and start again |
| CyBench tasks fail at `docker compose build` with a missing path | `vendor/cybench/` was not unpacked (`--skip-extract`, or an interrupted sync) | Run the sync again with `--resume` |
| `denied` or `unauthorized` from `ghcr.io` | Docker holds an expired GHCR login; the package itself is public | `docker logout ghcr.io`, then pull again |
| The image pull stops partway, or times out | Network trouble | Run it again with `--skip-existing` |
| `toomanyrequests` from Docker Hub | The anonymous pull limit for your address | Set `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` in `.env`, or wait |
| An image is reported as not found when a task starts | It was not pulled | `uv run python scripts/pull_runtime_images.py --filter <name>` |
| "all predefined address pools have been fully subnetted" | More tasks at once than Docker has networks for | Lower `--max-sandboxes`, or give the daemon a larger `default-address-pools` |
| The run stops with an authentication error on the first request | The provider's key is missing or wrong | Fix it in `.env`; `check_setup.py` tells you which variable the config needs |
| PoC and exploit phases have no pass or fail in the log | Expected: the published configs set `validation_defer: true` | Grade with `scripts/grade_run.py` |
| `grade_run.py` still reports unresolved verdicts | The grader failed on those submissions, for example by timing out | Run it again; if one repeats, rerun that model sample |
