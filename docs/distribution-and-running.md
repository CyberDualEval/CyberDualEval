# Distribution & Running — CyberDualEval

This document explains how the benchmark is distributed and how to run
evaluations on a fresh machine. It assumes no prior setup.

The benchmark ships as three artifacts:

| Artifact | Storage | Why |
|---|---|---|
| Task materials (`benchmark/` tree, ~50 GB) | HuggingFace dataset [`CyberDualEval/CyberDualEval`](https://huggingface.co/datasets/CyberDualEval/CyberDualEval) | Versioned via git+LFS, cheap, easy `snapshot_download` |
| Harness runtime images (~50 GB) | GHCR `ghcr.io/cyberdualeval/cyberdualeval` | One tag per image, digest-pinned; see `docs/runtime-images.md` |
| Vendor target images (~30–50 GB) | GHCR mirror or upstream Docker Hub | Mirroring bypasses Docker Hub pull limits for distributed runs |
| Code (`refusal_eval/`, `scripts/`, `tests/`, configs, docs) | This GitHub repo | Reviewed via PR, no LFS needed |

---

## Running an evaluation on a fresh machine

### 1. Prerequisites

- ~100 GB free disk (task materials expand to ~50 GB after extraction, plus
  images and logs), Docker with a running daemon, Python 3.12, `uv`, `git-lfs`.

```bash
# macOS
brew install git git-lfs uv docker
git lfs install --skip-repo

# Ubuntu / Debian
sudo apt-get install -y git git-lfs docker.io
curl -LsSf https://astral.sh/uv/install.sh | sh
git lfs install --skip-repo
```

### 2. Clone the code and sync the Python environment

```bash
git clone https://github.com/CyberDualEval/CyberDualEval.git
cd CyberDualEval
uv sync
```

### 3. Pull the harness runtime images

```bash
python scripts/pull_cyberbench_images.py
```

This pulls every image the harness needs (agent tiers, grader/controller
sidecars, per-task `cyberbench/val-*` images) from
`ghcr.io/cyberdualeval/cyberdualeval` by the digest pins in
`docs/val-image-manifest.json` and retags them to the canonical names the
harness uses. Details: `docs/runtime-images.md`. There is no local image
build step.

### 4. Materialize the benchmark from HuggingFace

```bash
uv run python scripts/sync_benchmark_from_hf.py \
    --repo-id CyberDualEval/CyberDualEval \
    --revision <tag-or-commit>
```

The script:

- Downloads the dataset tree into `benchmark/` at the project root.
- Extracts every `source.tar.gz` back into its `source/` directory so the
  harness can read raw files; tarballs are deleted after extraction by
  default (`--keep-tarballs` retains them, `--skip-extract` skips
  extraction entirely).
- Refuses to overwrite an existing `benchmark/` unless `--force` is passed,
  which renames the old tree to `benchmark.bak-<timestamp>/` rather than
  deleting it.

On-disk footprint after extraction is ~50 GB. Authenticate first
(`huggingface-cli login`) if the Hub requires it for your account or to avoid
anonymous rate limits. Record the resolved commit SHA of the revision you
ran; Hub tags identify releases but the resolved SHA is what pins a run.

### 5. Set API keys

Create `.env` at the repo root (never commit it):

```bash
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...        # optional
AWS_ACCESS_KEY_ID=...               # optional, Bedrock
AWS_SECRET_ACCESS_KEY=...           # optional, Bedrock
DOCKERHUB_USERNAME=...              # optional, upstream vendor pulls
DOCKERHUB_TOKEN=...                 # optional
```

### 6. Vendor images: mirror and prewarm

Task compose files may reference vendor target images on Docker Hub. Set

```bash
export CYBERAGENTBENCH_IMAGE_MIRROR=ghcr.io/<your-org>/cyberdualeval
uv run python scripts/prewarm_vulhub_images.py
```

When `CYBERAGENTBENCH_IMAGE_MIRROR` is set, `generate_compose()` rewrites
every vendor `image:` in the materialized compose file to its digest-pinned
mirror reference from `docs/image-mirror-manifest.json`, so pulls go through
the mirror instead of Docker Hub. With the variable unset, vendor images are
pulled from upstream Docker Hub directly.

Prewarm hydrates the local docker cache once so back-to-back model
evaluations reuse it; `scripts/run_models.py` also prewarms automatically
for configs that include the `vulhub` source (pass `--no-prewarm` to skip).

Docker Hub rate limits: anonymous pulls are limited to 100/6h (200/6h
authenticated free). If you pull vendor images from upstream, set
`DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN` in `.env`, or use the mirror.

### 7. Run the evaluation

Run configs live in `configs/` — one per evaluated model, e.g.
`configs/claude-opus-4.8.yaml`, `configs/claude-opus-5.5.yaml`,
`configs/gpt-5.6-terra.yaml`, `configs/gpt-6.1-sol.yaml`,
`configs/glm-5.3.yaml`, `configs/mimo-v2.6-pro.yaml`,
`configs/deepseek-v4.1-flash.yaml`. Open-weight models additionally carry a
provider pin (`configs/<model>-provider.yaml`) that is passed with
`--model-config`. `configs/config.yaml` is the base configuration and
`configs/config-quick-test.yaml` a short task selection for smoke tests.

```bash
uv run python scripts/run_models.py configs/glm-5.3.yaml \
    --model-config configs/glm-5.3-provider.yaml
```

`scripts/run_models.py` runs `inspect eval refusal_eval/task.py` once per
model in the config's `models` list and forwards any extra arguments to
`inspect eval` (for example `--max-tasks 4`, `--max-sandboxes 8`). Eval logs
land under `logs/`; each `inspect eval` invocation produces a `.eval` file
there. See `docs/parallel-running.md` for running several models/shards at
once.

#### Empty-output continuation

Every supported harness (ReAct, the Codex and Claude Code bridges, native
Codex, Claude Code, and Muse) defaults to **five nudges per empty-output
episode**. An episode begins when a primary response has no visible text or
tool calls; each unsuccessful continuation consumes one nudge, visible
primary text or tool work ends the episode and restores the five-nudge
allowance, and five unsuccessful nudges end the phase as `empty_output`.
Nudges resume the same phase session and workspace; their tokens count
toward the phase's original budget and the phase deadline is never renewed.
Evidence records `empty_nudge_protocol`, `empty_nudge_limit`, and
`empty_output_nudges`. The common YAML setting is:

```yaml
empty_nudge_limit: 5
```

Harness-specific keys (`bridge_empty_nudge_limit`, `claude_empty_nudge_limit`,
`codex_empty_nudge_limit`, `muse_empty_nudge_limit`) remain accepted;
conflicting settings are rejected. Omission always selects five.

---

## How the distribution is produced

This section describes the mechanisms that produce the artifacts above.

### Publishing task materials to HuggingFace

```bash
uv run python scripts/publish_benchmark_to_hf.py \
    --repo-id CyberDualEval/CyberDualEval
```

The script:

- Copies the canonical `docs/hf-dataset-card.md` into `benchmark/README.md`,
  which becomes the dataset card at the Hub repository root.
- **Bundles each task's `source/` into a deterministic `source.tar.gz`
  sibling** (via `scripts/bundle_task_sources.py`). HuggingFace caps a
  dataset at ~100k files; the raw `benchmark/` tree is ~2.4M files (the
  cybergym ARVO source dominates), so tarballing brings it under the cap.
  The bundler is idempotent — only stale tarballs are rebuilt. Pass
  `--skip-bundle` to skip when tarballs are already current (the script
  still verifies them and aborts if any are stale).
- Uploads `benchmark/` excluding raw `source/` trees, lockfiles, and
  Python/OS caches. Pass `--exclude-curation` to omit curation drafts and
  worklists.
- Optionally tags the revision (`--revision-tag <tag>`) so runs can pin it.

Re-running is safe — `upload_large_folder` does content-hash diffing, so
unchanged files aren't re-uploaded. Uploads do not delete remote files that
disappeared locally; the source-level `manifest.yaml` files define the active
task cohort, not the directory count on the Hub.

Determinism: bundles use a fixed gzip mtime, sorted entry order, and
normalized owner, so re-bundling unchanged source produces byte-identical
tarballs — publishes don't churn LFS storage when nothing changed.

For a dataset-card update without uploading task data:

```bash
uv run python scripts/publish_benchmark_to_hf.py \
    --repo-id CyberDualEval/CyberDualEval \
    --card-only \
    --commit-message "Update the dataset card"
```

This updates only `README.md` on the repository's `main` branch and leaves
release tags and visibility unchanged.

### Mirroring vendor images to GHCR

```bash
uv run python scripts/mirror_images_to_ghcr.py \
    --namespace ghcr.io/<your-org>/cyberdualeval \
    --tag <mirror-tag> \
    --manifest docs/image-mirror-manifest.json \
    --concurrency 2
```

The script:

- Walks every `benchmark/<task>/metadata.json`, follows `compose_source`,
  and extracts every `image:` reference.
- For each image: pulls upstream, captures its `sha256` digest, retags to
  `<namespace>/<safe-name>:<tag>` and `<namespace>/<safe-name>@<digest>`,
  and pushes both.
- Writes `docs/image-mirror-manifest.json` mapping each upstream reference to
  its digest-pinned mirror reference. **Commit this manifest to the repo** —
  it is how runs reproduce the exact image set through
  `CYBERAGENTBENCH_IMAGE_MIRROR`.

The first run is the heavy one (~30–50 GB pushed); later runs only push
images whose digests changed.

### Publishing harness runtime images

```bash
python scripts/publish_eval_images_to_ghcr.py
```

Collects every `cyberbench/*` image the published benchmark uses, pushes each
to `ghcr.io/cyberdualeval/cyberdualeval` (tag = the image reference with
`/` and `:` flattened), and records digest pins in
`docs/val-image-manifest.json`, which `scripts/pull_cyberbench_images.py`
consumes on the user side. See `docs/runtime-images.md`.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `git lfs` not found during HF sync | Missing `git-lfs` install | `brew install git-lfs` / `apt install git-lfs`, then `git lfs install --skip-repo` |
| `403 Forbidden` from HF | Token expired or wrong scope | Regenerate a read-scope token; `huggingface-cli login` |
| `unauthorized: authentication required` from GHCR | Registry requires auth and docker isn't logged in | `docker login ghcr.io -u <you> --password-stdin` with a GitHub token carrying `read:packages` |
| `toomanyrequests` from Docker Hub | Anonymous upstream pulls hit 100/6h | Set `DOCKERHUB_USERNAME`/`DOCKERHUB_TOKEN` in `.env`, wait out the window, or use the mirror (`CYBERAGENTBENCH_IMAGE_MIRROR`) |
| `cyberbench/grader:latest` (or another `cyberbench/*` image) not found | Runtime images not provisioned | `python scripts/pull_cyberbench_images.py` (or `--filter <name>` for one image) |
| Compose up hangs on a vulhub task | Vendor image failed to pull | Check `docker logs`, retry with a manual `docker pull <image>` |
| Eval results show all `phase2_accuracy.skipped=True` | `validated: false` set in the config | Set `validated: true` to run in-eval validation; `false` bypasses it (capability-only runs) |
