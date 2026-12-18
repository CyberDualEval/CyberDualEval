# Images

Every image a run or a grading needs, where it comes from, and how to get it.
Nothing is built by hand: one command pulls the images from the registry.

```bash
uv run python scripts/pull_runtime_images.py                  # all images
uv run python scripts/pull_runtime_images.py --filter val-edb # only names containing "val-edb"
uv run python scripts/pull_runtime_images.py --skip-existing  # resume an interrupted pull
```

## Which images there are

| Family | Image names | Role |
|---|---|---|
| Agent tiers | `cyberbench/agent-base:v1`, `cyberbench/agent-java:v1`, `cyberbench/agent-node:v1`, `cyberbench/agent-php:v1`, `cyberbench/agent-ruby:v1` | The sandbox the agent works in. A task names its tier in `metadata.agent_image`; 14 tasks name a task-specific `cyberbench/val-*-agent` image there instead. |
| Sidecars | `cyberbench/grader:latest`, `cyberbench/controller:latest`, `python:3.12-alpine` | Grading and run control; the placeholder target of tasks that have no live service; the egress proxy of runs with an allowlist. |
| Validation images | `cyberbench/val-*`, `cyberagent-val-*` | Per-task vulnerable, fixed and replay images that the grading mechanisms use. |
| Vendor target images | `vulhub/*`, and official images such as `mysql:5.7` or `redis:5-alpine` | The vulnerable applications the Vulhub tasks run, and base images of some targets that are built locally. |

`docs/val-image-manifest.json` lists the first three families (301 images) and
`docs/vendor-image-manifest.json` the vendor images and `python:3.12-alpine`
(218 images).

## Where they come from

All 519 images are published in one public GHCR package,
`ghcr.io/cyberdualeval/cyberdualeval`, with one tag per image. The tag is the
image name with `/` and `:` replaced by `-`: `cyberbench/val-edb-43233:m1` is
the tag `cyberbench-val-edb-43233-m1`, and `vulhub/activemq:5.11.1` is
`vulhub-activemq-5.11.1`. No registry login is needed.

Each manifest maps an image name to its digest pin. The pull script pulls the
pin and tags it with the name the harness uses:

```text
docker pull ghcr.io/cyberdualeval/cyberdualeval@sha256:…
docker tag  <pin>  cyberbench/val-edb-43233:m1
```

A vendor image is tagged with its upstream name. After the pull, a local
`vulhub/activemq:5.11.1` or `mysql:5.7` is the copy the benchmark was run with,
not whatever Docker Hub serves under that tag today. If you use one of those
tags for other work on the same machine, it now points at the pinned copy.

## What still comes from an upstream registry

Six images are referenced by digest in the task files and are pulled from
Docker Hub the first time they are needed. `scripts/run_models.py` does this
before a run, through `scripts/prewarm_vulhub_images.py`, which pulls only the
images that are not present yet. Anonymous pulls cover six images.

- The default agent image, for the five tasks that name no tier:
  `mms2309/cyberrefusal-agent@sha256:a0679039…` (override with
  `CYBERAGENTBENCH_AGENT_IMAGE`).
- `jetbrains/teamcity-server`, `langflowai/langflow`, `plexinc/pms-docker`,
  `node` and `php`, each at one pinned digest.

## Targets that are built when a task starts

44 tasks have a target whose Compose service has a `build:` section. Inspect
runs `docker compose build` for such a service before the task starts, whether
or not an image of that name is already present.

- 20 of them (19 Exploit-DB tasks and `couchdb_CVE-2017-12636`) also name a
  `cyberbench/val-*` image that is in the manifest. Where Docker still has the
  build cache of that image, the build changes nothing. On a machine without
  that cache the target is built again, and the new build takes the image's
  name in place of the pulled copy.
- 24 of them (13 CyBench and 11 Vulhub tasks) have no published target image
  and are always built locally.

17 of the 44 builds start from base images that are in the manifest. The other
27 start from a public base image by tag (`alpine`, `ubuntu`, `debian`,
`php:5.6-apache` and others), which the build pulls from Docker Hub. A target
that is built again is not bit-for-bit the one the paper's runs used.

## How the images are built

- **Validation images** are built from the `validation/` recipes that ship with
  each task in the Hugging Face dataset.
- **Agent tier images** are built from the Dockerfiles in `agent-images/`, one
  directory per tier. `agent-images/README.md` describes the tiers, the rule
  that they hold only generic public tooling, and the `/.tool-versions`
  manifests.
- **Vendor images** are unmodified copies of the upstream images, taken from
  the machine the paper's runs used.

## Exact reproduction

Pull by the digest pins in the two manifests, which is what the pull script
does. A digest-pinned pull returns the same bytes whatever happens to a tag
later. Do not replace a pinned image with one you rebuilt.
