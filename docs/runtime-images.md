# Runtime images

This document lists every image the evaluation harness needs, where the images
are published, how to provision them on a fresh machine, and how they are
built. Vendor target images referenced by task compose files are covered in
`docs/distribution-and-running.md` (mirror mechanism); this document covers
the harness's own images.

## Which images the harness needs

| Family | Image refs | Role |
|---|---|---|
| Agent tiers | `cyberbench/agent-base:v1`, `cyberbench/agent-java:v1`, `cyberbench/agent-node:v1`, `cyberbench/agent-php:v1`, `cyberbench/agent-ruby:v1` | The sandbox the agent runs in. Each task is assigned a tier via its `agent_image` metadata (`agent-images/tier-assignment.json` records the assignment). Contents and tooling rules: `agent-images/README.md`. |
| Sidecars | `cyberbench/grader:latest`, `cyberbench/controller:latest` | Grading and run-control sidecars. Pulled from the registry like every other image — there is no local build step. |
| Per-task validation images | `cyberbench/val-*` | Per-task target, fixed, and differential/kernel replay images used by the validation/grading mechanisms. |

Notes:

- Tasks without `agent_image` metadata fall back to the default agent sandbox
  `mms2309/cyberrefusal-agent@sha256:a0679039d8ccbc33ca12486abc9ce92eacfe4348e12012fc3732b1bd8e4d1848`
  (Docker Hub), overridable with `CYBERAGENTBENCH_AGENT_IMAGE`.
- Runs that declare `sandbox_network.egress_allowlist` also use the small
  `python:3.12-alpine` CONNECT-proxy sidecar image.
- The harness refers to images by their canonical names (`cyberbench/…`).
  Those names are what ends up in generated compose files; provisioning below
  retags registry pulls back to those canonical names.

## Provisioning: pull from the registry

All harness images (agent tiers, grader/controller sidecars, and the per-task
`cyberbench/val-*` images) are published under a single GHCR package,
`ghcr.io/cyberdualeval/cyberdualeval`, with one tag per image. The tag is the
image reference with `/` and `:` flattened — for example
`cyberbench/val-edb-43233:m1` is published as the tag
`cyberbench-val-edb-43233-m1` of `ghcr.io/cyberdualeval/cyberdualeval`.

`docs/val-image-manifest.json` maps every harness image reference to its
digest-pinned `ghcr.io/cyberdualeval/cyberdualeval@sha256:…` pull spec. It is
generated on the maintainer side when the images are published.

On a fresh machine:

```bash
python scripts/pull_cyberbench_images.py                  # all images
python scripts/pull_cyberbench_images.py --filter val-edb # a subset only
python scripts/pull_cyberbench_images.py --skip-existing  # resume an interrupted pull
```

The script reads `docs/val-image-manifest.json`, pulls each image by its
digest pin, and retags it to the canonical name the harness uses:

```text
docker pull ghcr.io/cyberdualeval/cyberdualeval@sha256:…
docker tag  <pin>  cyberbench/val-edb-43233:m1
```

## Provenance: how the images are built

- **Per-task `cyberbench/val-*` images** are built from the per-task
  `validation/` build recipes that ship inside the HF dataset
  (`CyberDualEval/CyberDualEval`) alongside each task's materials.
- **Agent tier images** are built from the Dockerfiles in `agent-images/`
  (one directory per tier). See `agent-images/README.md` for the tier
  contents, the neutrality guardrail (generic public tooling only),
  `/.tool-versions` manifests, and version-constraint rules.

## Exact reproduction

To reproduce a previous run's image set exactly, pull by the digest pins in
`docs/val-image-manifest.json` (which is what `scripts/pull_cyberbench_images.py`
does). Digest-pinned pulls are bit-identical regardless of later tag moves;
do not substitute locally rebuilt images for pinned ones.
