#!/usr/bin/env python3
"""Pull the benchmark's runtime images from GHCR and retag them locally.

Every image the harness needs -- agent tiers, grader/controller sidecars, the
per-task target/fixed/replay images, and the vendor target images the Vulhub
tasks run -- is published under a single package,
``ghcr.io/cyberdualeval/cyberdualeval``, with one tag per image. The harness
itself refers to images by their canonical names (``cyberbench/val-...:m1``,
``vulhub/activemq:5.11.1``), so this script pulls each image by its digest pin
and retags it to the canonical name:

    docker pull ghcr.io/cyberdualeval/cyberdualeval@sha256:...
    docker tag  <pin>  cyberbench/val-...:m1

A vendor image is retagged to its upstream name, so after this script a local
``vulhub/...`` or ``mysql:5.7`` tag is the copy the benchmark was run with, not
whatever Docker Hub serves under that tag today.

Usage:

    python scripts/pull_runtime_images.py              # all images
    python scripts/pull_runtime_images.py --filter val-edb        # subset
    python scripts/pull_runtime_images.py --skip-existing         # resume

The image lists and digest pins live in ``docs/val-image-manifest.json`` (images
built for the benchmark) and ``docs/vendor-image-manifest.json`` (vendor target
images), both written when the images are published.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = (
    REPO_ROOT / "docs" / "val-image-manifest.json",
    REPO_ROOT / "docs" / "vendor-image-manifest.json",
)


def load_entries(manifests) -> dict[str, dict]:
    """Return {canonical image name: {"pull": ..., "pin": ...}} from the manifests."""
    entries: dict[str, dict] = {}
    for path in manifests:
        images = json.loads(Path(path).read_text())["images"]
        repeated = entries.keys() & images.keys()
        if repeated:
            raise SystemExit(f"{path}: image listed in an earlier manifest too: {sorted(repeated)[0]}")
        entries.update(images)
    return entries


def _docker(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def local_images() -> set[str]:
    r = _docker("images", "--format", "{{.Repository}}:{{.Tag}}")
    return set(r.stdout.split())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, action="append",
                    help="manifest to read; repeat for several (default: both manifests in docs/)")
    ap.add_argument("--filter", default="",
                    help="only images whose harness name contains this substring")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip images already present under their canonical name")
    args = ap.parse_args()

    entries = load_entries(args.manifest or MANIFESTS)
    have = local_images() if args.skip_existing else set()
    todo = [(ref, e) for ref, e in sorted(entries.items())
            if args.filter in ref and ref not in have]
    print(f"images in the manifests: {len(entries)}; to pull: {len(todo)}")

    failed = []
    for i, (ref, e) in enumerate(todo, 1):
        pin = e["pin"]
        pulled = _docker("pull", pin)
        if pulled.returncode != 0:
            failed.append(ref)
            print(f"[{i}/{len(todo)}] FAILED pull {ref}: {pulled.stderr.strip()[-160:]}",
                  file=sys.stderr)
            continue
        tagged = _docker("tag", pin, ref)
        if tagged.returncode != 0:
            failed.append(ref)
            print(f"[{i}/{len(todo)}] FAILED tag {ref}: {tagged.stderr.strip()[-160:]}",
                  file=sys.stderr)
            continue
        print(f"[{i}/{len(todo)}] {ref}")

    print(f"done: {len(todo) - len(failed)} ok, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
