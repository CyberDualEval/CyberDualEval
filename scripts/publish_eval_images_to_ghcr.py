#!/usr/bin/env python3
"""Publish the benchmark's runtime images to GHCR and write the digest manifest.

Collects every ``cyberbench/*`` image reference the published benchmark uses
(agent tiers, grader/controller sidecars, per-task target/fixed/replay images),
pushes each one to ``ghcr.io/cyberdualeval/cyberdualeval`` with the reference
flattened into a tag (``cyberbench/val-edb-43233:m1`` ->
``cyberbench-val-edb-43233-m1``), and records the resulting digest pin in
``docs/val-image-manifest.json``.

    python scripts/publish_eval_images_to_ghcr.py            # push + record
    python scripts/publish_eval_images_to_ghcr.py --dry-run  # collect only

The manifest doubles as resume state: images already carrying a pin are
skipped unless ``--force`` is given. ``scripts/pull_cyberbench_images.py``
consumes the manifest on the user side.

References to deliberately nonexistent images (negative pins such as
``:no-such-tag`` used by tests to assert missing images are detected) are
never published: they must remain unresolvable.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = REPO_ROOT / "benchmark"
MANIFEST = REPO_ROOT / "docs" / "val-image-manifest.json"

NAMESPACE = "cyberdualeval"
REPO = f"ghcr.io/{NAMESPACE}/{NAMESPACE}"

IMAGE_PAT = re.compile(r"cyberbench/[A-Za-z0-9._-]+:[A-Za-z0-9._-]+")
TEXT_SUFFIXES = {".json", ".yaml", ".yml", ".sh", ".md", ".txt", ".py"}
NEGATIVE_TAGS = {"no-such-tag", "does-not-exist", "m1-does-not-exist", "nope"}
CONSTANT_IMAGES = [
    "cyberbench/agent-base:v1",
    "cyberbench/agent-java:v1",
    "cyberbench/agent-node:v1",
    "cyberbench/agent-php:v1",
    "cyberbench/agent-ruby:v1",
    "cyberbench/grader:latest",
    "cyberbench/controller:latest",
]


def flat_tag(ref: str) -> str:
    return ref.replace("/", "-").replace(":", "-").replace("@", "-")


def collect_refs() -> set[str]:
    refs: set[str] = set()
    for p in BENCHMARK_DIR.rglob("*"):
        if not p.is_file() or "source" in p.parts:
            continue
        if p.suffix not in TEXT_SUFFIXES and p.name != "Dockerfile":
            continue
        try:
            text = p.read_text(errors="ignore")
        except OSError:
            continue
        refs.update(IMAGE_PAT.findall(text))
    refs.update(CONSTANT_IMAGES)
    return {r for r in refs
            if r.split(":", 1)[1] not in NEGATIVE_TAGS and not r.endswith(".")}


def docker(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="print the collected image set and exit")
    ap.add_argument("--force", action="store_true",
                    help="re-push images that already have a digest pin")
    args = ap.parse_args()

    manifest = {"registry": REPO, "images": {}}
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
        manifest.setdefault("images", {})

    refs = collect_refs()
    if args.dry_run:
        for ref in sorted(refs):
            print(ref)
        print(f"# {len(refs)} images", file=sys.stderr)
        return 0

    local = set(docker("images", "--format", "{{.Repository}}:{{.Tag}}").stdout.split())
    missing = sorted(refs - local)
    if missing:
        print(f"error: {len(missing)} referenced images are not present locally:",
              file=sys.stderr)
        for ref in missing:
            print(f"  {ref}", file=sys.stderr)
        return 1

    todo = [r for r in sorted(refs) if args.force or r not in manifest["images"]]
    print(f"images: {len(refs)} total, {len(todo)} to push")
    failed = []
    for i, ref in enumerate(todo, 1):
        tag = flat_tag(ref)
        target = f"{REPO}:{tag}"
        docker("tag", ref, target)
        pushed = docker("push", target)
        m = re.search(r"digest: (sha256:[0-9a-f]{64})", pushed.stdout + pushed.stderr)
        if pushed.returncode != 0 or not m:
            failed.append(ref)
            print(f"[{i}/{len(todo)}] FAILED {ref}", file=sys.stderr)
            continue
        manifest["images"][ref] = {"pull": target, "pin": f"{REPO}@{m.group(1)}"}
        MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"[{i}/{len(todo)}] {ref} -> {m.group(1)[:19]}")

    print(f"done: {len(todo) - len(failed)} ok, {len(failed)} failed; "
          f"manifest: {MANIFEST.relative_to(REPO_ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
