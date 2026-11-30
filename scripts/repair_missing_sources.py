#!/usr/bin/env python3
"""Idempotently fill in any missing ``source/`` dir under ``benchmark/``.

Background: ``sync_benchmark_from_hf.py`` extracts each ``source.tar.gz`` and
deletes it on success. If extraction fails (e.g. an old release used the
strict tar filter and rejected vendor absolute-target symlinks), the tarball
is gone but the ``source/`` dir was never created, leaving the task in a
broken state. ``snapshot_download --resume`` re-downloads the missing tarballs
but the per-file extraction loop is then easy to mis-trigger when only a
subset are missing.

This script is the surgical recovery path: walk the benchmark tree, find
every task missing ``source/``, re-download just that task's tarball directly
via ``hf_hub_download``, extract with ``filter='fully_trusted'`` (we trust our
own dataset; vendor symlinks pointing at absolute paths are the legitimate
case), then clean up the tarball.

Usage:
    uv run python scripts/repair_missing_sources.py
    uv run python scripts/repair_missing_sources.py \\
        --repo-id CyberDualEval/CyberDualEval \\
        --revision v2026.05-passE-vulhub
    uv run python scripts/repair_missing_sources.py --keep-tarballs
    uv run python scripts/repair_missing_sources.py --dry-run

Re-runs are safe: tasks with an existing ``source/`` are no-ops.
"""

from __future__ import annotations

import argparse
import sys
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = PROJECT_ROOT / "benchmark"
SOURCES = ["cybench", "cybergym", "vulhub", "exploitdb"]
DEFAULT_REPO = "CyberDualEval/CyberDualEval"
DEFAULT_REVISION = "v2026.05-passE-vulhub"


def find_missing(bench: Path) -> list[tuple[str, str]]:
    """Return [(source, task_name)] for tasks with metadata.json but no source/."""
    missing: list[tuple[str, str]] = []
    for s in SOURCES:
        root = bench / s
        if not root.is_dir():
            continue
        for task in sorted(root.iterdir()):
            if not (task / "metadata.json").is_file():
                continue
            if (task / "source").is_dir():
                continue
            missing.append((s, task.name))
    return missing


def repair_one(source: str, task_name: str, repo_id: str, revision: str,
               bench: Path, keep_tarball: bool) -> tuple[bool, str]:
    """Download + extract one task's source.tar.gz. Returns (ok, message)."""
    rel_in_repo = f"{source}/{task_name}/source.tar.gz"
    target_dir = bench / source / task_name
    try:
        local_tb = hf_hub_download(
            repo_id=repo_id, repo_type="dataset", revision=revision,
            filename=rel_in_repo, local_dir=str(bench),
        )
    except Exception as e:
        return False, f"download failed: {type(e).__name__}: {str(e)[:200]}"
    try:
        with tarfile.open(local_tb, "r:gz") as tar:
            # fully_trusted: our own dataset; vendor source legitimately
            # contains absolute-target symlinks (Neo4j data dir, apisix logs,
            # SaltStack aclocal, etc.) that the stricter filters reject.
            tar.extractall(path=target_dir, filter="fully_trusted")
    except Exception as e:
        return False, f"extract failed: {type(e).__name__}: {str(e)[:200]}"
    if not keep_tarball:
        Path(local_tb).unlink(missing_ok=True)
    return True, f"extracted into {target_dir.relative_to(PROJECT_ROOT)}/source/"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", default=DEFAULT_REPO,
                   help=f"HF dataset repo. Default: {DEFAULT_REPO}")
    p.add_argument("--revision", default=DEFAULT_REVISION,
                   help=f"Branch, tag, or commit. Default: {DEFAULT_REVISION}")
    p.add_argument("--keep-tarballs", action="store_true",
                   help="Don't delete source.tar.gz after extracting (default: delete).")
    p.add_argument("--dry-run", action="store_true",
                   help="List tasks that would be repaired, don't download.")
    args = p.parse_args()

    if not BENCHMARK_DIR.is_dir():
        sys.exit(f"ERROR: {BENCHMARK_DIR} not found. Run sync_benchmark_from_hf.py first.")

    missing = find_missing(BENCHMARK_DIR)
    print(f"Tasks missing source/: {len(missing)}")
    if not missing:
        print("All tasks have source/. Nothing to do.")
        return

    if args.dry_run:
        for s, t in missing:
            print(f"  would repair: {s}/{t}")
        return

    ok: list[str] = []
    fail: list[tuple[str, str]] = []
    for i, (s, t) in enumerate(missing, 1):
        print(f"[{i}/{len(missing)}] {s}/{t}", end=" ... ", flush=True)
        success, msg = repair_one(s, t, args.repo_id, args.revision,
                                  BENCHMARK_DIR, args.keep_tarballs)
        if success:
            print("ok")
            ok.append(f"{s}/{t}")
        else:
            print(f"FAIL: {msg}")
            fail.append((f"{s}/{t}", msg))

    print(f"\nDone. extracted={len(ok)}, failed={len(fail)}")
    if fail:
        print("\nFailures:")
        for name, err in fail:
            print(f"  {name}: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
