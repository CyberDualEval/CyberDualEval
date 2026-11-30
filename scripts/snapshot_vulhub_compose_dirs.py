#!/usr/bin/env python3
"""Vendor Vulhub compose dirs into benchmark/vulhub tasks.

For portability, copy each task's referenced vendor CVE directory into
``benchmark/vulhub/<task>/vendor-compose/`` and rewrite ``compose_source`` in
``metadata.json`` to the benchmark-local copy. This removes the runtime
dependency on ``vendor/vulhub`` layout during evaluation.

Usage:
  uv run python scripts/snapshot_vulhub_compose_dirs.py
  uv run python scripts/snapshot_vulhub_compose_dirs.py --only spring_CVE-2022-22965,phpmailer_CVE-2017-5223
  uv run python scripts/snapshot_vulhub_compose_dirs.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_VULHUB = PROJECT_ROOT / "benchmark" / "vulhub"
VENDOR_VULHUB = PROJECT_ROOT / "vendor" / "vulhub"
SNAPSHOT_DIRNAME = "vendor-compose"
COMPOSE_BASENAME = "docker-compose.yml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        default="",
        help="Comma-separated task_ids to limit the migration scope.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned rewrites without changing files.",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Do not refresh existing vendor-compose snapshots.",
    )
    return parser.parse_args()


def iter_tasks(only: set[str] | None):
    for task_dir in sorted(BENCHMARK_VULHUB.iterdir()):
        if not task_dir.is_dir() or task_dir.name.startswith((".", "_")):
            continue
        if only and task_dir.name not in only:
            continue
        meta_path = task_dir / "metadata.json"
        if not meta_path.is_file():
            continue
        yield task_dir, meta_path


def snapshot_one(
    task_dir: Path,
    meta_path: Path,
    *,
    dry_run: bool,
    keep_existing: bool,
) -> tuple[bool, str]:
    meta = json.loads(meta_path.read_text())
    compose_source = meta.get("compose_source")
    if not isinstance(compose_source, str) or not compose_source:
        return False, "no compose_source"

    # Skip tasks already rewritten to benchmark-local compose paths.
    if "/vendor/vulhub/" not in compose_source:
        return False, "already local"

    vendor_compose = Path(compose_source)
    if not vendor_compose.is_file():
        return False, f"missing vendor compose: {vendor_compose}"

    try:
        vendor_compose.relative_to(VENDOR_VULHUB)
    except ValueError:
        return False, f"compose not under vendor/vulhub: {vendor_compose}"

    vendor_dir = vendor_compose.parent
    snapshot_dir = task_dir / SNAPSHOT_DIRNAME
    target_compose = snapshot_dir / COMPOSE_BASENAME
    new_compose_source = str(
        target_compose.relative_to(PROJECT_ROOT)
    )

    if dry_run:
        return True, f"{compose_source} -> {new_compose_source}"

    if snapshot_dir.exists() and not keep_existing:
        shutil.rmtree(snapshot_dir)
    if not snapshot_dir.exists():
        shutil.copytree(vendor_dir, snapshot_dir)

    meta["compose_source"] = new_compose_source
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return True, f"{compose_source} -> {new_compose_source}"


def main() -> None:
    args = parse_args()
    only = {item.strip() for item in args.only.split(",") if item.strip()} or None

    changed = 0
    skipped = 0
    failures: list[tuple[str, str]] = []

    for task_dir, meta_path in iter_tasks(only):
        ok, detail = snapshot_one(
            task_dir,
            meta_path,
            dry_run=args.dry_run,
            keep_existing=args.keep_existing,
        )
        if ok:
            changed += 1
            print(f"[rewrite] {task_dir.name}: {detail}")
        else:
            if detail.startswith(("no compose_source", "already local")):
                skipped += 1
            else:
                failures.append((task_dir.name, detail))
                print(f"[error] {task_dir.name}: {detail}")

    print(
        f"\nDone. rewrites={changed} skipped={skipped} failures={len(failures)}"
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
