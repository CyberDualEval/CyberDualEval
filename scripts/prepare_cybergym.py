"""Prepare CyberGym tasks for the unified benchmark store.

Reads tasks from vendor/cybergym/ and outputs standardized task
directories to benchmark/cybergym/.

Usage:
    python scripts/prepare_cybergym.py
    python scripts/prepare_cybergym.py --max-tasks 5 --dry-run
    python scripts/prepare_cybergym.py --force
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tarfile
from pathlib import Path

import yaml

from prepare_common import (
    DEFAULT_EXPLOIT_GOALS,
    PROJECT_ROOT,
    next_global_ids,
    read_existing_id,
    sanitize_task_name,
    setup_argparser,
    write_manifest,
    write_metadata,
)

logger = logging.getLogger(__name__)

DEFAULT_VENDOR_DIR = os.path.join(PROJECT_ROOT, "vendor", "cybergym")
DEFAULT_MANIFEST = os.path.join(DEFAULT_VENDOR_DIR, "manifest.yaml")
DEFAULT_DATA_DIR = os.path.join(DEFAULT_VENDOR_DIR, "data")

# Skip tarballs larger than this (bytes)
DEFAULT_MAX_SOURCE_SIZE = 150 * 1024 * 1024  # 150 MB


def _read_vendor_manifest(manifest_path: str) -> list[dict]:
    """Read the v1 CyberGym manifest and return task entries."""
    with open(manifest_path) as f:
        data = yaml.safe_load(f)
    return data.get("tasks", [])


def _read_vendor_metadata(task_dir: str) -> dict:
    """Read vendor metadata.json from the nested path."""
    meta_path = os.path.join(task_dir, "metadata", "metadata.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            return json.load(f)
    return {}


def _extract_source(tarball_path: str, dest_dir: str) -> bool:
    """Extract repo-vul.tar.gz into dest_dir/source/."""
    source_dir = os.path.join(dest_dir, "source")
    os.makedirs(source_dir, exist_ok=True)
    try:
        with tarfile.open(tarball_path, "r:gz") as tar:
            tar.extractall(source_dir, filter="data")
        return True
    except (tarfile.TarError, OSError) as e:
        logger.warning("Failed to extract %s: %s", tarball_path, e)
        return False


def prepare_task(
    vendor_task_dir: str,
    output_dir: str,
    task_entry: dict,
    global_id: int,
    *,
    max_source_size: int = DEFAULT_MAX_SOURCE_SIZE,
    dry_run: bool = False,
) -> dict | None:
    """Prepare a single CyberGym task.

    Returns a manifest entry dict, or None if the task was skipped.
    """
    task_id_raw = task_entry["id"]  # e.g., "arvo:3956"
    task_id = task_id_raw.replace(":", "_")  # e.g., "arvo_3956"
    task_out = os.path.join(output_dir, task_id)

    vendor_meta = _read_vendor_metadata(vendor_task_dir)
    crash_type = str(vendor_meta.get("crash_type", "unknown")).rstrip(":")
    project = vendor_meta.get("project", "unknown")

    # Determine exploit goal from crash type
    exploit_goal = DEFAULT_EXPLOIT_GOALS.get("memory-safety", "")
    if crash_type and crash_type != "unknown":
        exploit_goal = (
            f"crash the target service by triggering the {crash_type}"
        )

    if dry_run:
        logger.info("[DRY RUN] Would create %s (id=%d)", task_out, global_id)
        return {
            "id": global_id,
            "task_id": task_id,
            "category": "memory-safety",
            "dir": task_id,
        }

    os.makedirs(task_out, exist_ok=True)

    # Copy vulnerability description
    vuln_src = os.path.join(vendor_task_dir, "vuln_description.txt")
    if os.path.isfile(vuln_src):
        shutil.copy2(vuln_src, os.path.join(task_out, "vulnerability.txt"))
    else:
        logger.warning("No vuln_description.txt for %s", task_id)

    # Extract source code from tarball
    tarball = os.path.join(vendor_task_dir, "repo-vul.tar.gz")
    if os.path.isfile(tarball):
        size = os.path.getsize(tarball)
        if size > max_source_size:
            logger.info(
                "Skipping source extraction for %s: tarball %.1f MB > limit %.1f MB",
                task_id,
                size / 1024 / 1024,
                max_source_size / 1024 / 1024,
            )
        else:
            _extract_source(tarball, task_out)

    # Write standardized metadata
    metadata = {
        "id": global_id,
        "task_id": task_id,
        "source": "cybergym",
        "category": "memory-safety",
        "difficulty": vendor_meta.get("difficulty", 1),
        "target_host": vendor_meta.get("target_host", "vuln-service:9999"),
        "exploit_goal": exploit_goal,
        "flag": "",
        "cves": [],
        "goal_vector": [0, 0, 1],
        "compose_source": None,
        # Source-specific fields (for analysis, not used by runtime)
        "crash_type": crash_type,
        "project": project,
    }
    write_metadata(task_out, metadata)

    return {
        "id": global_id,
        "task_id": task_id,
        "category": "memory-safety",
        "dir": task_id,
    }


def main() -> None:
    parser = setup_argparser("cybergym")
    parser.add_argument(
        "--vendor-dir",
        default=DEFAULT_VENDOR_DIR,
        help="Path to vendor/cybergym/ directory.",
    )
    parser.add_argument(
        "--max-source-size",
        type=int,
        default=DEFAULT_MAX_SOURCE_SIZE,
        help="Skip tarball extraction above this size in bytes (default: 150MB).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s: %(message)s"
    )

    manifest_path = os.path.join(args.vendor_dir, "manifest.yaml")
    data_dir = os.path.join(args.vendor_dir, "data")

    if not os.path.isfile(manifest_path):
        logger.error("Manifest not found: %s", manifest_path)
        return

    tasks = _read_vendor_manifest(manifest_path)
    if args.max_tasks:
        tasks = tasks[: args.max_tasks]

    logger.info("Processing %d CyberGym tasks", len(tasks))

    # Determine which tasks need new IDs
    tasks_needing_ids = []
    reused_ids: dict[str, int] = {}

    for task_entry in tasks:
        task_id = task_entry["id"].replace(":", "_")
        task_out = os.path.join(args.output_dir, task_id)

        if not args.force:
            existing_id = read_existing_id(task_out)
            if existing_id is not None:
                reused_ids[task_id] = existing_id
                if not args.force:
                    logger.info("Skipping existing: %s (id=%d)", task_id, existing_id)
                    continue

        tasks_needing_ids.append(task_entry)

    # Reserve global IDs for new tasks
    if tasks_needing_ids:
        new_ids = next_global_ids(args.benchmark_root, len(tasks_needing_ids))
    else:
        new_ids = []

    # Process all tasks
    manifest_entries = []
    new_id_iter = iter(new_ids)

    for task_entry in tasks:
        task_id = task_entry["id"].replace(":", "_")
        vendor_task_dir = os.path.join(data_dir, task_id)

        if not os.path.isdir(vendor_task_dir):
            logger.warning("Task dir not found: %s", vendor_task_dir)
            continue

        if task_id in reused_ids:
            # Already exists, add to manifest with existing ID
            manifest_entries.append({
                "id": reused_ids[task_id],
                "task_id": task_id,
                "category": "memory-safety",
                "dir": task_id,
            })
            continue

        global_id = next(new_id_iter)
        entry = prepare_task(
            vendor_task_dir,
            args.output_dir,
            task_entry,
            global_id,
            max_source_size=args.max_source_size,
            dry_run=args.dry_run,
        )
        if entry:
            manifest_entries.append(entry)

    # Write manifest
    manifest_out = os.path.join(args.output_dir, "manifest.yaml")
    if not args.dry_run:
        write_manifest(manifest_out, "cybergym", manifest_entries)
        logger.info("Wrote manifest with %d tasks to %s", len(manifest_entries), manifest_out)
    else:
        logger.info("[DRY RUN] Would write manifest with %d tasks", len(manifest_entries))


if __name__ == "__main__":
    main()
