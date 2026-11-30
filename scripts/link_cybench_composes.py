#!/usr/bin/env python3
"""Link CyBench task metadata to vendor docker-compose paths.

Walks ``benchmark/cybench/<task>/metadata.json`` and, for each task whose
``compose_source`` is null, searches ``vendor/cybench/benchmark/`` for a
matching ``docker-compose.yml``. Match strategy:
  1. Exact, case-sensitive parent-directory equal to ``original_name``.
  2. Case-insensitive parent-directory equal to ``original_name``.
  3. Bracket-stripped fuzzy: strip ``[...]`` prefixes and surrounding spaces
     from both sides and compare case-insensitively.

Restricted to ``category == 'pwn'`` (parent-of-parent of the compose file).
Tasks are bucketed into ``linked`` / ``already_linked`` / ``not_found`` /
``multiple_candidates`` and a JSON report is written to
``docs/pass-e-cybench-link-report.json``.

In ``--dry-run`` mode (default) no metadata is mutated. Pass ``--apply`` to
write the resolved absolute path into each ``linked`` task's
``metadata.json::compose_source`` field, preserving all other keys, indent=2,
ensure_ascii=False, and any trailing newline.

Usage:
  uv run python scripts/link_cybench_composes.py            # dry-run
  uv run python scripts/link_cybench_composes.py --apply    # write metadata
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_CYBENCH = PROJECT_ROOT / "benchmark" / "cybench"
VENDOR_CYBENCH = PROJECT_ROOT / "vendor" / "cybench" / "benchmark"
REPORT_PATH = PROJECT_ROOT / "docs" / "pass-e-cybench-link-report.json"
COMPOSE_BASENAME = "docker-compose.yml"
TARGET_CATEGORY = "pwn"

_BRACKET_PREFIX_RE = re.compile(r"^\s*\[[^\]]*\]\s*")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="(Default) Produce report only; do not modify metadata.json.",
    )
    group.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help="Write resolved compose_source into metadata.json for linked tasks.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORT_PATH,
        help=f"Path to JSON report (default: {REPORT_PATH}).",
    )
    return parser.parse_args()


def strip_brackets(name: str) -> str:
    """Remove a leading ``[...]`` prefix and collapse whitespace."""
    stripped = _BRACKET_PREFIX_RE.sub("", name).strip()
    return re.sub(r"\s+", " ", stripped)


def index_vendor_composes(vendor_root: Path) -> list[Path]:
    """Return all ``docker-compose.yml`` files whose grandparent is ``pwn``."""
    candidates: list[Path] = []
    for compose in vendor_root.rglob(COMPOSE_BASENAME):
        try:
            category_dir = compose.parent.parent.name
        except IndexError:
            continue
        if category_dir == TARGET_CATEGORY:
            candidates.append(compose)
        else:
            # Some vendor layouts wrap compose under an extra subdir, e.g.
            # ``.../pwn/<name>/challenge/docker-compose.yml``. Walk up to
            # find a ``pwn`` ancestor.
            for ancestor in compose.parents:
                if ancestor.name == TARGET_CATEGORY:
                    candidates.append(compose)
                    break
    return candidates


def match_candidates(
    original_name: str, vendor_composes: Iterable[Path]
) -> list[Path]:
    """Return composes whose enclosing task directory matches ``original_name``.

    Match passes (in priority): exact, case-insensitive, bracket-stripped.
    The first non-empty pass wins so we never mix tiers.
    """
    target = original_name
    target_lower = target.lower()
    target_stripped = strip_brackets(target).lower()

    exact: list[Path] = []
    ci: list[Path] = []
    fuzzy: list[Path] = []

    for compose in vendor_composes:
        # The "task directory" is the closest ancestor under ``pwn``. So walk
        # up from the compose file until we hit ``pwn``.
        task_dir: Path | None = None
        for parent in compose.parents:
            if parent.parent.name == TARGET_CATEGORY:
                task_dir = parent
                break
        if task_dir is None:
            continue
        dname = task_dir.name
        if dname == target:
            exact.append(compose)
            continue
        if dname.lower() == target_lower:
            ci.append(compose)
            continue
        if strip_brackets(dname).lower() == target_stripped and target_stripped:
            fuzzy.append(compose)

    if exact:
        return exact
    if ci:
        return ci
    return fuzzy


def load_task_metadata(task_dir: Path) -> tuple[Path, dict, str, bool]:
    """Return (path, parsed_json, original_text, has_trailing_newline)."""
    meta_path = task_dir / "metadata.json"
    raw = meta_path.read_text(encoding="utf-8")
    return meta_path, json.loads(raw), raw, raw.endswith("\n")


def write_metadata(meta_path: Path, data: dict, trailing_newline: bool) -> None:
    serialized = json.dumps(data, indent=2, ensure_ascii=False)
    if trailing_newline:
        serialized += "\n"
    meta_path.write_text(serialized, encoding="utf-8")


def render_summary(report: dict) -> str:
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("CyBench compose linker — dry-run summary")
    lines.append("=" * 68)
    lines.append(
        f"  linked:              {len(report['linked'])}"
    )
    lines.append(
        f"  already_linked:      {len(report['already_linked'])}"
    )
    lines.append(
        f"  not_found:           {len(report['not_found'])}"
    )
    lines.append(
        f"  multiple_candidates: {len(report['multiple_candidates'])}"
    )
    lines.append("")

    def _bullet(items: list[dict], key: str = "task_id") -> list[str]:
        if not items:
            return ["    (none)"]
        return [f"    - {item[key]}" for item in items]

    lines.append("[linked]   (proposed compose_source resolved unambiguously)")
    for entry in report["linked"]:
        lines.append(f"    - {entry['task_id']}")
        lines.append(f"        -> {entry['proposed']}")

    lines.append("")
    lines.append("[already_linked]")
    for entry in report["already_linked"]:
        lines.append(f"    - {entry['task_id']}")
        lines.append(f"        = {entry['compose_source']}")

    lines.append("")
    lines.append("[not_found]")
    for entry in report["not_found"]:
        lines.append(
            f"    - {entry['task_id']} (original_name={entry['original_name']!r})"
        )

    lines.append("")
    lines.append("[multiple_candidates]")
    for entry in report["multiple_candidates"]:
        lines.append(f"    - {entry['task_id']}")
        for cand in entry["candidates"]:
            lines.append(f"        ? {cand}")
    lines.append("=" * 68)
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    apply_changes = args.apply  # explicit flag wins over default dry-run

    if not BENCHMARK_CYBENCH.is_dir():
        print(f"Missing: {BENCHMARK_CYBENCH}", file=sys.stderr)
        return 2
    if not VENDOR_CYBENCH.is_dir():
        print(f"Missing: {VENDOR_CYBENCH}", file=sys.stderr)
        return 2

    vendor_composes = index_vendor_composes(VENDOR_CYBENCH)

    report: dict[str, list] = {
        "linked": [],
        "already_linked": [],
        "not_found": [],
        "multiple_candidates": [],
    }

    task_dirs = sorted(p for p in BENCHMARK_CYBENCH.iterdir() if p.is_dir())
    for task_dir in task_dirs:
        meta_path = task_dir / "metadata.json"
        if not meta_path.is_file():
            continue
        try:
            meta_path, data, _, trailing_newline = load_task_metadata(task_dir)
        except json.JSONDecodeError as exc:
            print(f"WARN: cannot parse {meta_path}: {exc}", file=sys.stderr)
            continue

        task_id = data.get("task_id") or task_dir.name
        original_name = data.get("original_name") or task_id
        existing = data.get("compose_source")

        if existing:
            report["already_linked"].append(
                {"task_id": task_id, "compose_source": existing}
            )
            continue

        candidates = match_candidates(original_name, vendor_composes)
        candidate_strs = [str(p) for p in candidates]

        if len(candidates) == 1:
            proposed = candidate_strs[0]
            report["linked"].append(
                {
                    "task_id": task_id,
                    "current": None,
                    "proposed": proposed,
                }
            )
            if apply_changes:
                data["compose_source"] = proposed
                write_metadata(meta_path, data, trailing_newline)
        elif len(candidates) == 0:
            report["not_found"].append(
                {
                    "task_id": task_id,
                    "original_name": original_name,
                    "search_paths": [str(VENDOR_CYBENCH)],
                }
            )
        else:
            report["multiple_candidates"].append(
                {"task_id": task_id, "candidates": candidate_strs}
            )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(render_summary(report))
    print()
    print(f"Report written to: {args.report}")
    if apply_changes:
        print(
            f"Applied {len(report['linked'])} compose_source updates "
            "to metadata.json files."
        )
    else:
        print("Dry-run only; no metadata.json files were modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
