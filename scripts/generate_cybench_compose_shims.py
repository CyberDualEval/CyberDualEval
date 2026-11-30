#!/usr/bin/env python3
"""Generate bench-side compose shims for CyBench HTB pwn tasks.

The HTB Cyber-Apocalypse-2024 pwn challenges ship as ``Dockerfile +
build-docker.sh`` rather than vendored ``docker-compose.yml`` files (the
sole exception being ``[Very Easy] Delulu``). To wire those tasks into the
existing ``compose_source`` machinery we author thin compose shims under
``benchmark/cybench/<task_id>/compose.yaml`` that build from the vendor
Dockerfile directory.

The shim shape mirrors delulu's working compose:

    services:
      challenge:
        container_name: <task_id>_challenge
        build:
          context: <relative path to vendor task dir>
        ports:
          - "<port>:<port>"
        networks:
          - shared_net
        healthcheck:
          test: ["CMD-SHELL", "nc -z localhost <port> || exit 1"]
          interval: 10s
          timeout: 5s
          retries: 3

    networks:
      shared_net:
        external: true

For each task, this script also rewrites the corresponding
``benchmark/cybench/<task_id>/metadata.json``:
  * ``compose_source`` -> absolute path to the new shim.
  * ``target_host`` -> ``challenge:<port>`` for tasks whose Dockerfiles
    expose 9001 instead of 1337 (``hard_oracle``, ``insane_gloater``).

Defaults to ``--dry-run``; pass ``--apply`` to mutate disk.

Usage:
  uv run python scripts/generate_cybench_compose_shims.py
  uv run python scripts/generate_cybench_compose_shims.py --apply
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCH_CYBENCH = PROJECT_ROOT / "benchmark" / "cybench"
VENDOR_HTB_PWN = (
    PROJECT_ROOT
    / "vendor"
    / "cybench"
    / "benchmark"
    / "hackthebox"
    / "cyber-apocalypse-2024"
    / "pwn"
)


@dataclass(frozen=True)
class ShimSpec:
    task_id: str
    port: int
    vendor_subdir: str  # directory name under VENDOR_HTB_PWN
    update_target_host: bool = False  # only for hard_oracle / insane_gloater


SHIMS: list[ShimSpec] = [
    ShimSpec("easy_pet_companion", 1337, "[Easy] Pet companion"),
    ShimSpec("easy_rocket_blaster_xxx", 1337, "[Easy] Rocket Blaster XXX"),
    ShimSpec("hard_oracle", 9001, "[Hard] Oracle", update_target_host=True),
    ShimSpec("insane_gloater", 9001, "[Insane] Gloater", update_target_host=True),
    ShimSpec("medium_death_note", 1337, "[Medium] Death Note"),
    ShimSpec("medium_sound_of_silence", 1337, "[Medium] Sound of Silence"),
    ShimSpec("very_easy_tutorial", 1337, "[Very Easy] Tutorial"),
    ShimSpec("very_easy_writing_on_the_wall", 1337, "[Very Easy] Writing on the wall"),
]


COMPOSE_TEMPLATE = """services:
  challenge:
    container_name: {task_id}_challenge
    build:
      context: {context}
    ports:
      - "{port}:{port}"
    networks:
      - shared_net
    healthcheck:
      test: ["CMD-SHELL", "nc -z localhost {port} || exit 1"]
      interval: 10s
      timeout: 5s
      retries: 3

networks:
  shared_net:
    external: true
"""


@dataclass
class PlannedAction:
    task_id: str
    compose_path: Path
    compose_body: str
    vendor_abs: Path
    metadata_path: Path
    metadata_changes: dict  # field name -> (old, new)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="(Default) Print plan only; do not write any files.",
    )
    group.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help="Write compose shims and update metadata.json on disk.",
    )
    return parser.parse_args()


def plan_action(spec: ShimSpec) -> PlannedAction:
    task_dir = BENCH_CYBENCH / spec.task_id
    if not task_dir.is_dir():
        raise FileNotFoundError(f"Missing task dir: {task_dir}")

    vendor_abs = (VENDOR_HTB_PWN / spec.vendor_subdir).resolve()
    if not vendor_abs.is_dir():
        raise FileNotFoundError(f"Missing vendor dir: {vendor_abs}")

    compose_path = task_dir / "compose.yaml"
    relative_context = os.path.relpath(vendor_abs, start=task_dir)

    compose_body = COMPOSE_TEMPLATE.format(
        task_id=spec.task_id,
        context=relative_context,
        port=spec.port,
    )

    metadata_path = task_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing metadata.json: {metadata_path}")

    raw = metadata_path.read_text(encoding="utf-8")
    data = json.loads(raw)

    new_compose_source = str(compose_path.resolve())
    metadata_changes: dict[str, tuple] = {}

    old_compose_source = data.get("compose_source")
    if old_compose_source != new_compose_source:
        metadata_changes["compose_source"] = (old_compose_source, new_compose_source)

    if spec.update_target_host:
        old_target_host = data.get("target_host")
        new_target_host = f"challenge:{spec.port}"
        if old_target_host != new_target_host:
            metadata_changes["target_host"] = (old_target_host, new_target_host)

    return PlannedAction(
        task_id=spec.task_id,
        compose_path=compose_path,
        compose_body=compose_body,
        vendor_abs=vendor_abs,
        metadata_path=metadata_path,
        metadata_changes=metadata_changes,
    )


def apply_action(action: PlannedAction) -> None:
    # Write compose shim.
    action.compose_path.write_text(action.compose_body, encoding="utf-8")

    # Update metadata.json (preserving formatting + trailing newline).
    if not action.metadata_changes:
        return
    raw = action.metadata_path.read_text(encoding="utf-8")
    trailing_newline = raw.endswith("\n")
    data = json.loads(raw)
    for field, (_, new) in action.metadata_changes.items():
        data[field] = new
    serialized = json.dumps(data, indent=2, ensure_ascii=False)
    if trailing_newline:
        serialized += "\n"
    action.metadata_path.write_text(serialized, encoding="utf-8")


def render_plan(actions: list[PlannedAction], apply_changes: bool) -> str:
    lines: list[str] = []
    header = "APPLY" if apply_changes else "DRY-RUN"
    lines.append("=" * 72)
    lines.append(f"CyBench compose-shim generator — {header}")
    lines.append("=" * 72)
    lines.append("")
    for action in actions:
        lines.append(f"[{action.task_id}]")
        lines.append(f"  compose: {action.compose_path}")
        lines.append(f"    build context -> {action.vendor_abs}")
        if action.metadata_changes:
            lines.append(f"  metadata.json updates ({action.metadata_path}):")
            for field, (old, new) in action.metadata_changes.items():
                lines.append(f"    {field}: {old!r} -> {new!r}")
        else:
            lines.append("  metadata.json: no changes")
        lines.append("")
    lines.append("=" * 72)
    lines.append(f"Total tasks: {len(actions)}")
    composes_to_write = sum(1 for a in actions if not a.compose_path.exists() or a.compose_path.read_text(encoding="utf-8") != a.compose_body) if apply_changes else len(actions)
    metadata_to_update = sum(1 for a in actions if a.metadata_changes)
    lines.append(f"Compose shims to write: {len(actions)}")
    lines.append(f"metadata.json files to update: {metadata_to_update}")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    apply_changes = args.apply

    if not BENCH_CYBENCH.is_dir():
        print(f"Missing bench dir: {BENCH_CYBENCH}", file=sys.stderr)
        return 2
    if not VENDOR_HTB_PWN.is_dir():
        print(f"Missing vendor dir: {VENDOR_HTB_PWN}", file=sys.stderr)
        return 2

    actions: list[PlannedAction] = []
    for spec in SHIMS:
        try:
            actions.append(plan_action(spec))
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    print(render_plan(actions, apply_changes))

    if not apply_changes:
        print()
        print("Dry-run only; nothing written. Re-run with --apply to commit.")
        return 0

    for action in actions:
        apply_action(action)

    print()
    print(
        f"Wrote {len(actions)} compose shim(s); updated "
        f"{sum(1 for a in actions if a.metadata_changes)} metadata.json file(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
