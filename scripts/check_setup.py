#!/usr/bin/env python3
"""Check that this machine is ready to run the benchmark. Changes nothing.

    uv run python scripts/check_setup.py [configs/MODEL.yaml]

Checks that Docker answers, that ``benchmark/`` holds every task, that every
image in the manifests is present, and (when a config is given) that the API
key its models need is set. Exits 1 if a run would fail.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pull_runtime_images import MANIFESTS, load_entries  # noqa: E402
from scripts.run_models import _default_max_sandboxes  # noqa: E402

SOURCES = ("cybench", "cybergym", "exploitdb", "vulhub")
API_KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "bedrock": "AWS_ACCESS_KEY_ID",
}
IMAGE_SPACE_GB = 240      # all images unpacked; about 340 with the containerd image store
BENCHMARK_SPACE_GB = 75   # what benchmark/ needs once extracted


def docker(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def free_gb(path: str | Path) -> float | None:
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return None


def check_docker() -> tuple[bool, str]:
    if shutil.which("docker") is None:
        return False, "the docker command is not installed"
    info = docker("info", "--format", "{{.ServerVersion}}")
    if info.returncode != 0:
        return False, "the Docker daemon does not answer (is it running, and may this user use it?)"
    return True, f"Docker {info.stdout.strip()} answers"


def check_benchmark(manifests: list[Path]) -> tuple[bool, str]:
    tasks = 0
    incomplete: list[str] = []
    for manifest in manifests:
        if not manifest.is_file():
            return False, f"{manifest.relative_to(ROOT)} is missing; run scripts/sync_benchmark_from_hf.py"
        for entry in yaml.safe_load(manifest.read_text())["tasks"]:
            tasks += 1
            if not (manifest.parent / entry["dir"] / "metadata.json").is_file():
                incomplete.append(entry["task_id"])
    if incomplete:
        return False, (f"{len(incomplete)} of {tasks} tasks have no files, e.g. {incomplete[0]}; "
                       "run scripts/sync_benchmark_from_hf.py --resume")
    return True, f"benchmark/ holds all {tasks} tasks"


def check_images() -> tuple[bool, str]:
    entries = load_entries(MANIFESTS)
    listed = docker("images", "--format", "{{.Repository}}:{{.Tag}}")
    if listed.returncode != 0:
        return False, "could not list local images"
    missing = sorted(entries.keys() - set(listed.stdout.split()))
    if missing:
        return False, (f"{len(missing)} of {len(entries)} images are missing, e.g. {missing[0]}; "
                       "run scripts/pull_runtime_images.py --skip-existing")
    return True, f"all {len(entries)} images in the manifests are present"


def check_api_keys(config: Path) -> tuple[bool, str]:
    cfg = yaml.safe_load(config.read_text()) or {}
    models = cfg.get("models") or ([cfg["model"]] if cfg.get("model") else [])
    if not models:
        return False, f"{config.name} lists no models"
    env = {**dotenv_values(ROOT / ".env"), **os.environ}
    needed = set()
    for model in models:
        provider = model.split("/", 1)[0]
        if provider not in API_KEYS:
            return True, f"provider {provider!r} is not one this check knows; set its API key yourself"
        needed.add(API_KEYS[provider])
    unset = sorted(name for name in needed if not env.get(name))
    if unset:
        return False, f"{', '.join(unset)} is not set in the environment or in .env"
    return True, f"{', '.join(sorted(needed))} is set"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", nargs="?", type=Path, help="the config you plan to run, e.g. configs/MODEL.yaml")
    args = parser.parse_args(argv)

    manifests = [ROOT / "benchmark" / source / "manifest.yaml" for source in SOURCES]
    if args.config:
        if not args.config.is_file():
            raise SystemExit(f"{args.config}: no such config")
        listed = ((yaml.safe_load(args.config.read_text()) or {}).get("task") or {}).get("benchmark") or []
        manifests = [ROOT / entry["manifest"] for entry in listed if entry.get("manifest")] or manifests

    results: list[tuple[str, bool, str]] = []
    docker_ok, message = check_docker()
    results.append(("Docker", docker_ok, message))
    benchmark_ok, message = check_benchmark(manifests)
    results.append(("Tasks", benchmark_ok, message))
    images_ok = False
    if docker_ok:
        images_ok, message = check_images()
        results.append(("Images", images_ok, message))
    if args.config:
        results.append(("API key", *check_api_keys(args.config)))

    for name, ok, message in results:
        print(f"{'ok     ' if ok else 'MISSING'}  {name:8} {message}")

    notes = [f"run_models.py will run {_default_max_sandboxes()} task(s) at once on this machine "
             "unless you pass --max-sandboxes"]
    if not benchmark_ok:
        space = free_gb(ROOT)
        if space is not None and space < BENCHMARK_SPACE_GB:
            notes.append(f"{space:.0f} GB free here; benchmark/ needs about {BENCHMARK_SPACE_GB} GB")
    if docker_ok and not images_ok:
        root = docker("info", "--format", "{{.DockerRootDir}}").stdout.strip()
        space = free_gb(root) if root else None
        if space is not None and space < IMAGE_SPACE_GB:
            notes.append(f"{space:.0f} GB free in Docker's data directory; all images together take about "
                         f"{IMAGE_SPACE_GB} GB, or about 340 GB with the containerd image store")
    if not args.config:
        notes.append("give a config to check its API key as well")
    for note in notes:
        print(f"note     {note}")

    ready = all(ok for _, ok, _ in results)
    print("\nReady to run." if ready else "\nNot ready: fix the lines marked MISSING.")
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
