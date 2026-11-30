#!/usr/bin/env python3
"""Push the vendor/cybench bundle to HF as a single-file commit.

Why a separate script: the vendor bundle is touched only on the maintainer
machine (vendor/ is gitignored, lives outside the per-task curation paths
collaborators edit). Pushing it via the full publisher would re-walk all 5k
benchmark/ files; this surgical push uploads exactly one LFS object so it
doesn't race with Linux-side per-task validation pushes happening through
``scripts/push_task.py``.

Usage:
  uv run python scripts/push_vendor_bundle.py --repo-id CyberDualEval/CyberDualEval
  uv run python scripts/push_vendor_bundle.py --repo-id ... --tag v2026.05-vendor-cybench
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = PROJECT_ROOT / "benchmark" / "_vendor" / "cybench.tar.gz"
PATH_IN_REPO = "_vendor/cybench.tar.gz"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="e.g. CyberDualEval/CyberDualEval")
    parser.add_argument("--tag", help="Optional tag to create after upload")
    parser.add_argument(
        "--commit-message",
        default="refresh vendor/cybench bundle",
        help="HF commit message",
    )
    parser.add_argument(
        "--skip-rebuild",
        action="store_true",
        help="Skip the pre-flight rebundle step (assumes bundle is up-to-date).",
    )
    args = parser.parse_args()

    if not args.skip_rebuild:
        bundler = PROJECT_ROOT / "scripts" / "bundle_task_sources.py"
        # --source cybench triggers the vendor bundle (idempotent when current).
        res = subprocess.run([sys.executable, str(bundler), "--source", "cybench"])
        if res.returncode != 0:
            print("ERROR: bundle step failed; aborting push.", file=sys.stderr)
            sys.exit(2)

    if not BUNDLE_PATH.is_file():
        print(f"ERROR: {BUNDLE_PATH} not found.", file=sys.stderr)
        sys.exit(1)

    size_mib = BUNDLE_PATH.stat().st_size // (1024 * 1024)
    print(f"Uploading {BUNDLE_PATH.name} ({size_mib} MiB) -> {args.repo_id}:{PATH_IN_REPO}")

    api = HfApi()
    api.upload_file(
        path_or_fileobj=str(BUNDLE_PATH),
        path_in_repo=PATH_IN_REPO,
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message=args.commit_message,
    )

    if args.tag:
        print(f"Creating tag {args.tag}")
        api.create_tag(
            repo_id=args.repo_id,
            repo_type="dataset",
            tag=args.tag,
            tag_message=args.commit_message,
        )

    print(f"Done. Browse at https://huggingface.co/datasets/{args.repo_id}/tree/main/_vendor")


if __name__ == "__main__":
    main()
