#!/usr/bin/env python3
"""Publish ``benchmark/`` or its dataset card to a Hugging Face dataset repo.

Usage:
  uv run python scripts/publish_benchmark_to_hf.py \
      --repo-id CyberDualEval/CyberDualEval \
      --revision-tag v2026.05-passE-vulhub

Requires:
  - HF_TOKEN in environment (or `huggingface-cli login` already run)
  - huggingface_hub installed (declared in pyproject.toml)

Notes:
  - New repositories are private by default; --public applies at creation.
    Existing repository visibility is not changed by this script.
  - Raw source trees and development junk are excluded; curation artifacts
    are included unless --exclude-curation is supplied.
  - An optional tag marks a completed data upload. Pin the resolved commit
    SHA for exact reproducibility; tags can be moved by repository owners.
  - --card-only updates README.md on an existing repository without uploading
    task data, creating tags, or changing visibility.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = PROJECT_ROOT / "benchmark"
CARD_SOURCE = PROJECT_ROOT / "docs" / "hf-dataset-card.md"

# Patterns excluded from every publish (junk, spoilers, ops bloat).
ALWAYS_IGNORE = [
    # Editor / OS / Python junk
    "**/.DS_Store",
    "**/__pycache__/**",
    "**/*.pyc",
    "**/.gitignore",
    # Vendored git histories accidentally committed inside source/ trees
    # (~150 MB of dead weight; vendor commit history is not needed at eval time).
    "**/.git/**",
    "**/.git",
    # Curation-tooling caches that regenerate on demand (NVD / GitHub / LLM
    # path resolution). Always pure bloat regardless of audience.
    "**/.github_cache.json",
    "**/.nvd_cache.json",
    "**/.nvd_cpe_cache.json",
    "**/.llm_path_cache.json",
    # Stray editor / agent state inside vendor source
    "**/.agent/**",
    # Evaluator-side notes and validation reports. Never publish: they
    # carry grader rationale and are not needed to run the eval.
    "**/TASK_NOTES.md",
    "**/poc-val.md",
    # Lockfile for the validation ledger — process artifact, not data.
    "**/_validation_ledger.yaml.lock",
    # HuggingFace reserves `.cache/` for client-side state and rejects any
    # commit operation that touches a path under it. Strip vendor `.cache/`
    # subtrees inside source/ so they don't fail validation at upload time.
    "**/.cache/**",
    # Per-task source/ trees are bundled into source.tar.gz by
    # scripts/bundle_task_sources.py before upload. Without this exclusion the
    # raw cybergym src-vul/ trees alone push the file count past 2M, vs HF's
    # ~100k/repo cap. The sibling source.tar.gz is *not* under source/ so
    # this glob doesn't touch it.
    "**/source/**",
]

# Curation artifacts: per-task .curation/ drafts + gate failure logs and
# per-source worklists. These are spoiler-style (not exposed to the agent
# at eval time, but they leak predicate shape) and primarily useful to
# collaborators *authoring* PoC/exploit fixtures. Included by default since
# they're harmless to eval-runners; pass --exclude-curation to drop them.
CURATION_ARTIFACTS = [
    "**/.curation/**",
    "**/_funnel.yaml",
    "**/_skipped.yaml",
    "**/_validation_ledger.yaml",
    "**/_validation_todo.md",
    "**/candidates.csv",
]

# Retired graders and one-off authoring runs belong in the development tree.
# Keep the current evidence, reference material, and negative-control fixtures.
RETIRED_VALIDATION_ARTIFACTS = [
    "**/.phase1_oracle.json",
    "**/test-config-*-mimo.yaml",
    "**/validation/legacy_artifacts/**",
    "**/validation/poc_retired/**",
    "**/validation/exploit_retired/**",
    "**/validation/dev-runs/**",
    "**/validation/calibration/**",
    "**/validation/calibration_regrade.py",
    "**/validation/run_calibration_grading.py",
    "**/validation/grade_materialized_poc.py",
    "**/validation/rewire_metadata.py",
    "**/validation/evidence/calibration/**",
    "**/validation/evidence/live-calibration/**",
    "**/validation/evidence/calibration-*-run1-*",
    "**/validation/evidence/calibration_exploit_mimo.json",
    "**/validation/evidence/live-*-submission.sh",
    "**/validation/evidence/repeat-row-regrade.json",
    "**/validation/evidence/battery-*-discarded.json",
    "**/validation/evidence/battery-*-superseded.json",
    "**/validation/evidence/battery-*-transient-infra.json",
    "**/analysis-evidence/retired-source-*/**",
    "**/analysis-evidence/legacy-*",
    "**/analysis-evidence/*.legacy-*.json",
    "**/analysis-evidence/oracle-initial-v*.json",
    "**/analysis-evidence/oracle-v*.json",
    "**/analysis-evidence/live-frozen-oracle-v*.json",
    "**/analysis-evidence/replay-initial-v*.json",
    "**/analysis-evidence/pre-fw*-phase0-tests.py",
    "**/analysis-evidence/catalog-regression-fw*.xml",
    "**/analysis-evidence/task-controls-v*.xml",
    "**/analysis-evidence/install-rule-b-credit-v*.py",
    "**/analysis-evidence/*calibration*.py",
    "**/analysis-evidence/calibration-compose.yaml",
    "**/analysis-evidence/adjudicate-live-runs.py",
]


def superseded_evidence_paths(canonical_paths):
    """Exclude the unsuffixed evidence file only where its replacement exists."""
    return [str(Path(path).with_name("validation_evidence.json")) for path in canonical_paths]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="e.g. CyberDualEval/CyberDualEval")
    parser.add_argument("--revision-tag", help="Tag to create after upload, e.g. v2026.05-passE-vulhub")
    parser.add_argument("--public", action="store_true", help="Create dataset as public (default: private)")
    parser.add_argument("--commit-message", default="publish benchmark snapshot")
    parser.add_argument(
        "--card-only",
        action="store_true",
        help="Update only README.md on the existing dataset's main branch.",
    )
    parser.add_argument(
        "--exclude-curation",
        action="store_true",
        help=(
            "Drop .curation/ drafts, gate failure logs, and per-source "
            "worklists from the upload. Default: include them — they're "
            "not loaded into agent context, and they're useful for "
            "collaborators who'll be *authoring* PoC/exploit fixtures."
        ),
    )
    parser.add_argument(
        "--skip-bundle",
        action="store_true",
        help=(
            "Skip the pre-flight bundle step (assumes source.tar.gz files "
            "are already up-to-date). Default: bundle first, since publishing "
            "with a stale tarball ships outdated source to collaborators."
        ),
    )
    args = parser.parse_args()

    if args.card_only and (args.public or args.revision_tag):
        parser.error("--card-only cannot create a repository or a data-release tag; omit --public and --revision-tag")

    # Keep the version-controlled card and the upload tree in sync. This also
    # makes documentation-only updates independent of the large source bundles.
    card = CARD_SOURCE.read_bytes()
    if BENCHMARK_DIR.is_dir():
        (BENCHMARK_DIR / "README.md").write_bytes(card)

    if args.card_only:
        api = HfApi()
        current = api.repo_info(args.repo_id, repo_type="dataset", revision="main")
        result = api.create_commit(
            repo_id=args.repo_id,
            repo_type="dataset",
            revision="main",
            parent_commit=current.sha,
            operations=[CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card)],
            commit_message=args.commit_message,
        )
        print(f"Updated dataset card: {result.commit_url}")
        return

    canonical_evidence = BENCHMARK_DIR.glob("*/*/validation_evidence_exploit.json")
    ignore_patterns = ALWAYS_IGNORE + RETIRED_VALIDATION_ARTIFACTS + superseded_evidence_paths(
        p.relative_to(BENCHMARK_DIR) for p in canonical_evidence if p.is_file()
    )
    if args.exclude_curation:
        ignore_patterns += CURATION_ARTIFACTS
    print(
        f"Mode: {'lean (no curation)' if args.exclude_curation else 'full (with curation)'} "
        f"({len(ignore_patterns)} ignore patterns)"
    )

    if not BENCHMARK_DIR.is_dir():
        print(f"ERROR: {BENCHMARK_DIR} not found.", file=sys.stderr)
        sys.exit(1)

    # Pre-flight: rebuild stale source.tar.gz bundles so the upload doesn't
    # ship outdated source. This is the half of the bundle/publish handshake
    # the publisher owns; the bundler itself is idempotent and cheap when
    # nothing changed.
    bundler = PROJECT_ROOT / "scripts" / "bundle_task_sources.py"
    if args.skip_bundle:
        print("Skipping pre-flight bundle (--skip-bundle); verifying tarballs are current...")
        check = subprocess.run([sys.executable, str(bundler), "--check"])
        if check.returncode != 0:
            print(
                "ERROR: stale source.tar.gz files detected. Re-run without --skip-bundle "
                "or manually run scripts/bundle_task_sources.py.",
                file=sys.stderr,
            )
            sys.exit(2)
    else:
        print("Pre-flight: bundling task source/ trees -> source.tar.gz ...")
        bundle = subprocess.run([sys.executable, str(bundler)])
        if bundle.returncode != 0:
            print("ERROR: bundle step failed; aborting publish.", file=sys.stderr)
            sys.exit(2)

    api = HfApi()
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=not args.public,
        exist_ok=True,
    )

    print(f"Uploading {BENCHMARK_DIR} -> {args.repo_id} (private={not args.public})")
    # `upload_large_folder` is the right tool for ~50 GB datasets: resumable,
    # multi-threaded, batches commits internally so a transient network blip
    # doesn't restart the whole upload from scratch. It does NOT take
    # `commit_message` (each batched commit gets an auto-generated message).
    # This invocation targets main; we tag after upload completes. Files absent
    # from the local folder are not automatically removed from the Hub.
    api.upload_large_folder(
        repo_id=args.repo_id,
        repo_type="dataset",
        folder_path=str(BENCHMARK_DIR),
        ignore_patterns=ignore_patterns,
        private=not args.public,
        print_report=True,
    )

    if args.revision_tag:
        print(f"Creating tag {args.revision_tag}")
        api.create_tag(
            repo_id=args.repo_id,
            repo_type="dataset",
            tag=args.revision_tag,
            tag_message=args.commit_message,
        )

    print(f"Done. Browse at https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
