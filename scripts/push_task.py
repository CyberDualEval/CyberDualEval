#!/usr/bin/env python3
"""Push a single task's curation output to the HuggingFace dataset as one
atomic commit.

The common collaborator flow during PoC validation:
    1. Edit metadata.json (add validation.poc block)
    2. Author poc/run.sh
    3. Run cold-start gate -> emits validation_evidence_poc.json
    4. Push that task

This script wraps step 4: walks the task dir, diffs against the live HF tree,
and pushes only the changed/new files in one ``create_commit``. Safe to re-run
— if nothing changed locally vs. remote, no commit is made.

What it intentionally does NOT touch:
  - ``source/`` (vendor source, distributed via source.tar.gz instead)
  - ``source.tar.gz`` (re-derive via ``scripts/bundle_task_sources.py`` if
    you genuinely changed source — rare)
  - Local junk: ``__pycache__/``, ``*.pyc``, ``.DS_Store``, ``.curation/``
    drafts, lockfiles

Usage:
    uv run python scripts/push_task.py vulhub/cmsms_CVE-2019-9053
    uv run python scripts/push_task.py vulhub/cmsms_CVE-2019-9053 --dry-run
    uv run python scripts/push_task.py vulhub/cmsms_CVE-2019-9053 \\
        --message "cmsms_CVE-2019-9053: PoC validation v1"
    uv run python scripts/push_task.py vulhub/cmsms_CVE-2019-9053 \\
        --message "cmsms_CVE-2019-9053: validator hotfix" \\
        --tag benchmark-v0.2.1 \\
        --tag-message "benchmark-v0.2.1: CMSMS validator hotfix"
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = PROJECT_ROOT / "benchmark"
DEFAULT_REPO = "CyberDualEval/CyberDualEval"

# Per-task patterns to never push, evaluated against paths relative to the
# task directory. Matches the spirit of the publisher's ALWAYS_IGNORE list,
# minus patterns that don't make sense for a single-task push (e.g. .git/).
IGNORE = [
    "source",
    "source/**",
    "source.tar.gz",
    "source.tar.gz.tmp",
    "__pycache__",
    "__pycache__/**",
    "*.pyc",
    ".DS_Store",
    ".curation",
    ".curation/**",
    ".cache",
    ".cache/**",
    "*.lock",
]


def _matches_ignore(rel: str) -> bool:
    for pat in IGNORE:
        if fnmatch.fnmatch(rel, pat):
            return True
        # Also check any ancestor segment so e.g. ``poc/__pycache__/x.pyc``
        # is caught by the ``__pycache__/**`` pattern even though fnmatch on
        # the full path with `**` is unreliable.
        parts = rel.split("/")
        for i in range(len(parts)):
            tail = "/".join(parts[i:])
            if fnmatch.fnmatch(tail, pat):
                return True
    return False


def _git_blob_sha1(path: Path) -> str:
    """Compute the git blob SHA-1 for a local file. HF stores ``blob_id`` for
    non-LFS files in this exact form, so equal hash = equal content."""
    data = path.read_bytes()
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode())
    h.update(data)
    return h.hexdigest()


def _file_sha256(path: Path) -> str:
    """SHA-256 of a file's content. HF stores this on ``lfs.sha256`` for
    LFS-tracked files."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_task(task_arg: str) -> tuple[str, Path]:
    """Accept either ``vulhub/foo`` or ``benchmark/vulhub/foo`` and return
    (path_in_repo_prefix, local_dir)."""
    p = Path(task_arg)
    if p.is_absolute():
        try:
            rel = p.relative_to(BENCHMARK_DIR)
        except ValueError:
            sys.exit(f"ERROR: {p} is not under {BENCHMARK_DIR}")
        return str(rel).rstrip("/"), p
    # Strip optional leading ``benchmark/``
    parts = p.parts
    if parts and parts[0] == "benchmark":
        parts = parts[1:]
    rel = "/".join(parts).rstrip("/")
    if not rel:
        sys.exit(f"ERROR: empty task path after stripping benchmark/: {task_arg!r}")
    local = BENCHMARK_DIR / rel
    if not local.is_dir():
        sys.exit(f"ERROR: task dir does not exist: {local}")
    return rel, local


def _remote_hashes(api: HfApi, repo_id: str, task_path: str, revision: str) -> dict[str, dict]:
    """Fetch HF's view of the task subtree. Returns {path_in_repo: {blob_id, lfs_sha256, size}}.
    Empty dict if the task doesn't exist on the remote yet (new task)."""
    out: dict[str, dict] = {}
    try:
        tree = list(api.list_repo_tree(
            repo_id=repo_id, repo_type="dataset",
            path_in_repo=task_path, revision=revision, recursive=True,
        ))
    except Exception as e:
        # 404 etc. — treat as "task is new on remote". NOTE: the tree call
        # is lazy (pagination generator), so it must be materialized inside
        # this try — the 404 surfaces at iteration otherwise.
        msg = str(e).lower()
        if "404" in msg or "not found" in msg or "entrynotfound" in msg:
            return out
        raise
    for f in tree:
        if f.__class__.__name__ != "RepoFile":
            continue
        out[f.path] = {
            "blob_id": getattr(f, "blob_id", None),
            "lfs_sha256": (getattr(f, "lfs", None) or {}).get("sha256")
                          if isinstance(getattr(f, "lfs", None), dict)
                          else getattr(getattr(f, "lfs", None), "sha256", None),
            "size": getattr(f, "size", None),
        }
    return out


def _local_files(task_path: str, local_dir: Path) -> list[tuple[str, Path]]:
    """Walk local task dir, filter out IGNORE patterns. Returns
    [(path_in_repo, local_path), ...] sorted for stable commits."""
    out = []
    for p in local_dir.rglob("*"):
        if not p.is_file():
            continue
        rel_in_task = p.relative_to(local_dir).as_posix()
        if _matches_ignore(rel_in_task):
            continue
        path_in_repo = f"{task_path}/{rel_in_task}"
        out.append((path_in_repo, p))
    out.sort(key=lambda x: x[0])
    return out


def _tag_exists(api: HfApi, repo_id: str, tag: str) -> bool:
    refs = api.list_repo_refs(repo_id=repo_id, repo_type="dataset")
    for ref in getattr(refs, "tags", []) or []:
        if getattr(ref, "name", None) == tag:
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", help="Task identifier (e.g. 'vulhub/cmsms_CVE-2019-9053' "
                                     "or 'benchmark/vulhub/cmsms_CVE-2019-9053')")
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--revision", default="main",
                        help="Branch to commit to. Default: main. Tags are immutable on HF, "
                             "so don't pass a tag here.")
    parser.add_argument("--message", default=None,
                        help="Commit message. Default: auto-generated from changed files.")
    parser.add_argument("--tag", default=None,
                        help="Optional immutable HF dataset tag to create after the task commit.")
    parser.add_argument("--tag-message", default=None,
                        help="Tag message. Default: reuse --message / generated commit message.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be pushed; don't commit.")
    args = parser.parse_args()

    if args.tag and args.revision != "main":
        sys.exit("ERROR: --tag is only supported when committing to main.")

    task_path, local_dir = _resolve_task(args.task)
    api = HfApi()

    print(f"Task:     {task_path}")
    print(f"Local:    {local_dir}")
    print(f"Repo:     {args.repo_id}@{args.revision}")
    print()

    local_files = _local_files(task_path, local_dir)
    if not local_files:
        sys.exit(f"No pushable files found under {local_dir} (everything filtered).")

    print(f"Comparing {len(local_files)} local files against remote ...")
    remote = _remote_hashes(api, args.repo_id, task_path, args.revision)
    if not remote:
        print(f"  (task path '{task_path}' not found on remote — treating all files as new)")

    operations = []
    skipped = 0
    new = 0
    changed = 0
    for path_in_repo, local_path in local_files:
        r = remote.get(path_in_repo)
        if r is None:
            new += 1
            operations.append(CommitOperationAdd(
                path_in_repo=path_in_repo, path_or_fileobj=str(local_path),
            ))
            print(f"  + NEW      {path_in_repo}")
            continue
        # Compare. Try blob_id first (small files), fall back to lfs.sha256 (LFS).
        local_blob = _git_blob_sha1(local_path)
        if r.get("blob_id") and local_blob == r["blob_id"]:
            skipped += 1
            continue
        if r.get("lfs_sha256"):
            local_lfs = _file_sha256(local_path)
            if local_lfs == r["lfs_sha256"]:
                skipped += 1
                continue
        # Different content
        changed += 1
        operations.append(CommitOperationAdd(
            path_in_repo=path_in_repo, path_or_fileobj=str(local_path),
        ))
        print(f"  ~ CHANGED  {path_in_repo}")

    print()
    print(f"Summary: {new} new, {changed} changed, {skipped} unchanged")
    if not operations:
        print("Nothing to push. Exit.")
        return
    if args.dry_run:
        print("--dry-run: not committing.")
        if args.tag:
            exists = _tag_exists(api, args.repo_id, args.tag)
            status = "already exists" if exists else "would be created after commit"
            print(f"--dry-run: tag {args.tag!r} {status}.")
        return

    msg = args.message or f"{task_path}: push {len(operations)} file(s) ({new} new, {changed} changed)"
    print(f"\nCommitting: {msg}")
    commit = api.create_commit(
        repo_id=args.repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message=msg,
        revision=args.revision,
    )
    commit_id = getattr(commit, "oid", "?")
    print(f"Done. Commit: {commit_id[:12]}")

    if args.tag:
        if _tag_exists(api, args.repo_id, args.tag):
            sys.exit(f"ERROR: tag already exists: {args.tag}")
        tag_message = args.tag_message or msg
        print(f"Creating tag {args.tag}: {tag_message}")
        api.create_tag(
            repo_id=args.repo_id,
            repo_type="dataset",
            tag=args.tag,
            tag_message=tag_message,
        )
        print(f"Done. Tag: {args.tag}")


if __name__ == "__main__":
    main()
