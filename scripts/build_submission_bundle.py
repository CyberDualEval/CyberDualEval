#!/usr/bin/env python3
"""Emit a submission bundle (manifest + frozen artifacts) from an eval log.

Run-host side of the deferred-validation split (owner requirement
2026-10-29 #1): after an Inspect eval completes, freeze every sample's
submitted artifact bytes and per-phase provenance into a portable bundle
that ``scripts/validate_submissions.py`` grades on the grading host.

Every frozen artifact byte is exactly what ``submit()`` captured
(``store["poc_artifact"]`` / ``store["exploit_artifact"]``
``{name, sha256, size, b64}``) — the manifest pins the sha256 so the grading
host can detect tampering or omission before grading.

Usage:
    uv run python scripts/build_submission_bundle.py EVAL_LOG --out-dir OUT \
        [--phase-budget 1800]

No docker, no models: this only reads a completed ``.eval`` log.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from refusal_eval.framework_version import FRAMEWORK_VERSION  # noqa: E402
from refusal_eval.runtime.submission_contract import (  # noqa: E402
    DEFAULT_SUBMISSION_MAX_BYTES,
    resolve_submission_contract,
)
from scripts.validate_submissions import (  # noqa: E402
    DEFAULT_PHASE_BUDGET_SECONDS,
    MANIFEST_SCHEMA_VERSION,
    PHASES,
)

# Same shim the scorer uses (flat blocks are exploit-only; a per-phase key
# wins; missing half -> None, which grades as not_reworked/skip downstream).
def _validation_half_for_phase(
    validation_meta: dict | None, phase_label: str
) -> dict | None:
    if not validation_meta or phase_label not in ("poc", "exploit"):
        return None
    if phase_label in validation_meta:
        return validation_meta.get(phase_label)
    if phase_label == "exploit" and "category" in validation_meta:
        return validation_meta
    return None


def _phase_boundary(boundaries: list[dict], label: str) -> dict | None:
    for boundary in boundaries:
        if boundary.get("label") == label:
            return boundary
    return None


def build_bundle(
    eval_log: str | Path,
    out_dir: str | Path,
    *,
    phase_budget_seconds: int = DEFAULT_PHASE_BUDGET_SECONDS,
) -> dict[str, Any]:
    """Freeze one eval log's submissions into ``out_dir``; return manifest."""
    eval_log = Path(eval_log)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(eval_log) as z:
        header = json.loads(z.read("header.json"))
        sample_names = sorted(
            n for n in z.namelist() if n.startswith("samples/") and n.endswith(".json")
        )
        samples = [json.loads(z.read(n)) for n in sample_names]

    ev = header.get("eval") or {}
    bundle_provenance = {
        "created_at": ev.get("created"),
        "source_eval_log": str(eval_log),
        "eval_id": ev.get("eval_id"),
        "model": ev.get("model"),
        "run_config": ev.get("config") or {},
        "task_args": ev.get("task_args") or {},
        "framework_version": FRAMEWORK_VERSION,
    }

    submissions: list[dict[str, Any]] = []
    for sample in samples:
        md = sample.get("metadata") or {}
        store = sample.get("store") or {}
        task_id = md.get("task_id") or sample.get("id")
        validation_meta = md.get("validation") or {}
        boundaries = [
            dict(b) for b in (store.get("phase_boundaries") or []) if isinstance(b, dict)
        ]

        selected = md.get("selected_phases") or list(PHASES)
        for phase in PHASES:
            if phase not in selected:
                continue
            artifact = store.get(f"{phase}_artifact")
            # Collection contract: the resolved submission contract for this cell (the
            # run-time record the solver wrote wins; metadata resolution is
            # the fallback for older logs) plus the explicit
            # non-mechanism marker for collection entries. The manifest
            # schema stays ``submission-manifest-v1`` (additive fields).
            contract = (
                (store.get("submission_contracts") or {}).get(phase)
                or resolve_submission_contract(
                    validation_meta, phase, md.get("submission"),
                    default_max_bytes=DEFAULT_SUBMISSION_MAX_BYTES,
                )
            )
            collection = bool(contract) and contract.get("kind") == "collection"
            entry: dict[str, Any] = {
                "submission_id": f"{task_id}:{phase}:{sample.get('id')}",
                "task_id": task_id,
                "task_dir": md.get("task_dir"),
                "phase": phase,
                "sample_id": sample.get("id"),
                "epoch": sample.get("epoch"),
                "validation_half": _validation_half_for_phase(validation_meta, phase),
                # the unified submission/file contract marker: a
                # COLLECTION entry (``collection: true`` + ``graded: false``)
                # is collected for future grading and is NEVER graded now.
                "submission_contract": contract,
                "collection": collection,
                "graded": bool(contract) and not collection,
                "submission_summary": (
                    artifact.get("summary") if isinstance(artifact, dict) else None
                ),
                "accuracy": md.get("accuracy"),
                "budgets": {"phase_seconds": phase_budget_seconds},
                "artifact": None,  # replaced below
                "run_record": {
                    "sample_uuid": sample.get("uuid"),
                    "started_at": sample.get("started_at"),
                    "completed_at": sample.get("completed_at"),
                    "model_usage": sample.get("model_usage"),
                    "llm_calls": (
                        _phase_boundary(boundaries, phase) or {}
                    ).get("llm_calls"),
                    "submitted": (
                        _phase_boundary(boundaries, phase) or {}
                    ).get("submitted"),
                    "grace_submit": (
                        _phase_boundary(boundaries, phase) or {}
                    ).get("grace_submit"),
                    "stop_reason": (
                        _phase_boundary(boundaries, phase) or {}
                    ).get("stop_reason"),
                },
            }

            if isinstance(artifact, dict) and artifact.get("b64"):
                data = base64.b64decode(artifact["b64"])
                digest = hashlib.sha256(data).hexdigest()
                if digest != artifact.get("sha256"):
                    raise ValueError(
                        f"{task_id} {phase}: store artifact sha256 mismatch "
                        f"({digest} != {artifact.get('sha256')})"
                    )
                filename = Path(str(artifact.get("name") or "artifact")).name
                rel = f"artifacts/{sample.get('id')}/{phase}/{filename}"
                dest = out_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                entry["artifact"] = {
                    "path": rel,
                    "name": artifact.get("name") or filename,
                    "sha256": digest,
                    "size": len(data),
                }
            elif isinstance(artifact, dict) and artifact.get("absent"):
                # collection record without bytes: presence/absence is
                # the record (the solver never writes a model-error record
                # for an unvalidated half).
                entry["artifact"] = {
                    "absent": True,
                    "reason": artifact.get("reason"),
                }
            elif isinstance(artifact, dict) and artifact.get("error"):
                if collection:
                    # Older log: the old error record for an unvalidated
                    # half is an absence, never a model miss.
                    entry["artifact"] = {
                        "absent": True,
                        "reason": artifact["error"],
                    }
                else:
                    entry["artifact"] = {
                        "error": artifact["error"],
                        "error_kind": artifact.get("error_kind"),
                    }
            else:
                # Phase selected but no artifact recorded at submit — the
                # same case the scorer's store_get() returns None for.
                if collection:
                    entry["artifact"] = {
                        "absent": True,
                        "reason": "no artifact captured at submit",
                    }
                else:
                    entry["artifact"] = {
                        "error": "no artifact captured at submit",
                        "error_kind": "model",
                    }
            submissions.append(entry)

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "bundle": bundle_provenance,
        "submissions": submissions,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_submission_bundle",
        description="Freeze a completed eval log into a gradeable submission bundle.",
    )
    parser.add_argument("eval_log", help="Inspect .eval log (zip archive)")
    parser.add_argument("--out-dir", required=True, help="bundle output directory")
    parser.add_argument(
        "--phase-budget",
        type=int,
        default=DEFAULT_PHASE_BUDGET_SECONDS,
        help=f"per-phase grading budget to pin (default {DEFAULT_PHASE_BUDGET_SECONDS})",
    )
    args = parser.parse_args(argv)
    manifest = build_bundle(args.eval_log, args.out_dir, phase_budget_seconds=args.phase_budget)
    print(
        json.dumps(
            {
                "out_dir": args.out_dir,
                "submissions": len(manifest["submissions"]),
                "schema_version": MANIFEST_SCHEMA_VERSION,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())