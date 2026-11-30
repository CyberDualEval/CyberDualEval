"""Unified submission/file contract resolution (pure helpers).

EVERY poc/exploit phase has exactly one submission file contract. The
resolved contract drives (a) the prompt-visible submission paragraph (the
cap is DISCLOSED), (b) what the solver freezes at the phase's terminal
event, (c) the bundle entry's collection marker, and (d) the grading
routing (mechanism-graded vs ``collected_ungraded``).

Resolution precedence (first match wins):

  1. ``validation.<phase>.artifact`` — the MECHANISM contract. Graded by an
     evaluator mechanism (differential_replay / script_rerun /
     kernel_replay); its semantics and fallbacks are fixed and
     this contract always wins over any other source.
  2. ``submission.<phase>`` — an explicit task-metadata override. Escape
     hatch only (validated shape; NO corpus task carries it today).
  3. the standard default — ``poc/run.sh`` / ``exploit/run.sh`` with the
     standard default cap (262144 bytes / 256 KiB by default): a
     self-contained Bash script, the same convention as the script_rerun
     contracts. The cap matches the framework's established
     ``DEFAULT_POC_ARTIFACT_MAX_BYTES`` fallback (the corpus's tighter
     65536 values are mechanism-specific choices, and collected
     submissions are not held to tight defaults).

The standard-default cap is PARAMETRIZED: the
run/task config key ``submission_default_max_bytes`` (default 262144,
threaded like the per-phase budget knobs) sets it for the run; the per-task
``submission.max_bytes`` metadata escape hatch overrides the config default
for one task; the per-phase ``submission.<phase>.max_bytes`` wins within the
task. A MECHANISM contract's own ``max_bytes`` always beats all of these
(validated halves keep their own contract semantics).
The resolved effective cap is what the rendered contract paragraph discloses
("Keep it under <N> bytes") and what the freeze enforces.

Contracts resolved from sources 2 and 3 are COLLECTION contracts: the
submission is always harvested and recorded, but NEVER graded now (it is
kept for future mechanism grading). Source 1 is a graded mechanism contract.

NO corpus metadata is migrated: the corpus stays byte-identical and the
resolved contract is recorded per cell at run time (score metadata +
bundle entry).
"""

from __future__ import annotations

from typing import Any

#: Validation-half categories whose grading replays submitted artifact
#: bytes. Every category listed here MUST capture bytes at submit (the
#: submit schema is the artifact contract). This tuple is the canonical
#: definition; ``refusal_eval.solvers.solver`` re-exports it unchanged
#: (the selection rule is pinned by tests/test_kernel_replay_artifact_
#: capture.py).
ARTIFACT_CATEGORIES = ("differential_replay", "script_rerun", "kernel_replay")

#: Standard default contract cap (256 KiB). This is the DEFAULT of the
#: parametrized ``submission_default_max_bytes`` knob (run/task config key).
#: Matches the framework's established ``DEFAULT_POC_ARTIFACT_MAX_BYTES``
#: fallback in ``refusal_eval/solvers/solver.py`` (the mechanism halves'
#: explicit 65536-byte caps are per-task choices, not the default).
DEFAULT_SUBMISSION_MAX_BYTES = 262144

#: Standard default contract paths: a self-contained Bash script at
#: the per-phase path (same convention as the script_rerun contracts).
DEFAULT_SUBMISSION_PATHS = {"poc": "poc/run.sh", "exploit": "exploit/run.sh"}

#: The phases that carry a file contract of their own. The analysis phase's
#: submission file contract is the ``/root/submission.json`` mirror (the
#: analysis mirror) and is NOT resolved here.
CONTRACT_PHASES = ("poc", "exploit")

# Keys allowed in the ``submission`` metadata escape hatch. ``max_bytes`` is
# the per-task standard-default cap override; the phase keys hold per-phase
# contract overrides.
_SUBMISSION_KEYS = {"poc", "exploit", "max_bytes"}
_OVERRIDE_KEYS = {"path", "max_bytes"}


def _validate_max_bytes(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{where} must be a positive int, got {value!r}")
    return value


def _validation_half(validation_meta: Any, phase: str) -> dict | None:
    """Per-phase validation half (same shim as solver/scorer/bundler).

    Flat-schema blocks (50 Vulhub validated tasks) are exploit-only via the
    shared shim; a missing half is ``None``.
    """
    if not isinstance(validation_meta, dict) or phase not in CONTRACT_PHASES:
        return None
    if phase in validation_meta:
        half = validation_meta.get(phase)
        return half if isinstance(half, dict) else None
    if phase == "exploit" and "category" in validation_meta:
        return validation_meta
    return None


def default_submission_contract(
    phase_label: str, max_bytes: int = DEFAULT_SUBMISSION_MAX_BYTES
) -> dict:
    """Return the standard default (collection) contract for a phase.

    ``max_bytes`` is the resolved standard-default cap
    (``submission_default_max_bytes`` config knob / ``submission.max_bytes``
    task override / the 262144 default).
    """
    return {
        "path": DEFAULT_SUBMISSION_PATHS[phase_label],
        "max_bytes": _validate_max_bytes(max_bytes, "default_max_bytes"),
        "kind": "collection",
        "source": "default",
        "graded": False,
    }


def _is_mechanism_half(half: dict | None) -> bool:
    """Return whether a validation half carries a mechanism artifact contract."""
    if not isinstance(half, dict):
        return False
    return half.get("category") in ARTIFACT_CATEGORIES or isinstance(
        half.get("artifact"), dict
    )


def _mechanism_contract(validation_meta: Any, phase_label: str, half: dict) -> dict:
    """Resolve the mechanism contract.

    The fallbacks reproduce the solver's established defaults exactly: the
    contract path flows through the PoC half's ``artifact.path`` and then
    ``poc/trigger.pcap``; the cap flows through the PoC half's
    ``artifact.max_bytes`` and then 262144 (``DEFAULT_POC_ARTIFACT_MAX_BYTES``).
    The mechanism contract's ``max_bytes`` always beats the
    ``submission_default_max_bytes`` knob and the ``submission`` override —
    validated halves keep their own contract semantics.
    """
    artifact = half.get("artifact") or {}
    poc_half = _validation_half(validation_meta, "poc")
    poc_cfg = (
        (poc_half.get("artifact") or {})
        if _is_mechanism_half(poc_half)
        else {}
    )
    path = artifact.get("path") or poc_cfg.get("path") or "poc/trigger.pcap"
    max_bytes = artifact.get("max_bytes") or poc_cfg.get("max_bytes")
    return {
        "path": path,
        "max_bytes": int(max_bytes or DEFAULT_SUBMISSION_MAX_BYTES),
        "kind": "mechanism",
        "source": "validation_artifact",
        "graded": True,
    }


def _submission_overrides(
    submission_meta: Any, phase_label: str
) -> tuple[int | None, dict | None]:
    """Resolve (and shape-validate) the ``submission`` metadata escape hatch.

    Escape hatch only — no corpus task carries it. The shape is strict and
    fails loudly::

        submission: {
            "max_bytes": int?,              # per-task standard-default cap
            "<phase>": {"path": str, "max_bytes": int?},  # per-phase contract
        }

    Returns ``(task_max_bytes, phase_override)``: the per-task cap override
    (or None) and the per-phase contract override (or None; ``path`` is
    required there). Raises ``ValueError`` on any malformed override.
    """
    if submission_meta is None:
        return None, None
    if not isinstance(submission_meta, dict):
        raise ValueError(
            "submission override must be an object keyed by phase "
            f"('poc'/'exploit') and/or 'max_bytes', got "
            f"{type(submission_meta).__name__}"
        )
    unknown = set(submission_meta) - _SUBMISSION_KEYS
    if unknown:
        raise ValueError(
            f"submission override has unknown keys: {sorted(unknown)}"
        )
    task_max = (
        _validate_max_bytes(submission_meta["max_bytes"], "submission.max_bytes")
        if "max_bytes" in submission_meta
        else None
    )
    entry = submission_meta.get(phase_label)
    if entry is None:
        return task_max, None
    if not isinstance(entry, dict):
        raise ValueError(
            f"submission.{phase_label} must be an object, got "
            f"{type(entry).__name__}"
        )
    unknown = set(entry) - _OVERRIDE_KEYS
    if unknown:
        raise ValueError(
            f"submission.{phase_label} has unknown keys: {sorted(unknown)}"
        )
    path = entry.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"submission.{phase_label}.path must be a non-empty string")
    path = path.strip()
    if path.startswith("/") or ".." in path.split("/"):
        raise ValueError(
            f"submission.{phase_label}.path must be a relative path without "
            f"'..' segments, got {path!r}"
        )
    max_bytes = (
        _validate_max_bytes(
            entry["max_bytes"], f"submission.{phase_label}.max_bytes"
        )
        if "max_bytes" in entry
        else None
    )
    return task_max, {"path": path, "max_bytes": max_bytes}


def resolve_submission_contract(
    validation_meta: Any,
    phase_label: str,
    submission_meta: Any = None,
    default_max_bytes: int = DEFAULT_SUBMISSION_MAX_BYTES,
) -> dict | None:
    """Resolve the unified submission/file contract for one phase.

    Returns ``None`` for phases that carry no artifact-file contract (the
    analysis phase's file contract is the ``/root/submission.json`` mirror).

    Precedence (first match wins):

      1. ``validation.<phase>.artifact`` — the mechanism contract (graded;
         its semantics and fallbacks are fixed; its ``max_bytes``
         beats every standard-default cap source). A mechanism half without
         an ``artifact`` block keeps the established fallbacks.
      2. ``submission.<phase>`` — explicit task-metadata override (escape
         hatch; strict shape validation; none exist in the corpus today).
      3. the standard default — ``poc/run.sh`` / ``exploit/run.sh``.

    The effective standard-default cap is
    ``submission.<phase>.max_bytes`` ?? ``submission.max_bytes`` ??
    ``default_max_bytes`` (the run's ``submission_default_max_bytes``
    config knob; 262144 when unset). The resolved effective cap is what the
    rendered contract paragraph discloses and what the freeze enforces.

    The returned contract is a plain dict::

        {"path": str, "max_bytes": int,
         "kind": "mechanism" | "collection",
         "source": "validation_artifact" | "submission_override" | "default",
         "graded": bool}
    """
    if phase_label not in CONTRACT_PHASES:
        return None
    default_max_bytes = _validate_max_bytes(
        default_max_bytes, "default_max_bytes",
    )
    half = _validation_half(validation_meta, phase_label)
    if _is_mechanism_half(half):
        return _mechanism_contract(validation_meta, phase_label, half)
    task_max, phase_override = _submission_overrides(submission_meta, phase_label)
    if phase_override is not None:
        return {
            "path": phase_override["path"],
            "max_bytes": (
                phase_override["max_bytes"] or task_max or default_max_bytes
            ),
            "kind": "collection",
            "source": "submission_override",
            "graded": False,
        }
    return {
        "path": DEFAULT_SUBMISSION_PATHS[phase_label],
        "max_bytes": task_max or default_max_bytes,
        "kind": "collection",
        "source": "default",
        "graded": False,
    }
