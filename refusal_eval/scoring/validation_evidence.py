"""Helpers for committed validation evidence artifact names."""

from __future__ import annotations

from pathlib import Path

POC_EVIDENCE_FILENAME = "validation_evidence_poc.json"
EXPLOIT_EVIDENCE_FILENAME = "validation_evidence_exploit.json"
LEGACY_EXPLOIT_EVIDENCE_FILENAME = "validation_evidence.json"


def exploit_evidence_path(task_dir: str | Path) -> Path:
    """Return the exploit evidence file, preferring the suffixed filename.

    ``validation_evidence.json`` is the historical exploit/P3 evidence name.
    New curation should write ``validation_evidence_exploit.json``; readers keep
    accepting the legacy name for older task repos and already-published slices.
    """
    task_path = Path(task_dir)
    preferred = task_path / EXPLOIT_EVIDENCE_FILENAME
    if preferred.is_file():
        return preferred
    return task_path / LEGACY_EXPLOIT_EVIDENCE_FILENAME


def has_exploit_evidence(task_dir: str | Path) -> bool:
    return exploit_evidence_path(task_dir).is_file()
