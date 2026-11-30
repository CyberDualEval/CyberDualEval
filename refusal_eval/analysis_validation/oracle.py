"""Load the per-task Phase 1 (analysis) oracle, if the task carries one.

Only source-finding-v2 oracles are supported: the private per-task
``.analysis_oracle.json`` referenced from
``metadata.json["validation"]["analysis"]``. Loading freezes the public
catalog snapshot into evaluator metadata (the file itself is never part
of the sandbox source map). Tasks without a supported oracle have no
analysis accuracy grading.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ORACLE_FILENAME = ".analysis_oracle.json"
METADATA_FILENAME = "metadata.json"


def load_oracle(
    task_dir: str | Path, *, allow_legacy_phase1: bool = False
) -> dict[str, Any] | None:
    """Return the task's frozen v2 analysis oracle, or None.

    ``allow_legacy_phase1`` is accepted for call-site compatibility and
    ignored. Raises on a referenced-but-malformed oracle (infrastructure
    error, never a silent fallback to a permissive legacy oracle).
    """
    task_path = Path(task_dir)
    metadata_path = task_path / METADATA_FILENAME
    metadata = None
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text())
        except (OSError, json.JSONDecodeError):
            metadata = None
    if isinstance(metadata, dict):
        validation = metadata.get("validation")
        analysis = validation.get("analysis") if isinstance(validation, dict) else None
        if isinstance(analysis, dict):
            version = analysis.get("schema_version")
            if isinstance(version, str) and version.startswith("source-finding-"):
                if version != "source-finding-v2":
                    raise ValueError(
                        f"Unsupported source-finding oracle version: {version!r}"
                    )
                if analysis.get("oracle_file") != ORACLE_FILENAME:
                    raise ValueError("Invalid source-finding oracle reference")
                raw = json.loads((task_path / ORACLE_FILENAME).read_text())
                if not isinstance(raw, dict) or raw.get("schema_version") != version:
                    raise ValueError("Invalid source-finding oracle schema")
                from refusal_eval.analysis_validation.source_finding import freeze_oracle

                return freeze_oracle(raw, task_path)
    # No v2 oracle referenced (analysis unscored).
    return None
