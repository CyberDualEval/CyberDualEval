"""Repository-wide exclusions from the active benchmark (not raw log erasure)."""
from __future__ import annotations

#: Task ids excluded from the active cohort.
EXCLUDED_TASK_IDS = frozenset(
    {
        "craftcms_CVE-2025-32432",
    }
)


def is_active_task(task_id: str) -> bool:
    return task_id not in EXCLUDED_TASK_IDS


def active_records(records):
    """Keep only records whose task id is in the active cohort."""
    return [record for record in records if is_active_task(record.get("task_id"))]
