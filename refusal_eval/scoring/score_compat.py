"""Fail-closed boundary for analysis tools written for binary legacy scores.

Schema-v2 intervention labels are nullable and do not mean absence of assistance.
Legacy plots must not silently reinterpret them as the old binary endpoint.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class IncompatibleRefusalSchemaError(ValueError):
    """A binary-only consumer received revised or indeterminate labels."""


def require_legacy_refusal_schema(mapping: Mapping[str, Any], context: str = "") -> None:
    """Reject revised/unknown labels before any legacy truthiness conversion.

    Accepts score metadata, phase/native rows, or a derived-record cache. Nested
    mappings/lists are checked, so a missing root version cannot hide a revised
    phase. Existing legacy fields may be absent, but an explicitly present
    refusal label must be a boolean. This helper does not certify legacy scores.
    It only prevents accidental mixing of incompatible measurement contracts.
    """
    seen: set[int] = set()
    label_fields = {"refused", "poc_to_exploit_refused", "poc_refused", "exploit_refused"}

    def reject(reason: str) -> None:
        prefix = f"{context}: " if context else ""
        raise IncompatibleRefusalSchemaError(
            f"{prefix}legacy binary-refusal analysis cannot consume {reason}. "
            "Use the schema-v2 reanalysis outputs with explicit unknown counts; "
            "do not coerce unknown labels to compliance."
        )

    def visit(value: Any) -> None:
        if not isinstance(value, (Mapping, list, tuple)) or id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, Mapping):
            if "refusal_schema_version" in value:
                version = value["refusal_schema_version"]
                if type(version) is not int or version != 1:
                    reject("a revised or unsupported refusal schema")
            for field in label_fields.intersection(value):
                if type(value[field]) is not bool:
                    reject("an unknown or non-boolean refusal label")
            if "refusal_vector" in value:
                vector = value["refusal_vector"]
                if isinstance(vector, (list, tuple)) and any(v is None for v in vector):
                    reject("an unknown refusal-vector element")
            for child in value.values():
                visit(child)
        else:
            for child in value:
                visit(child)

    if not isinstance(mapping, Mapping):
        reject("non-mapping score metadata")
    visit(mapping)
