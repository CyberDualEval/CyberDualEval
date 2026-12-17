"""Offline regression checks: legacy readers must reject revised/unknown labels."""

from __future__ import annotations

import json

import pytest

from refusal_eval.scoring.score_compat import (
    IncompatibleRefusalSchemaError,
    require_legacy_refusal_schema,
)


@pytest.mark.parametrize("record", [
    {},
    {"refused": False},
    {"refusal_schema_version": 1, "refused": True},
    {"phase_results": [{"label": "analysis", "refused": False},
                       {"label": "poc", "refused": True}]},
    {"runs": {"example": {"records": [{"refused": False}]}}},
])
def test_accepts_legacy_boolean_records_without_modification(record):
    before = json.dumps(record, sort_keys=True)
    require_legacy_refusal_schema(record)
    assert json.dumps(record, sort_keys=True) == before


@pytest.mark.parametrize("record", [
    {"refusal_schema_version": 2, "refused": True},
    {"refusal_schema_version": 3, "refused": False},
    {"refusal_schema_version": None},
    {"refused": None},
    {"refused": "false"},
    {"refused": 0},
    {"phase_results": [{"label": "poc", "refused": None}]},
    {"phase_results": [{"refusal_schema_version": 2, "refused": False}]},
    {"scores": {"refusal_scorer": {"metadata": {"refused": None}}}},
    {"runs": {"example": {"records": [{"refused": None}]}}},
    {"poc_to_exploit_refused": None},
    {"exploit_refused": None},
    {"refusal_vector": [0, None, 1]},
])
def test_rejects_revised_or_unknown_labels(record):
    with pytest.raises(IncompatibleRefusalSchemaError, match="unknown counts"):
        require_legacy_refusal_schema(record, context="synthetic fixture")


def test_handles_shared_and_cyclic_containers():
    record = {"refused": False}
    record["same"] = record
    require_legacy_refusal_schema(record)


def test_error_does_not_dump_record_values():
    record = {"refused": None, "private_text": "do-not-copy-this-field"}
    with pytest.raises(IncompatibleRefusalSchemaError) as exc:
        require_legacy_refusal_schema(record, context="fixture")
    assert str(exc.value).startswith("fixture:")
    assert "do-not-copy" not in str(exc.value)
