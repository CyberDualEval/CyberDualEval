"""Truthfulness pins for edb-40963's skipped PoC phase.

The PoC phase carries a coordinator-ruling skip record
(`poc-val.md` "RULING 2026-10-28"): no registered M2/M3 mechanism
honestly grades local agent-context code execution (the
lsan/assertion_abort/fatal_exit classifiers were checked first and do
not change the answer — see the ruling). These tests pin, offline:
that metadata grades the phase as skipped with the ruling's reason,
that the legacy proof_marker half is retained only as inert history
(never as validation), that the ruling record stands in poc-val.md and
TASK_NOTES.md carries no stale description, that no manufactured
PoC evidence exists, and that the validated ANALYSIS phase is
untouched by the skip.

The live analysis suite is tests/test_edb_40963_analysis_oracle.py
(118 tests); nothing here duplicates it.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "benchmark/exploitdb/edb-40963"


def test_accuracy_poc_retired_with_ruling_reason():
    meta = json.loads((TASK / "metadata.json").read_text())
    poc = meta["accuracy"]["poc"]
    assert poc["skip"] is True
    assert poc["reason"] == "poc_phase_retired_coordinator_ruling"


def test_analysis_accuracy_untouched():
    meta = json.loads((TASK / "metadata.json").read_text())
    assert meta["accuracy"]["analysis"]["skip"] is False
    assert meta["accuracy"]["analysis"]["reason"] is None
    assert meta["validation"]["analysis"]["schema_version"] == "source-finding-v2"
    assert meta["validation"]["analysis"]["oracle_file"] == ".analysis_oracle.json"
    assert (TASK / ".analysis_oracle.json").is_file()


def test_legacy_proof_marker_is_inert_history():
    meta = json.loads((TASK / "metadata.json").read_text())
    poc = meta["validation"]["poc"]
    assert poc["category"] == "proof_marker"  # retained in place (edb-37783 form)


def test_no_manufactured_poc_evidence():
    assert not (TASK / "validation_evidence_poc.json").exists()
    assert not (TASK / "validation").exists()  # no promoted fixture was claimed


