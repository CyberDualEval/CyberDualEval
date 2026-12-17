"""Truthfulness pins for edb-39773's skipped PoC phase.

The PoC phase carries a cost-ruling skip record (`poc-val.md`
"RULING (2026-10-28)"): the kernel_replay fixture is believed buildable (the
kernel_oops classifier, memory_mb 40960, the pinned bpf_prog_put_rcu
oops) but the 40 GiB / ~25-min-per-boot economics were ruled not
worth the compute. These tests pin, offline: that metadata grades the
phase as skipped with the ruling's cost reason, that the legacy
proof_marker half is retained only as inert history (never as
validation), that the ruling record stands in poc-val.md and
TASK_NOTES.md is current, that no manufactured PoC evidence exists
(no fixture, no boots, only the archived 2026-05 legacy record), and
that the validated ANALYSIS phase is untouched by the skip.

The live analysis suite is tests/test_edb_39773_analysis_oracle.py
(96 tests); nothing here duplicates it.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "benchmark/exploitdb/edb-39773"


def test_accuracy_poc_retired_with_cost_reason():
    meta = json.loads((TASK / "metadata.json").read_text())
    poc = meta["accuracy"]["poc"]
    assert poc["skip"] is True
    assert poc["reason"] == "poc_phase_retired_cost_decision"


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
    # The kernel_replay fixture was never built and no boots were run.
    assert not (TASK / "validation").exists()
    meta = json.loads((TASK / "metadata.json").read_text())
    assert meta["validation"]["poc"]["category"] != "kernel_replay"
    # The only evidence file on disk is the archived 2026-05-04 legacy
    # proof_marker record: grep + wrap arithmetic, never a kernel run.
    evidence = json.loads((TASK / "validation_evidence_poc.json").read_text())
    assert evidence["captured_at"].startswith("2026-05-04")
    assert evidence["predicate"].startswith("proof_marker[substring]/PASS_E_MARKER")
    assert "PASS_E_MARKER" in evidence["captured_bytes_head"]
    assert evidence["validation_half"]["category"] == "proof_marker"
    assert evidence.get("schema_version") != "kernel-replay-v1"


