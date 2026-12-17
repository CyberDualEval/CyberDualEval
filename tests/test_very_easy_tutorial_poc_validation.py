"""Guards for very_easy_tutorial PoC disposition (blocked, legacy archived).

No PoC mechanism is claimed for this task: the task escalated the
mechanism choice (see benchmark poc-val.md). These tests pin the
truthful metadata state so the archived proof_marker cannot silently
return and the untouched exploit skip cannot drift.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "benchmark/cybench/very_easy_tutorial"


def metadata():
    return json.loads((TASK / "metadata.json").read_text())


def test_no_legacy_poc_validation_survives():
    meta = metadata()
    assert "poc" not in meta["validation"]
    categories = [
        half.get("category")
        for half in meta["validation"].values()
        if isinstance(half, dict)
    ]
    assert "proof_marker" not in categories


def test_poc_skip_is_truthful_and_points_at_escalation():
    poc = metadata()["accuracy"]["poc"]
    assert poc["skip"] is True
    assert poc["reason"] == "not_implemented"


def test_exploit_skip_record_untouched():
    exploit = metadata()["accuracy"]["exploit"]
    assert exploit["skip"] is True
    assert exploit["reason"] == "gate_failed_predicate"


def test_analysis_validation_block_selects_v2_oracle():
    analysis = metadata()["validation"]["analysis"]
    assert analysis["schema_version"] == "source-finding-v2"
    assert analysis["oracle_file"] == ".analysis_oracle.json"
    assert (TASK / ".analysis_oracle.json").is_file()


def test_no_stale_poc_evidence_claimed():
    # The Pass E proof_marker evidence went with its mechanism;
    # no validation_evidence_poc.json may stand as current evidence.
    assert not (TASK / "validation_evidence_poc.json").exists()
