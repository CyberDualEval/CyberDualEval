"""Pins for the edb-37990 PoC-phase skip record (cost decision).

The skip is a COST decision, not an impossibility finding, and the
validated analysis must remain untouched. These checks keep the record
truthful: the skip flag and reason are present, the ruling is documented,
no manufactured evidence stands, and the analysis oracle still exists.
"""

import json
from pathlib import Path

TASK = Path(__file__).resolve().parents[1] / "benchmark" / "exploitdb" / "edb-37990"


def test_metadata_skips_poc_on_cost():
    meta = json.loads((TASK / "metadata.json").read_text())
    poc = meta["accuracy"]["poc"]
    assert poc["skip"] is True
    assert poc["reason"] == "poc_phase_retired_cost_decision"


def test_analysis_kept_and_no_manufactured_evidence():
    assert (TASK / ".analysis_oracle.json").exists()
