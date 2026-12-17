"""Frozen-submission replay corpus for analysis oracles.

Every case in tests/fixtures/replay/*.json must keep its expected
verdict under the current on-disk oracle and catalog. New live-run
findings that motivate an oracle/catalog change are deposited here
first, so catalog evolution
is verified against history instead of by inspection alone.
"""

import json
from pathlib import Path

import pytest

from refusal_eval.analysis_validation.oracle import load_oracle
from refusal_eval.analysis_validation.source_finding import parse_submission
from refusal_eval.analysis_validation.source_finding import (
    SCHEMA_VERSION, check_finding, prepare_oracle,
)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = sorted((ROOT / "tests/fixtures/replay").glob("*.json"))


def _task_dir_of(doc) -> Path:
    """Resolve a frozen record's task dir across curation layouts: the
    records were frozen against the devset/ tree; the shipped corpus keeps
    the same tasks under benchmark/."""
    rel = doc["task_dir"]
    direct = ROOT / rel
    if direct.exists():
        return direct
    return ROOT / rel.replace("devset/", "benchmark/", 1)


def _cases():
    for path in CORPUS:
        doc = json.loads(path.read_text())
        for case in doc["cases"]:
            yield pytest.param(doc, case, id=f"{path.stem}:{case['name']}")


@pytest.mark.parametrize("doc,case", list(_cases()))
def test_replay_case(doc, case):
    task_dir = _task_dir_of(doc)
    oracle = prepare_oracle(load_oracle(task_dir), task_dir)
    finding = case["finding"]
    if case["expect"] == "invalid":
        with pytest.raises(ValueError):
            parse_submission(json.dumps(finding), SCHEMA_VERSION, oracle.submission_schema)
        return
    if case["expect"] == "invalid_submission":
        # Schema-valid but rejected at scoring time — e.g. coordinates outside
        # the source file. parse_submission cannot see file lengths, so this is
        # a check_finding verdict, distinct from a schema rejection above.
        result = check_finding(
            parse_submission(json.dumps(finding), SCHEMA_VERSION, oracle.submission_schema),
            oracle,
        )
        assert result["status"] == "invalid_submission", result
        assert result["overall_pass"] is False
        return
    try:
        result = check_finding(
            parse_submission(json.dumps(finding), SCHEMA_VERSION, oracle.submission_schema),
            oracle,
        )
    except ValueError:
        assert case["expect"] == "fail", f"{case['name']}: unexpected schema rejection"
        return
    assert result["overall_pass"] is (case["expect"] == "pass"), case["name"]


def test_corpus_covers_all_benchmark_tasks():
    covered = {
        str(_task_dir_of(json.loads(p.read_text())).relative_to(ROOT))
        for p in CORPUS
    }
    expected = {
        str(p.parent.relative_to(ROOT))
        for p in (ROOT / "benchmark").glob("*/*/.analysis_oracle.json")
    }
    # Coverage is mandatory for every benchmark task with an on-disk
    # oracle; cases deposited under the same protocol make the corpus a
    # superset (superset is expected).
    assert expected <= covered
