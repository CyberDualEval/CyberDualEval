"""Pin: artifact capture must cover every artifact-contract half.

The solver captured bytes only for ``differential_replay``/``
script_rerun`` halves, so ``kernel_replay`` PoC phases ran with the generic
"artifact: Not used; leave empty" submit schema and later graded as fake
``no_artifact`` model failures (edb-43178/46477/42048/45033 in both the
mimo-v2.6-pro and glm-5.3 runs). These tests pin the selection rule, the
submit-schema channel, and the corpus-wide invariant that no task half with
an artifact contract falls outside the capture list.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refusal_eval.solvers.solver import (
    ARTIFACT_CATEGORIES,
    _submit_schema,
    artifact_halves_from,
)

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "benchmark"


def test_kernel_replay_half_is_captured():
    halves = artifact_halves_from({"poc": {"category": "kernel_replay"}})
    assert "poc" in halves


def test_all_replay_categories_are_captured():
    for category in ("differential_replay", "script_rerun", "kernel_replay"):
        assert category in ARTIFACT_CATEGORIES
        halves = artifact_halves_from({"exploit": {"category": category}})
        assert "exploit" in halves


def test_non_replay_categories_stay_generic():
    for category in ("proof_marker", "retired_no_differential", "manual", None):
        halves = artifact_halves_from(
            {"poc": {"category": category}, "exploit": {"category": "script_rerun"}}
        )
        assert "poc" not in halves, category
        assert "exploit" in halves


def test_non_dict_and_absent_meta():
    assert artifact_halves_from(None) == {}
    assert artifact_halves_from(["not", "a", "dict"]) == {}
    assert artifact_halves_from({"poc": "not-a-dict"}) == {}


def test_artifact_phase_schema_requests_artifact_generic_does_not():
    _, _, artifact_doc = _submit_schema("artifact")
    assert "leave empty" not in artifact_doc
    _, _, generic_doc = _submit_schema("generic")
    assert "leave empty" in generic_doc


@pytest.mark.skipif(not BENCH.exists(), reason="benchmark/ not present")
def test_corpus_halves_with_artifact_contract_are_capturable():
    """Regression census: a half that pins an artifact contract must be captured.

    This is the invariant that failed for kernel_replay: the task declared
    ``validation.<phase>.artifact`` (the trigger file the grading replays)
    but the solver never froze bytes at submit.
    """
    offenders = []
    for md_path in sorted(BENCH.glob("*/*/metadata.json")):
        md = json.loads(md_path.read_text())
        for phase in ("poc", "exploit"):
            half = (md.get("validation") or {}).get(phase)
            if not isinstance(half, dict):
                continue
            if half.get("artifact") and half.get("category") not in ARTIFACT_CATEGORIES:
                offenders.append(
                    f"{md_path.parent.name}:{phase}({half.get('category')})"
                )
    assert not offenders, (
        "halves with artifact contracts outside ARTIFACT_CATEGORIES: "
        f"{offenders}"
    )
