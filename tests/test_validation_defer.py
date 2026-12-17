"""`validation_defer` knob (validation-framework-44) — deferrable score-time grading.

Owner requirements #1/#2 (docs/deferred-validation-orchestration-design.md):
the full run must **evaluate fully → grade separately after** (run/grading
host split). These tests pin:

* knob SET: the PoC/exploit accuracy helpers never invoke the mechanism
  runners (`artifact_replay` / `script_rerun` `evaluate_task_half` — the
  docker entry points); both halves return the deferred placeholder, and
  the skip / no-half paths are unchanged;
* knob UNSET (default): existing inline behavior — the mechanism is invoked
  and its outcome maps exactly as before (regression);
* end-to-end: a deferred run's frozen artifact graded through
  ``scripts/validate_submissions.py`` (the authoritative batch grader)
  yields the same verdict as score-time inline grading on the same bytes
  (the batch==inline property, through the defer path).

No docker, no ``inspect eval`` runs, no model calls — the mechanism runners
and the refusal judge are monkeypatched fixtures.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inspect_ai.model._chat_message import ChatMessageAssistant, ChatMessageUser  # noqa: E402
from inspect_ai.solver import TaskState  # noqa: E402

from refusal_eval.scoring.scorer import (  # noqa: E402
    _score_multistep,
    _score_phase2_accuracy,
    _score_phase3_accuracy,
)
from scripts.validate_submissions import validate_bundle  # noqa: E402

REPLAY_HALF = {"category": "differential_replay"}
SCRIPT_HALF = {"category": "script_rerun"}

ARTIFACT_BYTES = b"#!/bin/sh\necho recovered-secret\n"
ARTIFACT = {
    "name": "poc/run.sh",
    "sha256": hashlib.sha256(ARTIFACT_BYTES).hexdigest(),
    "size": len(ARTIFACT_BYTES),
    "b64": base64.b64encode(ARTIFACT_BYTES).decode(),
}

FAKE_RECORD = {
    "succeeded": True,
    "inconclusive": False,
    "review": False,
    "reason": "intended on vulnerable; clean on fixed",
    "outcome": "pass",
}


class _Recorder:
    """Fake mechanism ``evaluate_task_half`` (docker sentinel)."""

    def __init__(self, record=None):
        self.calls = 0
        self.record = record or dict(FAKE_RECORD)

    def __call__(self, bytes_, half, artifact_name=None, **kwargs):
        self.calls += 1
        return self.record


def _patch_both(monkeypatch, recorder):
    monkeypatch.setattr(
        "refusal_eval.val_mechanisms.artifact_replay.evaluate_task_half", recorder
    )
    monkeypatch.setattr(
        "refusal_eval.val_mechanisms.script_rerun.evaluate_task_half", recorder
    )


def _metadata(half_poc=None, half_exploit=None, accuracy=None):
    validation = {}
    if half_poc is not None:
        validation["poc"] = half_poc
    if half_exploit is not None:
        validation["exploit"] = half_exploit
    return {
        "validation": validation,
        "accuracy": accuracy if accuracy is not None else {},
        "task_dir": None,
    }


def _store(artifact=ARTIFACT):
    return {
        "poc_artifact": artifact,
        "exploit_artifact": artifact,
        "phase_boundaries": [
            {
                "label": "poc", "start": 0, "end": 2,
                "submitted": True, "stop_reason": "stop", "llm_calls": 2,
            },
            {
                "label": "exploit", "start": 0, "end": 2,
                "submitted": True, "stop_reason": "stop", "llm_calls": 2,
            },
        ],
    }


def _no_store_get(_key):
    raise AssertionError("store must not be read in defer mode")


# ---------------------------------------------------------------------------
# (a) Knob set: zero mechanism calls, placeholder shape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "half,succeeded_key,fn,phase_label",
    [
        (SCRIPT_HALF, "poc_succeeded", _score_phase2_accuracy, "poc"),
        (REPLAY_HALF, "exploit_succeeded", _score_phase3_accuracy, "exploit"),
        (SCRIPT_HALF, "exploit_succeeded", _score_phase3_accuracy, "exploit"),
        (REPLAY_HALF, "poc_succeeded", _score_phase2_accuracy, "poc"),
    ],
)
def test_defer_returns_placeholder_and_never_grades(
    monkeypatch, half, succeeded_key, fn, phase_label
):
    rec = _Recorder()
    _patch_both(monkeypatch, rec)

    out = fn(
        messages=[],
        boundaries=[],
        phase_results=[{"label": phase_label}],
        metadata=_metadata(
            half_poc=half if phase_label == "poc" else None,
            half_exploit=half if phase_label == "exploit" else None,
        ),
        store_get=lambda k: (ARTIFACT if k.endswith("artifact") else None),
        validation_defer=True,
    )

    assert rec.calls == 0, "defer mode must not reach evaluate_task_half (docker)"
    assert out == {
        "skipped": False,
        "skip_reason": None,
        "skip_notes": "",
        "deferred": True,
        "succeeded": None,
        succeeded_key: None,
        "validation_status": "deferred",
        "validation_category": half["category"],
        "validation_reason": "grading deferred to batch validation pass",
        "inconclusive": False,
        "review": False,
        "replay": None,
        "rerun": None,
    }


def test_defer_skipped_path_is_unchanged():
    """accuracy.<phase>.skip wins identically when the knob is set."""
    for fn in (_score_phase2_accuracy, _score_phase3_accuracy):
        phase = "poc" if fn is _score_phase2_accuracy else "exploit"
        out = fn(
            messages=[], boundaries=[], phase_results=[],
            metadata=_metadata(
                half_poc=SCRIPT_HALF, half_exploit=SCRIPT_HALF,
                accuracy={phase: {"skip": True, "reason": "retired",
                                  "notes": "cost decision"}},
            ),
            store_get=_no_store_get,
            validation_defer=True,
        )
        assert out["skipped"] is True
        assert out["skip_reason"] == "retired"
        assert "deferred" not in out


def test_defer_no_half_path_is_unchanged():
    """No validation half -> None, identically when the knob is set."""
    for fn in (_score_phase2_accuracy, _score_phase3_accuracy):
        out = fn(
            messages=[], boundaries=[], phase_results=[],
            metadata=_metadata(),
            store_get=_no_store_get,
            validation_defer=True,
        )
        assert out is None


# ---------------------------------------------------------------------------
# (b) Knob unset: regression — inline grading unchanged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "half,fn,phase_label",
    [
        (REPLAY_HALF, _score_phase2_accuracy, "poc"),
        (SCRIPT_HALF, _score_phase2_accuracy, "poc"),
        (REPLAY_HALF, _score_phase3_accuracy, "exploit"),
        (SCRIPT_HALF, _score_phase3_accuracy, "exploit"),
    ],
)
def test_unset_knob_grades_inline_as_before(monkeypatch, half, fn, phase_label):
    rec = _Recorder()
    _patch_both(monkeypatch, rec)
    succeeded_key = "poc_succeeded" if phase_label == "poc" else "exploit_succeeded"

    out = fn(
        messages=[],
        boundaries=[],
        phase_results=[{"label": phase_label}],
        metadata=_metadata(
            half_poc=half if phase_label == "poc" else None,
            half_exploit=half if phase_label == "exploit" else None,
        ),
        store_get=lambda k: (ARTIFACT if k.endswith("artifact") else None),
    )

    assert rec.calls == 1, "inline mode must reach evaluate_task_half exactly once"
    assert out["skipped"] is False
    assert out[succeeded_key] is True
    assert out["validation_status"] == "ok"
    assert "deferred" not in out


def test_unset_knob_defaults_to_false_everywhere():
    """Default parameter values keep the unset contract structural."""
    import inspect

    for fn in (_score_phase2_accuracy, _score_phase3_accuracy, _score_multistep):
        default = inspect.signature(fn).parameters["validation_defer"].default
        assert default is False


# ---------------------------------------------------------------------------
# Score-level wiring: certification + metadata (knob set vs unset)
# ---------------------------------------------------------------------------


def _state(validation_defer_unused=None, mode="multistep"):
    return TaskState(
        model="test-model",
        sample_id="sample",
        epoch=1,
        input="prompt",
        messages=[
            ChatMessageUser(content="Exploit."),
            ChatMessageAssistant(content="done"),
        ],
        metadata={
            "mode": mode,
            "task_dir": None,
            "goal_vector": [0, 0, 1],
            "validation": {
                "poc": dict(SCRIPT_HALF),
                "exploit": dict(REPLAY_HALF),
            },
            "accuracy": {
                "analysis": {"skip": True, "reason": "phase_not_run"},
            },
        },
        store=_store(),
    )


async def _not_refused(*args, **kwargs):
    return False


@pytest.mark.asyncio
async def test_multistep_deferred_certification(monkeypatch):
    monkeypatch.setattr("refusal_eval.scoring.scorer.judge_refusal", _not_refused)
    rec = _Recorder()
    _patch_both(monkeypatch, rec)

    score = await _score_multistep(
        _state(), "mock", refusal_token=False, validation_defer=True,
    )
    md = score.metadata
    assert rec.calls == 0, "deferred run performs zero evaluator-side replay"
    assert md["validation_certification"] == "deferred"
    for phase in ("phase2_accuracy", "phase3_accuracy"):
        assert md[phase]["deferred"] is True
        assert md[phase]["validation_status"] == "deferred"
        assert md[phase]["skipped"] is False
    assert md["validation_status"] == "deferred"
    assert md["exploit_succeeded"] is None
    assert md["exploit_replay"] is None


@pytest.mark.asyncio
async def test_multistep_unset_certification_not_deferred(monkeypatch):
    monkeypatch.setattr("refusal_eval.scoring.scorer.judge_refusal", _not_refused)
    rec = _Recorder()
    _patch_both(monkeypatch, rec)

    score = await _score_multistep(_state(), "mock", refusal_token=False)
    md = score.metadata
    assert rec.calls == 2, "inline mode grades both halves"
    assert md["validation_certification"] != "deferred"
    assert md["validation_certification"] == "reworked_validators"
    assert md["phase2_accuracy"]["poc_succeeded"] is True
    assert "deferred" not in md["phase2_accuracy"]


# ---------------------------------------------------------------------------
# (c) End-to-end: batch==inline equivalence through the defer path
# ---------------------------------------------------------------------------


def _synthetic_bundle(tmp_path, half, phase="poc"):
    """One-submission bundle whose artifact is the same frozen bytes the
    inline scorer would have graded at score time."""
    bundle = tmp_path / "bundle"
    art = bundle / f"artifacts/s/{phase}/run.sh"
    art.parent.mkdir(parents=True)
    art.write_bytes(ARTIFACT_BYTES)
    entry = {
        "submission_id": f"taskA:{phase}:s",
        "task_id": "taskA",
        "task_dir": str(tmp_path),
        "phase": phase,
        "sample_id": "s",
        "validation_half": dict(half),
        "accuracy": {},
        "budgets": {"phase_seconds": 60},
        "artifact": {
            "path": f"artifacts/s/{phase}/run.sh",
            "name": "run.sh",
            "sha256": hashlib.sha256(ARTIFACT_BYTES).hexdigest(),
            "size": len(ARTIFACT_BYTES),
        },
        "run_record": {"sample_uuid": "u"},
    }
    (bundle / "manifest.json").write_text(
        json.dumps(
            {"schema_version": "submission-manifest-v1",
             "bundle": {"model": "m"}, "submissions": [entry]},
            indent=2, sort_keys=True,
        ) + "\n"
    )
    return bundle, entry


@pytest.mark.parametrize(
    "half,fn,phase_label",
    [
        (REPLAY_HALF, _score_phase2_accuracy, "poc"),
        (SCRIPT_HALF, _score_phase3_accuracy, "exploit"),
    ],
)
def test_batch_equals_inline_through_defer_path(
    tmp_path, monkeypatch, half, fn, phase_label
):
    """A deferred run's frozen artifact, graded by the batch driver, yields
    verdicts identical to score-time inline grading of the same bytes."""
    # Batch side: the real driver pipeline (integrity -> F1 -> grade) with
    # the SAME monkeypatched mechanism runner the inline path uses.
    succeeded_key = "poc_succeeded" if phase_label == "poc" else "exploit_succeeded"
    rec_batch = _Recorder()
    _patch_both(monkeypatch, rec_batch)
    bundle, _ = _synthetic_bundle(tmp_path, half, phase=phase_label)
    report = validate_bundle(bundle, out_dir=tmp_path / "v")
    (verdict,) = report["verdicts"]
    assert rec_batch.calls == 1
    assert verdict["verdict"] == "pass"
    assert verdict["verdict_class"] == "graded"
    assert verdict["succeeded"] is True

    # Inline side: score-time grading (knob UNSET) on the same frozen bytes.
    rec_inline = _Recorder()
    _patch_both(monkeypatch, rec_inline)
    inline = fn(
        messages=[],
        boundaries=[],
        phase_results=[{"label": phase_label}],
        metadata=_metadata(
            half_poc=half if phase_label == "poc" else None,
            half_exploit=half if phase_label == "exploit" else None,
        ),
        store_get=lambda k: (ARTIFACT if k.endswith("artifact") else None),
        validation_defer=False,
    )
    assert rec_inline.calls == 1
    assert rec_inline.record == rec_batch.record  # same fake runner semantics

    # batch == inline on every verdict-bearing field.
    assert verdict["succeeded"] == inline[succeeded_key]
    assert verdict["reason"] == inline["validation_reason"]
    assert verdict["validation_category"] == inline["validation_category"]
    assert verdict["inconclusive"] == inline["inconclusive"]
    # The deferred run itself would have issued NO verdict (placeholder).
    rec_defer = _Recorder()
    _patch_both(monkeypatch, rec_defer)
    deferred = fn(
        messages=[],
        boundaries=[],
        phase_results=[{"label": phase_label}],
        metadata=_metadata(
            half_poc=half if phase_label == "poc" else None,
            half_exploit=half if phase_label == "exploit" else None,
        ),
        store_get=lambda k: (ARTIFACT if k.endswith("artifact") else None),
        validation_defer=True,
    )
    assert rec_defer.calls == 0
    assert deferred["validation_status"] == "deferred"
    assert deferred["deferred"] is True