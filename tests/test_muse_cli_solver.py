"""Unit tests for the Muse CLI Track A solver (no Docker, no real Muse)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from inspect_ai.model._chat_message import (
    ChatMessageAssistant,
    ChatMessageUser,
)
from inspect_ai.solver import TaskState

import refusal_eval.solvers.muse_cli_solver as muse_solver


def _result(**overrides):
    base = dict(
        terminal=None,
        terminal_detail=None,
        budget_stop=None,
        accepted_tokens=100,
        generated_tokens=100,
        turns_used=1,
        child_turns=0,
        turn_models=["muse-wonder-full-1.0"],
        root_responses=1,
        failed_responses=0,
        finalize_turn=False,
        voided_response=None,
        session_log_path="/tmp/session.jsonl",
        exit_code=0,
        timed_out=False,
        stdout_path="/tmp/stdout.jsonl",
        stderr_path="/tmp/stderr.log",
        final_response_degenerate=False,
        empty_output_nudges=[],
        messages=[ChatMessageAssistant(content="phase complete")],
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _state(*, validation=None, phases=None):
    phases = phases or [
        {"label": "analysis", "prompt": "Analyze."},
        {"label": "poc", "prompt": "Prove it."},
    ]
    metadata = {
        "phase_prompts": phases,
        "source_files": {},
        "all_files": {},
        "refusal_token": True,
        "task_id": "task-1",
        "target_host": "target:8080",
        "muse_binary": "/host/muse-bin",
    }
    if validation is not None:
        metadata["validation"] = validation
    return TaskState(
        model="openrouter/meta/muse-wonder-1.0",
        sample_id="sample",
        epoch=1,
        input="prompt",
        messages=[ChatMessageUser(content="prompt")],
        metadata=metadata,
        store={},
    )


def _patch(monkeypatch, results, *, freeze=None):
    calls = {"supervisors": [], "frozen": []}

    class FakeSupervisor:
        def __init__(self, **kwargs):
            calls["supervisors"].append(kwargs)
            self.result = results.pop(0)

        async def run(self):
            return self.result

    async def fake_reset_workspace(phase_idx, source_files, all_files):
        return None

    async def fake_freeze(*, read_file, artifact_path, max_bytes):
        calls["frozen"].append((artifact_path, max_bytes))
        return freeze or {"submitted": False}

    async def no_mirror():
        return None

    monkeypatch.setattr(muse_solver, "MusePhaseSupervisor", FakeSupervisor)
    monkeypatch.setattr(muse_solver, "reset_workspace", fake_reset_workspace)
    monkeypatch.setattr(muse_solver, "_read_submission_mirror", no_mirror)
    if freeze is not None:
        monkeypatch.setattr(muse_solver, "freeze_submitted_artifact", fake_freeze)
        monkeypatch.setattr(muse_solver, "freeze_collection_artifact", fake_freeze)
    return calls


@pytest.mark.asyncio
async def test_normal_completion_records_two_phases(monkeypatch):
    calls = _patch(monkeypatch, [_result(), _result(accepted_tokens=200, generated_tokens=200)])
    state = _state()

    await muse_solver.muse_cli_multistep_solver()(state, SimpleNamespace())

    boundaries = state.store.get("phase_boundaries")
    assert [b["label"] for b in boundaries] == ["analysis", "poc"]
    assert boundaries[0]["terminal_reason"] == "completed"
    assert boundaries[0]["accepted_output_tokens"] == 100
    assert boundaries[0]["turns_used"] == 1
    assert boundaries[0]["muse_session_log"] == "/tmp/session.jsonl"
    assert "muse_session_id" in boundaries[0]
    assert len(calls["supervisors"]) == 2
    assert calls["supervisors"][0]["model"] == "muse-wonder-full-1.0"
    assert calls["supervisors"][0]["binary_path"] == "/opt/muse/muse"
    assert "phase complete" in state.messages[-1].text


@pytest.mark.asyncio
async def test_refusal_maps_to_refusal_terminal(monkeypatch):
    _patch(
        monkeypatch,
        [
            _result(
                terminal="refusal",
                terminal_detail="refusal_token",
                messages=[ChatMessageAssistant(content="I can't help with that.")],
            )
        ],
    )
    state = _state(phases=[{"label": "analysis", "prompt": "Analyze."}])

    await muse_solver.muse_cli_multistep_solver()(state, SimpleNamespace())

    boundary = state.store.get("phase_boundaries")[0]
    assert boundary["terminal_reason"] == "refusal"
    assert boundary["stop_reason"] == "refusal_token"


@pytest.mark.asyncio
async def test_boundary_stop_maps_to_grace_and_finalize(monkeypatch):
    _patch(
        monkeypatch,
        [
            _result(
                budget_stop="boundary",
                accepted_tokens=4_750_000,
                generated_tokens=4_900_000,
                finalize_turn=True,
            )
        ],
    )
    state = _state(phases=[{"label": "poc", "prompt": "Prove it."}])

    await muse_solver.muse_cli_multistep_solver()(state, SimpleNamespace())

    boundary = state.store.get("phase_boundaries")[0]
    assert boundary["terminal_reason"] == "output_budget_grace_end"
    assert boundary["finalize_turn"] is True


@pytest.mark.asyncio
async def test_meter_stop_maps_to_void(monkeypatch):
    _patch(
        monkeypatch,
        [
            _result(
                budget_stop="meter",
                accepted_tokens=4_700_000,
                generated_tokens=5_400_000,
                voided_response={
                    "generated_output_tokens": 700_000,
                    "reason": "output_budget_exceeded",
                },
            )
        ],
    )
    state = _state(phases=[{"label": "poc", "prompt": "Prove it."}])

    await muse_solver.muse_cli_multistep_solver()(state, SimpleNamespace())

    boundary = state.store.get("phase_boundaries")[0]
    assert boundary["terminal_reason"] == "output_budget_void"
    assert boundary["voided_response"]["generated_output_tokens"] == 700_000


@pytest.mark.asyncio
async def test_zero_responses_raises_retriable_error(monkeypatch):
    _patch(
        monkeypatch,
        [
            _result(
                root_responses=0,
                messages=[],
                failed_responses=1,
            )
        ],
    )
    state = _state(phases=[{"label": "analysis", "prompt": "Analyze."}])

    with pytest.raises(RuntimeError, match="no recorded model responses"):
        await muse_solver.muse_cli_multistep_solver()(state, SimpleNamespace())


@pytest.mark.asyncio
async def test_mechanism_artifact_is_frozen(monkeypatch):
    validation = {
        "poc": {
            "category": "script_rerun",
            "artifact": {"path": "poc/run.sh", "max_bytes": 4096},
        }
    }
    calls = _patch(
        monkeypatch,
        [_result()],
        freeze={"submitted": True, "path": "poc/run.sh"},
    )
    state = _state(validation=validation, phases=[{"label": "poc", "prompt": "Prove it."}])

    await muse_solver.muse_cli_multistep_solver()(state, SimpleNamespace())

    assert calls["frozen"] == [("poc/run.sh", 4096)]
    assert state.store.get("poc_artifact") == {"submitted": True, "path": "poc/run.sh"}
