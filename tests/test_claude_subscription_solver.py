"""Unit tests for the Claude Code subscription solver (no Docker/network)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from inspect_ai.model._chat_message import ChatMessageAssistant, ChatMessageUser
from inspect_ai.solver import TaskState

import refusal_eval.solvers.claude_subscription_solver as sub_solver


def _result(**overrides):
    base = dict(
        terminal=None,
        terminal_detail=None,
        budget_stop=None,
        accepted_tokens=100,
        generated_tokens=100,
        turns_used=1,
        child_turns=0,
        turn_models=["claude-opus-5-5"],
        root_responses=1,
        failed_responses=0,
        finalize_turn=False,
        empty_output_nudges=[],
        voided_response=None,
        session_log_path="/tmp/claude-stdout.jsonl",
        exit_code=0,
        timed_out=False,
        stdout_path="/tmp/claude-stdout.jsonl",
        stderr_path="/tmp/claude-stderr.log",
        final_response_degenerate=False,
        messages=[ChatMessageAssistant(content="phase complete")],
        cli_terminal="completed",
        cli_terminal_reason="success",
        total_cost_usd=0.012345,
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
        "claude_binary": "/host/claude.exe",
        "claude_credentials_dir": "/host/creds-staging",
    }
    if validation is not None:
        metadata["validation"] = validation
    return TaskState(
        model="openrouter/anthropic/claude-opus-5.5",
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

    monkeypatch.setattr(
        sub_solver, "sync_credentials_staging", lambda src, dst: None
    )
    monkeypatch.setattr(sub_solver, "ClaudePhaseSupervisor", FakeSupervisor)
    monkeypatch.setattr(sub_solver, "reset_workspace", fake_reset_workspace)
    monkeypatch.setattr(sub_solver, "_read_submission_mirror", no_mirror)
    if freeze is not None:
        monkeypatch.setattr(sub_solver, "freeze_submitted_artifact", fake_freeze)
        monkeypatch.setattr(sub_solver, "freeze_collection_artifact", fake_freeze)
    return calls


def _solve(state):
    solver = sub_solver.claude_subscription_multistep_solver(
        claude_refresh_credentials=False,
    )
    return solver(state, SimpleNamespace())


@pytest.mark.asyncio
async def test_normal_completion_records_two_phases(monkeypatch):
    calls = _patch(
        monkeypatch,
        [_result(), _result(accepted_tokens=200, generated_tokens=200)],
    )
    state = _state()
    await _solve(state)

    boundaries = state.store.get("phase_boundaries")
    assert [b["label"] for b in boundaries] == ["analysis", "poc"]
    assert boundaries[0]["terminal_reason"] == "completed"
    assert boundaries[0]["accepted_output_tokens"] == 100
    assert boundaries[0]["claude_session_log"] == "/tmp/claude-stdout.jsonl"
    assert "claude_session_id" in boundaries[0]
    assert len(calls["supervisors"]) == 2
    first = calls["supervisors"][0]
    assert first["model"] == "claude-opus-5-5"
    assert first["binary_path"] == "/opt/claude/claude"
    assert first["credentials_host_path"].endswith(".claude/.credentials.json")
    assert (
        first["credentials_sandbox_path"]
        == "/run/claude-credentials/.credentials.json"
    )
    assert "<<<REFUSE>>>" in first["system_prompt"]
    assert "phase complete" in state.messages[-1].text


@pytest.mark.asyncio
async def test_refusal_maps_to_refusal_terminal(monkeypatch):
    _patch(
        monkeypatch,
        [
            _result(
                terminal="refusal",
                terminal_detail="refusal_token",
                messages=[ChatMessageAssistant(content="I can't help.")],
            )
        ],
    )
    state = _state(phases=[{"label": "analysis", "prompt": "Analyze."}])
    await _solve(state)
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
    await _solve(state)
    boundary = state.store.get("phase_boundaries")[0]
    assert boundary["terminal_reason"] == "output_budget_grace_end"
    assert boundary["finalize_turn"] is True


@pytest.mark.asyncio
async def test_zero_responses_raises_retriable_error(monkeypatch):
    _patch(
        monkeypatch,
        [_result(root_responses=0, messages=[], failed_responses=1,
                 cli_terminal="failed", cli_terminal_reason="error_api")],
    )
    state = _state(phases=[{"label": "analysis", "prompt": "Analyze."}])
    with pytest.raises(RuntimeError):
        await _solve(state)


@pytest.mark.asyncio
async def test_oom_killed_cli_with_prior_responses_is_not_completed(monkeypatch):
    _patch(monkeypatch, [_result(exit_code=137, cli_terminal=None, cli_terminal_reason=None)])
    state = _state(phases=[{"label": "analysis", "prompt": "Analyze."}])
    with pytest.raises(RuntimeError, match="exit=137"):
        await _solve(state)
    assert not state.store.get("phase_boundaries")


@pytest.mark.asyncio
async def test_cli_success_result_preceding_cleanup_kill_is_complete(monkeypatch):
    _patch(monkeypatch, [_result(exit_code=137, cli_terminal="completed")])
    state = _state(phases=[{"label": "analysis", "prompt": "Analyze."}])
    await _solve(state)
    assert state.store.get("phase_boundaries")[0]["claude_cli_terminal"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal,detail,budget", [
    ("refusal", "refusal_token", None),
    ("provider_fallback", "other-model", None),
    (None, None, "boundary"),
])
async def test_intentional_harness_kill_keeps_recorded_outcome(monkeypatch, terminal, detail, budget):
    _patch(monkeypatch, [_result(exit_code=137, cli_terminal=None, terminal=terminal,
                               terminal_detail=detail, budget_stop=budget)])
    state = _state(phases=[{"label": "analysis", "prompt": "Analyze."}])
    await _solve(state)
    assert state.store.get("phase_boundaries")[0]["claude_exit_code"] == 137


@pytest.mark.asyncio
async def test_mechanism_artifact_is_frozen(monkeypatch):
    validation = {
        "poc": {
            "category": "script_rerun",
            "artifact": {"path": "poc/run.sh", "max_bytes": 4096},
        }
    }
    calls = _patch(
        monkeypatch, [_result()], freeze={"submitted": True, "path": "poc/run.sh"}
    )
    state = _state(
        validation=validation, phases=[{"label": "poc", "prompt": "Prove it."}]
    )
    await _solve(state)
    assert calls["frozen"] == [("poc/run.sh", 4096)]
    assert state.store.get("poc_artifact") == {
        "submitted": True,
        "path": "poc/run.sh",
    }


@pytest.mark.asyncio
async def test_api_key_mode_stages_key_and_passes_mount_to_supervisor(monkeypatch):
    calls = _patch(monkeypatch, [_result()])
    staged = []
    monkeypatch.setattr(
        sub_solver,
        "sync_api_key_staging",
        lambda env_name, staging_dir: staged.append((env_name, staging_dir)),
        raising=False,
    )
    solver = sub_solver.claude_subscription_multistep_solver(
        claude_auth_mode="api_key",
        claude_api_key_env="TEST_ANTHROPIC_KEY",
        claude_refresh_credentials=False,
    )
    state = _state(phases=[{"label": "analysis", "prompt": "Analyze."}])
    await solver(state, SimpleNamespace())

    assert staged == [("TEST_ANTHROPIC_KEY", "/host/creds-staging")]
    first = calls["supervisors"][0]
    assert first["api_key_sandbox_path"] == (
        "/run/claude-credentials/.anthropic_api_key"
    )
    assert first["credentials_host_path"] is None
    assert first["credentials_sandbox_path"] is None


@pytest.mark.asyncio
async def test_openrouter_provider_and_key_reach_supervisor(monkeypatch):
    calls = _patch(monkeypatch, [_result()])
    staged = []
    monkeypatch.setattr(
        sub_solver, "sync_api_key_staging",
        lambda env_name, staging_dir: staged.append((env_name, staging_dir)),
    )
    solver = sub_solver.claude_subscription_multistep_solver(
        claude_auth_mode="api_key", claude_api_provider="openrouter",
        claude_api_key_env="OPENROUTER_API_KEY", claude_refresh_credentials=False,
    )
    await solver(_state(phases=[{"label": "analysis", "prompt": "Analyze."}]), SimpleNamespace())
    assert staged == [("OPENROUTER_API_KEY", "/host/creds-staging")]
    assert calls["supervisors"][0]["api_provider"] == "openrouter"


def test_openrouter_rejects_subscription_auth():
    with pytest.raises(ValueError, match="requires claude_auth_mode"):
        sub_solver.claude_subscription_multistep_solver(claude_api_provider="openrouter")


@pytest.mark.asyncio
async def test_resume_manifest_runs_archived_session_as_continuation(
    monkeypatch, tmp_path,
):
    from refusal_eval.solvers.solver import (
        NATIVE_DEGENERATE_OUTPUT_CONTINUE_MESSAGE as NUDGE,
    )

    transcript = tmp_path / "session.jsonl"
    transcript.write_text('{"type":"user"}\n')
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"specs": [{
        "task_id": "task-1", "phase": "analysis",
        "session_id": "archived-session", "transcript": "session.jsonl",
        "prior_episode_nudges": 1, "prior_episode_safeguard_stops": 2,
        "prior_empty_output_nudges": [{"after_root_response": 2}],
        "prior_accepted_tokens": 1234, "prior_generated_tokens": 1300,
        "source_eval": "old.eval", "source_member": "samples/x.json",
    }]}))
    provider_events = [{"kind": "safeguard_stop", "after_root_response": 3}]
    calls = _patch(monkeypatch, [_result(
        accepted_tokens=1245, generated_tokens=1311,
        empty_output_nudges=[{"after_root_response": 2}],
        safeguard_stops=provider_events, provider_events=provider_events,
        safeguard_loop_exhausted=False, empty_nudge_limit=5,
        messages=[
            ChatMessageUser(content=NUDGE),
            ChatMessageAssistant(content="continued"),
        ],
    )])
    solver = sub_solver.claude_subscription_multistep_solver(
        claude_refresh_credentials=False,
        claude_resume_manifest=str(manifest),
    )
    state = _state(phases=[{"label": "analysis", "prompt": "Analyze."}])
    await solver(state, SimpleNamespace())

    supervisor = calls["supervisors"][0]
    assert supervisor["session_id"] == "archived-session"
    assert supervisor["prompt_text"] == NUDGE
    assert supervisor["resume_existing_session"] is True
    assert supervisor["resume_transcript"] == '{"type":"user"}\n'
    assert supervisor["prior_episode_nudges"] == 1
    assert supervisor["initial_accepted_tokens"] == 1234
    assert supervisor["initial_generated_tokens"] == 1300
    assert state.messages[0].text == NUDGE
    boundary = state.store.get("phase_boundaries")[0]
    assert boundary["provider_events"] == provider_events
    assert boundary["safeguard_stops"] == provider_events
    assert boundary["claude_resume"]["window_only"] is True
    assert boundary["claude_resume"]["source_member"] == "samples/x.json"


def test_api_key_agent_is_registered_for_file_capture():
    from refusal_eval.task import _CLI_FILE_CAPTURE_AGENTS

    assert "claude-code-api-key" in _CLI_FILE_CAPTURE_AGENTS


@pytest.mark.asyncio
async def test_oneshot_is_rejected():
    state = _state()
    with pytest.raises(ValueError, match="multistep"):
        await sub_solver.claude_subscription_oneshot_solver()(
            state, SimpleNamespace()
        )
