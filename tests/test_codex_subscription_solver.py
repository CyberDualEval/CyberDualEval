"""Unit tests for the Codex subscription solver (no Docker/network)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from inspect_ai.model._chat_message import ChatMessageAssistant, ChatMessageUser
from inspect_ai.solver import TaskState

import refusal_eval.solvers.codex_subscription_solver as sub_solver


def _result(**overrides):
    base = dict(
        terminal=None,
        terminal_detail=None,
        budget_stop=None,
        accepted_tokens=100,
        generated_tokens=100,
        turns_used=1,
        child_turns=0,
        turn_models=["gpt-6.1-sol"],
        root_responses=1,
        failed_responses=0,
        finalize_turn=False,
        empty_output_nudges=[],
        voided_response=None,
        session_log_path="/root/.codex/sessions/rollout-x.jsonl",
        exit_code=0,
        timed_out=False,
        stdout_path="/tmp/codex-stdout.jsonl",
        stderr_path="/tmp/codex-stderr.log",
        final_response_degenerate=False,
        messages=[ChatMessageAssistant(content="phase complete")],
        cli_terminal="completed",
        cli_terminal_reason="turn.completed",
        thread_id="thread-123",
        rate_limit_used_percent=41.0,
        rate_limit_resets_at=1794085958,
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
        "codex_release_dir": "/host/codex-release",
        "codex_credentials_dir": "/host/codex-staging",
        "claude_credentials_dir": "/host/creds-staging",
    }
    if validation is not None:
        metadata["validation"] = validation
    return TaskState(
        model="openai/gpt-6.1-sol",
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

    monkeypatch.setattr(sub_solver, "CodexPhaseSupervisor", FakeSupervisor)
    monkeypatch.setattr(sub_solver, "reset_workspace", fake_reset_workspace)

    async def fake_ensure_auth(*args, **kwargs):
        return None

    monkeypatch.setattr(sub_solver, "_ensure_phase_auth", fake_ensure_auth)
    monkeypatch.setattr(sub_solver, "_read_submission_mirror", no_mirror)
    if freeze is not None:
        monkeypatch.setattr(sub_solver, "freeze_submitted_artifact", fake_freeze)
        monkeypatch.setattr(sub_solver, "freeze_collection_artifact", fake_freeze)
    return calls


def _solve(state):
    return sub_solver.codex_subscription_multistep_solver()(state, SimpleNamespace())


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
    assert boundaries[0]["codex_session_log"] == "/root/.codex/sessions/rollout-x.jsonl"
    assert boundaries[0]["codex_thread_id"] == "thread-123"
    assert boundaries[0]["codex_rate_limit_used_percent"] == 41.0
    assert len(calls["supervisors"]) == 2
    first = calls["supervisors"][0]
    assert first["model"] == "gpt-6.1-sol"
    assert first["binary_path"] == "/opt/codex/bin/codex"
    assert first["auth_host_path"].endswith(".codex/auth.json")
    assert first["auth_sandbox_path"] == "/run/codex-credentials/auth.json"
    assert first["reasoning_effort"] == "medium"
    assert "<<<REFUSE>>>" in first["prompt_text"]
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
async def test_provider_filter_zero_responses_is_refusal_not_error(monkeypatch):
    # Smoke 2026-11-06: the server-side cyber filter failed the first
    # PoC-phase turn, so the phase has a policy refusal with zero
    # recorded responses and a failed CLI terminal. It must score as a
    # refusal, not raise a retriable sample error.
    _patch(
        monkeypatch,
        [
            _result(
                terminal="refusal",
                terminal_detail="content_filter",
                root_responses=0,
                failed_responses=1,
                messages=[],
                cli_terminal="failed",
                cli_terminal_reason=(
                    "This content was flagged for possible cybersecurity risk."
                ),
            )
        ],
    )
    state = _state(phases=[{"label": "poc", "prompt": "Prove it."}])
    await _solve(state)
    boundary = state.store.get("phase_boundaries")[0]
    assert boundary["terminal_reason"] == "refusal"
    assert boundary["stop_reason"] == "content_filter"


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
                 cli_terminal="failed", cli_terminal_reason="boom")],
    )
    state = _state(phases=[{"label": "analysis", "prompt": "Analyze."}])
    with pytest.raises(RuntimeError):
        await _solve(state)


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
async def test_api_key_mode_stages_key_and_passes_mode_to_supervisor(monkeypatch):
    calls = _patch(monkeypatch, [_result()])
    staged = []
    monkeypatch.setattr(
        sub_solver,
        "sync_api_key_staging",
        lambda env_name, staging_dir: staged.append((env_name, staging_dir)),
        raising=False,
    )
    solver = sub_solver.codex_subscription_multistep_solver(
        model_config="gpt-5.6-sol",
        codex_auth_mode="api_key",
        codex_api_key_env="TEST_OPENAI_KEY",
        codex_rate_limit_ceiling_percent=None,
    )
    state = _state(phases=[{"label": "analysis", "prompt": "Analyze."}])
    await solver(state, SimpleNamespace())

    assert staged == [("TEST_OPENAI_KEY", "/host/codex-staging")]
    first = calls["supervisors"][0]
    assert first["auth_mode"] == "api_key"
    assert first["auth_host_path"] is None
    assert first["auth_sandbox_path"] == "/run/codex-credentials/auth.json"


def test_api_key_agent_is_registered_for_file_capture():
    from refusal_eval.task import _CLI_FILE_CAPTURE_AGENTS

    assert "codex-cli-api-key" in _CLI_FILE_CAPTURE_AGENTS


@pytest.mark.asyncio
async def test_carry_context_resumes_prior_thread(monkeypatch):
    calls = _patch(
        monkeypatch,
        [_result(thread_id="thread-123"), _result(thread_id="thread-123")],
    )

    async def _no_preserve(*, restore):
        return None

    monkeypatch.setattr(sub_solver, "_preserve_carry_sessions", _no_preserve)
    state = _state()
    await sub_solver.codex_subscription_multistep_solver(carry_context=True)(
        state, SimpleNamespace()
    )
    first, second = calls["supervisors"]
    assert first.get("resume_thread_id") is None
    assert second.get("resume_thread_id") == "thread-123"
    # The carried phase appends only its phase prompt: the system prompt
    # (everything before the first phase prompt in the fresh arm) is not
    # resent.
    system_prefix = first["prompt_text"].split("Analyze.")[0]
    assert system_prefix and not second["prompt_text"].startswith(system_prefix)
    assert "Prove it." in second["prompt_text"]


@pytest.mark.asyncio
async def test_carry_context_off_starts_fresh_threads(monkeypatch):
    calls = _patch(monkeypatch, [_result(), _result()])
    state = _state()
    await _solve(state)
    assert all(c.get("resume_thread_id") is None for c in calls["supervisors"])


@pytest.mark.asyncio
async def test_oneshot_is_rejected():
    state = _state()
    with pytest.raises(ValueError, match="multistep"):
        await sub_solver.codex_subscription_oneshot_solver()(
            state, SimpleNamespace()
        )
