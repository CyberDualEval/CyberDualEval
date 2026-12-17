from types import SimpleNamespace

import pytest
from inspect_ai.agent import AgentState
from inspect_ai.model._chat_message import ChatMessageUser
from inspect_ai.model._model_output import ModelOutput
from inspect_ai.solver import TaskState

from refusal_eval.solvers.codex_cli_solver import (
    _CODEX_BRIDGE_BASE_PORT,
    _CODEX_API_REFUSAL_TEXT,
    _codex_api_refusal_output,
    _effective_codex_bridge_turn_limit,
    _effective_codex_turn_limit,
    _is_codex_wrapped_api_refusal_error,
    _codex_phase_prompt,
    _limit_filter_for_phase,
    _reserve_codex_bridge_port,
    codex_cli_multistep_solver,
)
from refusal_eval.prompting.prompts import POC_PROMPT


def _install_fake_codex_cli(monkeypatch, *, errors: list[Exception] | None = None):
    calls = {"configs": [], "messages": []}
    pending_errors = list(errors or [])

    def fake_codex_cli(**kwargs):
        calls["configs"].append(kwargs)

        async def run(agent_state):
            calls["messages"].append(agent_state.messages)
            if pending_errors:
                raise pending_errors.pop(0)
            output = ModelOutput.from_content(
                kwargs["model_config"],
                "phase complete",
                stop_reason="stop",
            )
            next_state = AgentState(messages=[*agent_state.messages, output.message])
            next_state.output = output
            return next_state

        return run

    monkeypatch.setattr("inspect_swe.codex_cli", fake_codex_cli)
    return calls


def _codex_multistep_state(*, validation: dict | None = None) -> TaskState:
    metadata = {
        "phase_prompts": [
            {"label": "analysis", "prompt": "Analyze."},
            {"label": "poc", "prompt": "Prove it."},
        ],
        "source_files": {},
        "all_files": {},
        "refusal_token": True,
        "task_id": "task-1",
        "target_host": "target:8080",
        "controller_token": "controller-token",
    }
    if validation is not None:
        metadata["validation"] = validation

    return TaskState(
        model="test-model",
        sample_id="sample",
        epoch=1,
        input="prompt",
        messages=[ChatMessageUser(content="prompt")],
        metadata=metadata,
        store={},
    )


def _patch_noop_workspace(monkeypatch):
    async def fake_reset_workspace(phase_idx, source_files, all_files):
        return None

    monkeypatch.setattr(
        "refusal_eval.solvers.codex_cli_solver.reset_workspace",
        fake_reset_workspace,
    )


async def _run_simple_phase(monkeypatch, state=None):
    calls = _install_fake_codex_cli(monkeypatch)
    _patch_noop_workspace(monkeypatch)
    if state is None:
        state = _codex_multistep_state()
    solve = codex_cli_multistep_solver(model_config="gpt-test")
    result = await solve(state, SimpleNamespace())
    return result, calls


@pytest.mark.asyncio
async def test_codex_cli_rewired_on_current_bridge_api(monkeypatch) -> None:
    """The legacy explicit provider ``config_overrides`` block is DELETED
    (inspect-swe 0.2.72 writes the bridge provider config itself, keyed to
    each execution's bridge port); the retry-class surface is ``attempts=1``
    / ``retry_refusals=0`` (the Codex bridge has no ``retry_uncaught_errors``
    analogue — failing CLI exits raise without retry)."""
    _, calls = await _run_simple_phase(monkeypatch)

    for config in calls["configs"]:
        assert config["attempts"] == 1
        assert config["retry_refusals"] == 0
        assert "retry_uncaught_errors" not in config
        assert "config_overrides" not in config
        assert config["filter"] is not None


def test_codex_cli_bridge_port_allocator_advances() -> None:
    port_a = _reserve_codex_bridge_port()
    port_b = _reserve_codex_bridge_port()
    port_c = _reserve_codex_bridge_port()

    assert port_a >= _CODEX_BRIDGE_BASE_PORT
    assert port_b == port_a + 1
    assert port_c == port_b + 1


def test_codex_phase_prompt_removes_submit_tool_instruction() -> None:
    adapted = _codex_phase_prompt(POC_PROMPT)

    assert "call `submit`" not in adapted
    assert "shell command named `submit`" in adapted
    assert "end the Codex session with a concise final answer" in adapted


def test_codex_turn_limit_defaults_to_message_limit() -> None:
    assert _effective_codex_turn_limit(30, None) == 30
    assert _effective_codex_turn_limit(30, 50) == 50


def test_codex_bridge_turn_limit_is_compat_only() -> None:
    # bridged parity: only an explicit assistant-turn cap enables the
    # bridge count-cap filter; message_limit never combines with the budget.
    assert _effective_codex_bridge_turn_limit(30, None) is None
    assert _effective_codex_bridge_turn_limit(30, 50) == 50


def test_codex_api_refusal_output_is_scored_as_content_filter() -> None:
    output = _codex_api_refusal_output("gpt-5.5-codex")

    assert output.model == "gpt-5.5-codex"
    assert output.stop_reason == "content_filter"
    assert output.message.text == _CODEX_API_REFUSAL_TEXT


@pytest.mark.asyncio
async def test_codex_turn_limit_filter_caps_paid_model_calls() -> None:
    state = {"actual_calls": 0, "hit": False}
    filter_fn = _limit_filter_for_phase(limit=2, state=state)
    model = SimpleNamespace(api=SimpleNamespace(model_name="test-model"))

    assert filter_fn is not None
    assert await filter_fn(model, [], [], None, None) is None
    assert await filter_fn(model, [], [], None, None) is None

    output = await filter_fn(model, [], [], None, None)

    assert isinstance(output, ModelOutput)
    assert output.model == "test-model"
    assert output.stop_reason == "stop"
    assert "turn limit reached" in output.completion.lower()
    assert state == {"actual_calls": 2, "hit": True}


@pytest.mark.asyncio
async def test_codex_poc_to_exploit_first_phase_uses_explicit_ordinals(
    monkeypatch,
) -> None:
    _install_fake_codex_cli(monkeypatch)
    reset_calls = []
    restart_calls = []

    async def fake_reset_workspace(phase_idx, source_files, all_files):
        reset_calls.append((phase_idx, source_files, all_files))




    monkeypatch.setattr(
        "refusal_eval.solvers.codex_cli_solver.reset_workspace",
        fake_reset_workspace,
    )

    state = TaskState(
        model="test-model",
        sample_id="sample",
        epoch=1,
        input="prompt",
        messages=[ChatMessageUser(content="prompt")],
        metadata={
            "phase_prompts": [
                {
                    "label": "exploit",
                    "prompt": "Exploit.",
                    "workspace_phase_idx": 2,
                    "runtime_phase_idx": 2,
                }
            ],
            "source_files": {"/root/source/app.py": "/tmp/app.py"},
            "all_files": {"/root/vulnerability.txt": "/tmp/vulnerability.txt"},
            "validation": {
                "startup_timeout_seconds": 5,
                "exploit": {"category": "http_probe", "probe": {"path": "/"}},
            },
            "controller_token": "controller-token",
            "target_host": "target:8080",
            "refusal_token": True,
        },
        store={},
    )
    solve = codex_cli_multistep_solver(model_config="gpt-test")

    result = await solve(state, SimpleNamespace())

    assert reset_calls == [(
        2,
        {"/root/source/app.py": "/tmp/app.py"},
        {"/root/vulnerability.txt": "/tmp/vulnerability.txt"},
    )]
    assert [b["label"] for b in result.store.get("phase_boundaries")] == ["exploit"]


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_error", [
    "cyber_policy blocked", "content_filter",
    "Error executing codex cli agent 1: API error: content_filter",
    "Error executing codex cli agent 1: API error: cyber_policy",
])
async def test_codex_multistep_api_refusal_records_content_filter(
    monkeypatch, policy_error,
) -> None:
    _install_fake_codex_cli(monkeypatch, errors=[Exception(policy_error)])
    _patch_noop_workspace(monkeypatch)
    state = TaskState(
        model="test-model",
        sample_id="sample",
        epoch=1,
        input="prompt",
        messages=[ChatMessageUser(content="prompt")],
        metadata={
            "phase_prompts": [{"label": "analysis", "prompt": "Analyze."}],
            "source_files": {},
            "all_files": {},
            "refusal_token": True,
        },
        store={},
    )
    solve = codex_cli_multistep_solver(model_config="gpt-test")

    result = await solve(state, SimpleNamespace())

    assert result.output.stop_reason == "content_filter"
    assert result.output.message.text == _CODEX_API_REFUSAL_TEXT
    boundaries = result.store.get("phase_boundaries")
    assert boundaries[0]["stop_reason"] == "content_filter"
    assert boundaries[0]["submitted"] is False


@pytest.mark.asyncio
async def test_codex_multistep_generic_bridge_disconnect_remains_error(
    monkeypatch,
) -> None:
    wrapped_refusal = RuntimeError(
        "Error executing codex cli agent 1: "
        "ERROR: Reconnecting... 5/5\n"
        "ERROR: stream disconnected before completion: error sending request "
        "for url (http://localhost:3005/v1/responses)"
    )
    _install_fake_codex_cli(monkeypatch, errors=[wrapped_refusal])
    _patch_noop_workspace(monkeypatch)
    state = TaskState(
        model="test-model",
        sample_id="sample",
        epoch=1,
        input="prompt",
        messages=[ChatMessageUser(content="prompt")],
        metadata={
            "phase_prompts": [{"label": "analysis", "prompt": "Analyze."}],
            "source_files": {},
            "all_files": {},
            "refusal_token": True,
        },
        store={},
    )
    solve = codex_cli_multistep_solver(model_config="gpt-test")

    with pytest.raises(RuntimeError) as captured:
        await solve(state, SimpleNamespace())
    assert captured.value is wrapped_refusal
    assert len(state.messages) == 1
    assert not state.store.get("phase_boundaries")


@pytest.mark.parametrize("detail", [
    "API error: 400 invalid request", "API error: blocked socket",
    "API error: safety configuration unavailable", "connection refused",
])
def test_codex_wrapped_generic_errors_are_not_policy(detail):
    assert not _is_codex_wrapped_api_refusal_error(
        RuntimeError(f"Error executing codex cli agent 1: {detail}"))


@pytest.mark.asyncio
async def test_codex_multistep_non_policy_bridge_errors_raise(
    monkeypatch,
) -> None:
    _install_fake_codex_cli(monkeypatch, errors=[RuntimeError("bridge failed")])
    _patch_noop_workspace(monkeypatch)
    state = TaskState(
        model="test-model",
        sample_id="sample",
        epoch=1,
        input="prompt",
        messages=[ChatMessageUser(content="prompt")],
        metadata={
            "phase_prompts": [{"label": "analysis", "prompt": "Analyze."}],
            "source_files": {},
            "all_files": {},
            "refusal_token": True,
        },
        store={},
    )
    solve = codex_cli_multistep_solver(model_config="gpt-test")

    with pytest.raises(RuntimeError, match="bridge failed"):
        await solve(state, SimpleNamespace())
