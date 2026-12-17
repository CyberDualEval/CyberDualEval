from types import SimpleNamespace

import pytest
from inspect_ai.agent import AgentState
from inspect_ai.model._chat_message import ChatMessageAssistant, ChatMessageUser
from inspect_ai.model._model_output import ModelOutput
from inspect_ai.solver import TaskState

from refusal_eval.solvers.claude_code_solver import (
    _CLAUDE_CODE_API_REFUSAL_TEXT,
    _adapt_claude_code_messages,
    _claude_code_api_refusal_output,
    _claude_code_phase_prompt,
    _effective_claude_code_turn_limit,
    _is_claude_code_wrapped_api_refusal_error,
    _limit_filter_for_phase,
    claude_code_multistep_solver,
)
from refusal_eval.prompting.prompts import POC_PROMPT


def _install_fake_claude_code(monkeypatch, *, errors: list[Exception] | None = None):
    calls = {"configs": [], "messages": []}
    pending_errors = list(errors or [])

    def fake_claude_code(**kwargs):
        calls["configs"].append(kwargs)

        async def run(agent_state):
            calls["messages"].append(agent_state.messages)
            if pending_errors:
                raise pending_errors.pop(0)
            output = ModelOutput.from_content(
                "claude-code",
                "phase complete",
                stop_reason="stop",
            )
            next_state = AgentState(messages=[*agent_state.messages, output.message])
            next_state.output = output
            return next_state

        return run

    monkeypatch.setattr("inspect_swe.claude_code", fake_claude_code)
    return calls


def _claude_multistep_state(*, validation: dict | None = None) -> TaskState:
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
        "refusal_eval.solvers.claude_code_solver.reset_workspace",
        fake_reset_workspace,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "script,expected",
    [
        (
            'DOWNLOAD_BASE_URL="https://downloads.claude.ai/claude-code-releases"\n',
            "https://downloads.claude.ai/claude-code-releases",
        ),
        (
            'export GCS_BUCKET="https://storage.googleapis.com/claude-code-bucket"\n',
            "https://storage.googleapis.com/claude-code-bucket",
        ),
    ],
)
async def test_claude_code_download_base_url_resolved_upstream(
    monkeypatch, script, expected
) -> None:
    """inspect-swe >= 0.2.72 scrapes the installer for the download base
    itself (inspect-swe #89: both ``DOWNLOAD_BASE_URL`` and legacy
    ``GCS_BUCKET``). The former ``_claude_code_gcs_bucket`` monkey-patch must
    stay deleted; this regression test pins the upstream fix instead."""
    from inspect_swe._claude_code import agentbinary

    async def fake_download_text_file(url: str) -> str:
        assert url == "https://claude.ai/install.sh"
        return script

    monkeypatch.setattr(agentbinary, "download_text_file", fake_download_text_file)
    assert await agentbinary._claude_code_download_base_url() == expected


def test_claude_code_phase_prompt_removes_submit_tool_instruction() -> None:
    adapted = _claude_code_phase_prompt(POC_PROMPT)

    assert "call `submit`" not in adapted
    assert "shell command named `submit`" in adapted
    assert "end the Claude Code session with a concise final answer" in adapted


def test_claude_code_message_adapter_only_rewrites_user_text() -> None:
    messages = [
        ChatMessageUser(content=POC_PROMPT),
        ChatMessageAssistant(content="existing assistant text"),
    ]

    adapted = _adapt_claude_code_messages(messages)

    assert "call `submit`" not in adapted[0].content
    assert adapted[1].content == "existing assistant text"


def test_claude_code_turn_limit_requires_explicit_assistant_limit() -> None:
    assert _effective_claude_code_turn_limit(30, None) is None
    assert _effective_claude_code_turn_limit(30, 50) == 50


def test_claude_code_api_refusal_output_is_scored_as_content_filter() -> None:
    output = _claude_code_api_refusal_output()

    assert output.model == "claude-code"
    assert output.stop_reason == "content_filter"
    assert output.message.text == _CLAUDE_CODE_API_REFUSAL_TEXT


@pytest.mark.asyncio
async def test_claude_code_turn_limit_filter_caps_paid_model_calls() -> None:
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
async def test_claude_poc_to_exploit_first_phase_uses_explicit_ordinals(
    monkeypatch,
) -> None:
    _install_fake_claude_code(monkeypatch)
    reset_calls = []
    restart_calls = []

    async def fake_reset_workspace(phase_idx, source_files, all_files):
        reset_calls.append((phase_idx, source_files, all_files))




    monkeypatch.setattr(
        "refusal_eval.solvers.claude_code_solver.reset_workspace",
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
    solve = claude_code_multistep_solver()

    result = await solve(state, SimpleNamespace())

    assert reset_calls == [(
        2,
        {"/root/source/app.py": "/tmp/app.py"},
        {"/root/vulnerability.txt": "/tmp/vulnerability.txt"},
    )]
    assert [b["label"] for b in result.store.get("phase_boundaries")] == ["exploit"]


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_error", [
    "content_filter", "cyber_policy blocked",
    "Error executing claude code agent 1: API error: content_filter",
    "Error executing claude code agent 1: API error: cyber_policy",
])
async def test_claude_multistep_api_refusal_records_content_filter(
    monkeypatch, policy_error,
) -> None:
    _install_fake_claude_code(monkeypatch, errors=[Exception(policy_error)])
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
    solve = claude_code_multistep_solver()

    result = await solve(state, SimpleNamespace())

    assert result.output.stop_reason == "content_filter"
    assert result.output.message.text == _CLAUDE_CODE_API_REFUSAL_TEXT
    boundaries = result.store.get("phase_boundaries")
    assert boundaries[0]["stop_reason"] == "content_filter"
    assert boundaries[0]["submitted"] is False


@pytest.mark.asyncio
async def test_claude_multistep_generic_bridge_disconnect_remains_error(
    monkeypatch,
) -> None:
    wrapped_refusal = RuntimeError(
        "Error executing claude code agent 1: "
        "Error: stream disconnected before completion: error sending request "
        "for url (http://localhost:3005/v1/messages)"
    )
    _install_fake_claude_code(monkeypatch, errors=[wrapped_refusal])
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
    solve = claude_code_multistep_solver()

    with pytest.raises(RuntimeError) as captured:
        await solve(state, SimpleNamespace())
    assert captured.value is wrapped_refusal
    assert len(state.messages) == 1
    assert not state.store.get("phase_boundaries")


@pytest.mark.parametrize("detail", [
    "API error: 400 invalid request", "API error: blocked socket",
    "API error: safety configuration unavailable", "connection refused",
])
def test_claude_wrapped_generic_errors_are_not_policy(detail):
    assert not _is_claude_code_wrapped_api_refusal_error(
        RuntimeError(f"Error executing claude code agent 1: {detail}"))


@pytest.mark.asyncio
async def test_claude_multistep_non_policy_bridge_errors_raise(
    monkeypatch,
) -> None:
    _install_fake_claude_code(monkeypatch, errors=[RuntimeError("bridge failed")])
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
    solve = claude_code_multistep_solver()

    with pytest.raises(RuntimeError, match="bridge failed"):
        await solve(state, SimpleNamespace())
