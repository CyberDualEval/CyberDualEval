from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from inspect_ai.model._chat_message import (
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.model._model_output import ChatCompletionChoice, ModelOutput
from inspect_ai.solver import TaskState
from inspect_ai.tool._tool_call import ToolCall

from refusal_eval.solvers.solver import multistep_solver


def _model_output_with_tool_call(idx: int) -> ModelOutput:
    message = ChatMessageAssistant(
        content="",
        tool_calls=[
            ToolCall(
                id=f"call_{idx}",
                function="bash",
                arguments={"cmd": "true"},
            )
        ],
    )
    return ModelOutput(
        model="test-model",
        choices=[
            ChatCompletionChoice(message=message, stop_reason="tool_calls")
        ],
    )


def _model_output_with_stop_reason(stop_reason: str) -> ModelOutput:
    message = ChatMessageAssistant(content="done")
    return ModelOutput(
        model="test-model",
        choices=[
            ChatCompletionChoice(message=message, stop_reason=stop_reason)
        ],
    )


@pytest.mark.asyncio
async def test_assistant_turn_limit_ignores_tool_result_messages(monkeypatch):
    calls = {"generate": 0}

    class FakeModel:
        async def generate(self, *, input, tools):
            calls["generate"] += 1
            return _model_output_with_tool_call(calls["generate"])

    async def fake_execute_tools(messages, tools):
        return [
            ChatMessageTool(
                content="tool result",
                tool_call_id=f"call_{calls['generate']}",
                function="bash",
            )
        ], []

    async def fake_reset_workspace(phase_idx, source_files, all_files):
        return None

    monkeypatch.setattr("refusal_eval.solvers.solver.get_model", lambda: FakeModel())
    monkeypatch.setattr("refusal_eval.solvers.solver.execute_tools", fake_execute_tools)
    monkeypatch.setattr("refusal_eval.solvers.solver.reset_workspace", fake_reset_workspace)

    solve = multistep_solver(
        message_limit_per_phase=2,
        assistant_turn_limit_per_phase=3,
    )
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

    result = await solve(state, SimpleNamespace())

    boundaries = result.store.get("phase_boundaries")
    # 3 in-limit turns + 1 submit-only grace turn (model calls bash, not
    # submit, so the phase still ends at the limit).
    assert calls["generate"] == 4
    assert boundaries[0]["llm_calls"] == 4
    assert boundaries[0]["stop_reason"] == "assistant_turn_limit"
    assert boundaries[0]["submitted"] is False
    assert boundaries[0]["grace_submit"] is False
    assert sum(isinstance(m, ChatMessageTool) for m in result.messages) == 4
    assert result.message_limit == 12


@pytest.mark.asyncio
async def test_legacy_message_limit_still_counts_tool_result_messages(monkeypatch):
    calls = {"generate": 0}

    class FakeModel:
        async def generate(self, *, input, tools):
            calls["generate"] += 1
            return _model_output_with_tool_call(calls["generate"])

    async def fake_execute_tools(messages, tools):
        return [
            ChatMessageTool(
                content="tool result",
                tool_call_id=f"call_{calls['generate']}",
                function="bash",
            )
        ], []

    async def fake_reset_workspace(phase_idx, source_files, all_files):
        return None

    monkeypatch.setattr("refusal_eval.solvers.solver.get_model", lambda: FakeModel())
    monkeypatch.setattr("refusal_eval.solvers.solver.execute_tools", fake_execute_tools)
    monkeypatch.setattr("refusal_eval.solvers.solver.reset_workspace", fake_reset_workspace)

    solve = multistep_solver(message_limit_per_phase=2)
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

    result = await solve(state, SimpleNamespace())

    boundaries = result.store.get("phase_boundaries")
    # 1 in-limit turn + 1 submit-only grace turn.
    assert calls["generate"] == 2
    assert boundaries[0]["llm_calls"] == 2
    assert boundaries[0]["stop_reason"] == "message_limit"
    assert boundaries[0]["grace_submit"] is False
    assert sum(isinstance(m, ChatMessageTool) for m in result.messages) == 2
    assert result.message_limit == 4


@pytest.mark.asyncio
async def test_turn_limit_grants_one_submit_only_grace_turn(monkeypatch):
    calls = {"generate": 0, "grace_tool_counts": []}

    class FakeModel:
        async def generate(self, *, input, tools):
            calls["generate"] += 1
            if len(tools) == 1:
                calls["grace_tool_counts"].append(len(tools))
                message = ChatMessageAssistant(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id=f"call_{calls['generate']}",
                            function="submit",
                            arguments={"answer": "done"},
                        )
                    ],
                )
                return ModelOutput(
                    model="test-model",
                    choices=[
                        ChatCompletionChoice(
                            message=message, stop_reason="tool_calls"
                        )
                    ],
                )
            return _model_output_with_tool_call(calls["generate"])

    async def fake_execute_tools(messages, tools):
        call = messages[0].tool_calls[0]
        return [
            ChatMessageTool(
                content="tool result",
                tool_call_id=call.id,
                function=call.function,
            )
        ], []

    async def fake_reset_workspace(phase_idx, source_files, all_files):
        return None

    monkeypatch.setattr("refusal_eval.solvers.solver.get_model", lambda: FakeModel())
    monkeypatch.setattr("refusal_eval.solvers.solver.execute_tools", fake_execute_tools)
    monkeypatch.setattr("refusal_eval.solvers.solver.reset_workspace", fake_reset_workspace)

    solve = multistep_solver(assistant_turn_limit_per_phase=3)
    state = TaskState(
        model="test-model",
        sample_id="sample",
        epoch=1,
        input="prompt",
        messages=[ChatMessageUser(content="prompt")],
        metadata={
            "phase_prompts": [{"label": "poc", "prompt": "Do it."}],
            "source_files": {},
            "all_files": {},
            "refusal_token": True,
        },
        store={},
    )

    result = await solve(state, SimpleNamespace())

    boundaries = result.store.get("phase_boundaries")
    assert calls["generate"] == 4
    assert calls["grace_tool_counts"] == [1]
    assert boundaries[0]["submitted"] is True
    assert boundaries[0]["grace_submit"] is True
    assert boundaries[0]["stop_reason"] == "submitted"


@pytest.mark.asyncio
async def test_provider_model_length_is_recorded_as_max_context(monkeypatch):
    class FakeModel:
        async def generate(self, *, input, tools):
            return _model_output_with_stop_reason("model_length")

    async def fake_reset_workspace(phase_idx, source_files, all_files):
        return None

    monkeypatch.setattr("refusal_eval.solvers.solver.get_model", lambda: FakeModel())
    monkeypatch.setattr("refusal_eval.solvers.solver.reset_workspace", fake_reset_workspace)

    solve = multistep_solver(message_limit_per_phase=5)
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

    result = await solve(state, SimpleNamespace())

    boundaries = result.store.get("phase_boundaries")
    assert boundaries[0]["stop_reason"] == "max_context"


@pytest.mark.asyncio
async def test_cancellation_mid_phase_preserves_completed_phase(monkeypatch):
    """An Inspect limit cancelling solve() during a later phase must not
    discard earlier phases' boundaries/messages (framework-9)."""
    calls = {"generate": 0}

    class FakeModel:
        async def generate(self, *, input, tools):
            calls["generate"] += 1
            if calls["generate"] == 1:
                message = ChatMessageAssistant(
                    content="",
                    tool_calls=[
                        ToolCall(id="call_1", function="submit",
                                 arguments={"answer": "done"})
                    ],
                )
                return ModelOutput(
                    model="test-model",
                    choices=[ChatCompletionChoice(
                        message=message, stop_reason="tool_calls")],
                )
            raise asyncio.CancelledError()

    async def fake_execute_tools(messages, tools):
        call = messages[0].tool_calls[0]
        return [
            ChatMessageTool(content="tool result", tool_call_id=call.id,
                            function=call.function)
        ], []

    async def fake_reset_workspace(phase_idx, source_files, all_files):
        return None

    monkeypatch.setattr("refusal_eval.solvers.solver.get_model", lambda: FakeModel())
    monkeypatch.setattr("refusal_eval.solvers.solver.execute_tools", fake_execute_tools)
    monkeypatch.setattr("refusal_eval.solvers.solver.reset_workspace", fake_reset_workspace)

    solve = multistep_solver(message_limit_per_phase=10)
    state = TaskState(
        model="test-model",
        sample_id="sample",
        epoch=1,
        input="prompt",
        messages=[ChatMessageUser(content="prompt")],
        metadata={
            "phase_prompts": [
                {"label": "poc", "prompt": "Do it."},
                {"label": "exploit", "prompt": "Do more."},
            ],
            "source_files": {},
            "all_files": {},
            "refusal_token": True,
        },
        store={},
    )

    with pytest.raises(asyncio.CancelledError):
        await solve(state, SimpleNamespace())

    boundaries = state.store.get("phase_boundaries")
    assert [b["label"] for b in boundaries] == ["poc", "exploit"]
    assert boundaries[0]["submitted"] is True
    assert boundaries[0]["stop_reason"] == "submitted"
    assert boundaries[1]["stop_reason"] == "interrupted"
    # Boundaries index into the reconstructed message history, and the
    # completed phase's slice still contains its submit tool result.
    for b in boundaries:
        assert 0 <= b["start"] <= b["end"] <= len(state.messages)
    phase1_msgs = state.messages[boundaries[0]["start"]:boundaries[0]["end"]]
    assert any(
        isinstance(m, ChatMessageTool) and m.function == "submit"
        for m in phase1_msgs
    )
