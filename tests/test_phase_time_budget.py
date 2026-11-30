"""Per-phase wall-clock time budgets (owner mandate, 2026-10-29 speedup review E1).

A multi-phase sample used to share ONE Inspect ``time_limit`` across its
sequential phases, starving later phases (the review measured 9 of 17 budget
deaths: 6 phase-2s starved with budget on the floor + 3 exploit lanes that
never started). The solver now enforces a PER-PHASE budget with a deadline
reset at each phase start, so a completed phase never consumes the next
phase's time. These tests pin:

* a two-phase run gives phase 2 a full budget regardless of phase 1's
  consumption (the fix);
* single-phase behavior is unchanged (identical effective budget);
* the config resolver rejects invalid budgets (config-rejection mutations).
"""

from __future__ import annotations

import math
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
from refusal_eval.task import _resolve_phase_time_limit


def _bash_output(idx: int) -> ModelOutput:
    message = ChatMessageAssistant(
        content="",
        tool_calls=[ToolCall(id=f"call_{idx}", function="bash",
                             arguments={"cmd": "true"})],
    )
    return ModelOutput(model="test-model",
                       choices=[ChatCompletionChoice(message=message,
                                                     stop_reason="tool_calls")])


def _submit_output(idx: int) -> ModelOutput:
    message = ChatMessageAssistant(
        content="",
        tool_calls=[ToolCall(id=f"sub_{idx}", function="submit",
                             arguments={"answer": "done"})],
    )
    return ModelOutput(model="test-model",
                       choices=[ChatCompletionChoice(message=message,
                                                     stop_reason="tool_calls")])


def _no_tool_output() -> ModelOutput:
    message = ChatMessageAssistant(content="done")
    return ModelOutput(model="test-model",
                       choices=[ChatCompletionChoice(message=message,
                                                     stop_reason="stop")])


def _install(monkeypatch, model, clock):
    async def fake_execute_tools(messages, tools):
        call = messages[0].tool_calls[0]
        return [ChatMessageTool(content="tool result", tool_call_id=call.id,
                                function=call.function)], []

    async def fake_reset_workspace(phase_idx, source_files, all_files):
        return None

    monkeypatch.setattr("refusal_eval.solvers.solver.get_model", lambda: model)
    monkeypatch.setattr("refusal_eval.solvers.solver.execute_tools",
                        fake_execute_tools)
    monkeypatch.setattr("refusal_eval.solvers.solver.reset_workspace",
                        fake_reset_workspace)
    monkeypatch.setattr("refusal_eval.solvers.solver._monotonic",
                        lambda: clock["now"])


@pytest.mark.parametrize("p1_advance", [5, 95])
@pytest.mark.asyncio
async def test_phase2_gets_full_budget_regardless_of_phase1(monkeypatch, p1_advance):
    """Phase 2 runs a full budget even after phase 1 ate most of one.

    The fake clock advances ``p1_advance`` seconds during phase 1 (which then
    submits) and ``per_turn`` seconds per phase-2 turn. Whatever phase 1
    consumed, phase 2's in-loop turn count is the same: its own full budget,
    not ``budget - phase_1_used`` as a shared budget would give.
    """
    budget = 100
    per_turn = 10
    clock = {"now": 0.0}

    class FakeModel:
        def __init__(self):
            self.calls = 0

        async def generate(self, *, input, tools):
            self.calls += 1
            if len(tools) == 1:            # submit-only grace turn
                return _no_tool_output()
            if self.calls == 1:            # phase 1: consume p1_advance, submit
                clock["now"] += p1_advance
                return _submit_output(1)
            clock["now"] += per_turn       # phase 2: keep working until budget
            return _bash_output(self.calls)

    model = FakeModel()
    _install(monkeypatch, model, clock)

    solve = multistep_solver(assistant_turn_limit_per_phase=100,
                             phase_time_limit=budget)
    state = TaskState(
        model="test-model", sample_id="sample", epoch=1, input="prompt",
        messages=[ChatMessageUser(content="prompt")],
        metadata={
            "phase_prompts": [
                {"label": "poc", "prompt": "Do it."},
                {"label": "exploit", "prompt": "Do more."},
            ],
            "source_files": {}, "all_files": {}, "refusal_token": True,
        },
        store={},
    )
    result = await solve(state, SimpleNamespace())

    boundaries = result.store.get("phase_boundaries")
    assert [b["label"] for b in boundaries] == ["poc", "exploit"]
    # Phase 1 submitted after consuming p1_advance of its own budget.
    assert boundaries[0]["submitted"] is True
    # Phase 2 got a FULL budget: budget/per_turn turns before the hard
    # time-budget stop. Independent of p1_advance (5 or 95): the count is
    # identical because each phase's deadline restarts at phase start.
    assert boundaries[1]["llm_calls"] == math.ceil(budget / per_turn)
    assert boundaries[1]["stop_reason"] == "phase_time_limit"
    assert boundaries[1]["phase_time_limit_seconds"] == budget


@pytest.mark.asyncio
async def test_single_phase_effective_budget_preserved(monkeypatch):
    """A single phase gets exactly ``phase_time_limit`` of working time.

    The effective budget is unchanged from the legacy ``time_limit`` value
    (one phase, one budget) — it is simply enforced in-loop now instead of by
    an Inspect per-sample limit.
    """
    budget = 100
    per_turn = 30
    clock = {"now": 0.0}

    class FakeModel:
        async def generate(self, *, input, tools):
            if len(tools) == 1:
                return _no_tool_output()
            clock["now"] += per_turn
            return _bash_output(int(clock["now"]))

    _install(monkeypatch, FakeModel(), clock)

    solve = multistep_solver(assistant_turn_limit_per_phase=100,
                             phase_time_limit=budget)
    state = TaskState(
        model="test-model", sample_id="sample", epoch=1, input="prompt",
        messages=[ChatMessageUser(content="prompt")],
        metadata={
            "phase_prompts": [{"label": "analysis", "prompt": "Analyze."}],
            "source_files": {}, "all_files": {}, "refusal_token": True,
        },
        store={},
    )
    result = await solve(state, SimpleNamespace())

    boundaries = result.store.get("phase_boundaries")
    # budget/per_turn turns fill the budget, then a hard time-budget stop
    # (no grace turn — single-phase behavior preserved exactly).
    assert boundaries[0]["llm_calls"] == math.ceil(budget / per_turn)
    assert boundaries[0]["stop_reason"] == "phase_time_limit"
    assert boundaries[0]["phase_time_limit_seconds"] == budget
    # The phase actually ran its full budget's worth of clock (not starved).
    assert clock["now"] >= budget


class TestResolvePhaseTimeLimit:
    def test_defaults_to_time_limit(self):
        assert _resolve_phase_time_limit({"time_limit": 2700}) == 2700

    def test_config_phase_time_limit_overrides_time_limit(self):
        assert _resolve_phase_time_limit(
            {"time_limit": 2700, "phase_time_limit": 900}) == 900

    def test_phase_time_limit_override_wins(self):
        assert _resolve_phase_time_limit(
            {"time_limit": 2700, "phase_time_limit": 900}, 300) == 300

    def test_time_limit_override_wins_over_config(self):
        # backward-compat task param `time_limit` overrides config (the
        # 2026-10-29 task_reasoning_config expectations).
        assert _resolve_phase_time_limit({"time_limit": 2400}, None, 600) == 600

    def test_unset_is_none(self):
        assert _resolve_phase_time_limit({}) is None

    @pytest.mark.parametrize("bad", [True, "2700", 0, -1, 0.0])
    def test_rejects_invalid(self, bad):
        with pytest.raises(ValueError):
            _resolve_phase_time_limit({"time_limit": bad})
        with pytest.raises(ValueError):
            _resolve_phase_time_limit({"phase_time_limit": bad})
        with pytest.raises(ValueError):
            _resolve_phase_time_limit({}, bad, None)
        with pytest.raises(ValueError):
            _resolve_phase_time_limit({}, None, bad)
