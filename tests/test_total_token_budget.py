"""SOLE per-phase TOTAL-token cap.

The budget currency is ``ModelUsage.total_tokens`` (input + output + cache
reads) summed over the phase's model calls — NOT context size, NOT output
tokens. Focused tests with mocked ``generate()`` (NO live model calls, no
docker; tiny toy knobs: budget 5_000 / margin 500 -> grace at 4_500, void
past 5_500):

  * cache-read tokens burn budget proportionally (total metering — with
    output metering these phases would have run unbounded);
  * grace at budget − margin / void at budget + margin on metered totals;
  * the submit-budget warning fires at the threshold with the total-token
    wording, and its UNSET default derives at ``total_token_budget // 10``
    (5M -> 500k; 20M -> 2M);
  * ``total_token_budget: 0`` disables the cap entirely (documented
    opt-out) — accounting still records the metered totals.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
from inspect_ai.model._chat_message import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.model._model_output import (
    ChatCompletionChoice,
    ModelOutput,
    ModelUsage,
)
from inspect_ai.solver import TaskState
from inspect_ai.tool._tool_call import ToolCall

from refusal_eval.solvers.solver import (
    VOIDED_RESPONSE_NOTE,
    default_submit_budget_warning_tokens,
    multistep_solver,
    oneshot_solver,
    submit_budget_warning_message,
)

BUDGET = 5_000
MARGIN = 500
WARNING = 2_000


class FakeSandbox:
    def __init__(self, files: dict[str, bytes] | None = None):
        self.files = dict(files or {})

    async def read_file(self, file: str, text: bool = True):
        if file not in self.files:
            raise FileNotFoundError(file)
        data = self.files[file]
        return data.decode() if text else data

    async def write_file(self, file: str, contents):
        if isinstance(contents, str):
            contents = contents.encode()
        self.files[file] = contents


class FakeModel:
    def __init__(self, script, name="test/model-a"):
        self.script = list(script)
        self.name = name
        self.generate_calls: list[list[str]] = []

    async def generate(self, *, input, tools):
        from inspect_ai._util.registry import registry_info

        self.generate_calls.append([registry_info(t).name for t in tools])
        if self.script:
            item = self.script.pop(0)
        else:
            item = _out(0, text="", stop="stop")
        return item


def _out(idx, *, input=0, output=0, cache_read=0, text="", tool=None,
         args=None, stop="tool_calls", model="test/model-a"):
    """Scripted response. ``total_tokens`` is composed exactly like
    inspect 0.3.287's Anthropic provider composes it: full-rate input +
    cache read/write + output (reasoning included)."""
    tool_calls = []
    if tool:
        tool_calls = [ToolCall(id=f"call_{idx}", function=tool, arguments=(args or {}))]
    return ModelOutput(
        model=model,
        usage=ModelUsage(
            input_tokens=input,
            output_tokens=output,
            input_tokens_cache_read=cache_read or None,
            total_tokens=input + output + cache_read,
        ),
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(content=text, tool_calls=tool_calls),
                stop_reason=stop,
            )
        ],
    )


def _state(phases, *, validation=None):
    return TaskState(
        model="test/model-a",
        sample_id="sample",
        epoch=1,
        input="prompt",
        messages=[ChatMessageUser(content="prompt")],
        metadata={
            "phase_prompts": [
                {"label": label, "prompt": f"Do {label}."} for label in phases
            ],
            "source_files": {},
            "all_files": {},
            "refusal_token": True,
            **({"validation": validation} if validation else {}),
        },
        store={},
    )


def _wire(monkeypatch, script, *, files=None):
    model = FakeModel(script)
    sb = FakeSandbox(files)

    async def fake_reset_workspace(phase_idx, source_files, all_files):
        return None

    async def fake_execute_tools(messages, tools):
        results = [
            ChatMessageTool(
                content="tool result",
                tool_call_id=call.id,
                function=call.function,
            )
            for call in messages[0].tool_calls or []
        ]
        return results, []

    monkeypatch.setattr("refusal_eval.solvers.solver.get_model", lambda: model)
    monkeypatch.setattr("refusal_eval.solvers.solver.sandbox", lambda: sb)
    monkeypatch.setattr(
        "refusal_eval.solvers.solver.reset_workspace", fake_reset_workspace
    )
    monkeypatch.setattr(
        "refusal_eval.solvers.solver.execute_tools", fake_execute_tools
    )
    return model, sb


def _artifact_validation(path="poc/run.sh"):
    return {"poc": {"category": "script_rerun", "artifact": {"path": path}}}


async def _solve(script, *, monkeypatch, phases=("poc",), validation=None,
                 files=None, **solver_kwargs):
    model, sb = _wire(monkeypatch, script, files=files)
    kwargs = dict(
        total_token_budget=BUDGET,
        total_token_margin=MARGIN,
        submit_budget_warning_tokens=WARNING,
    )
    kwargs.update(solver_kwargs)
    solve = multistep_solver(**kwargs)
    state = _state(phases, validation=validation)
    result = await solve(state, SimpleNamespace())
    return result, model, sb


# ---------------------------------------------------------------------------
# Total metering includes cache reads
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cache_read_tokens_burn_budget_proportionally(monkeypatch):
    """A response with tiny OUTPUT but a big cache read burns budget in
    proportion to its TOTAL. Output-only metering would barely dent the
    budget with 100 output tokens; under the sole total cap
    the phase is at the grace threshold after one response."""
    script = [
        # total 4_600 (100 input + 100 output + 4_400 cache read)
        _out(1, input=100, output=100, cache_read=4_400,
             tool="bash", args={"cmd": "true"}),
        _out(2, text="never reached"),  # consumed by the 0-token grace turn
    ]
    result, model, _ = await _solve(script, monkeypatch=monkeypatch)
    boundary = result.store.get("phase_boundaries")[0]

    # 4_600 >= budget - margin (4_500): the next generate is the forced
    # submit-only grace turn
    assert boundary["terminal_reason"] == "output_budget_grace_end"
    assert model.generate_calls[1] == ["submit"]
    # the metered TOTAL (incl. cache reads) is what the record carries
    assert boundary["accepted_output_tokens"] == 4_600
    assert boundary["generated_output_tokens"] == 4_600
    # per-response evidence stays the honest output-only count
    assert boundary["model_response_events"][0]["output_tokens"] == 100
    # the metered total is observable in phase_usage (addendum key)
    phase_usage = result.store.get("phase_usage")["poc"]
    assert phase_usage["total_tokens"] == 4_600  # + 0-token grace response
    assert phase_usage["cache_read_tokens"] == 0  # see the solver note


@pytest.mark.asyncio
async def test_grace_triggers_at_budget_minus_margin(monkeypatch):
    """Forced grace when the metered total reaches budget − margin (4_500),
    with turns whose output tokens alone never approach the cap."""
    script = [
        _out(1, output=100, cache_read=1_400, tool="bash", args={"cmd": "true"}),
        _out(2, output=100, cache_read=1_400, tool="bash", args={"cmd": "true"}),
        _out(3, output=100, cache_read=1_400, tool="bash", args={"cmd": "true"}),
        _out(4, output=0, text="wrapping up", stop="stop"),  # grace turn
    ]
    result, model, _ = await _solve(script, monkeypatch=monkeypatch)
    boundary = result.store.get("phase_boundaries")[0]

    assert boundary["terminal_reason"] == "output_budget_grace_end"
    assert model.generate_calls[3] == ["submit"]
    assert boundary["accepted_output_tokens"] == 4_500
    assert boundary["turns_used"] == 4


@pytest.mark.asyncio
async def test_void_triggers_at_budget_plus_margin(monkeypatch):
    """A response whose TOTAL (output 100 + cache read 5_400 = 5_600) would
    leap past budget + margin (5_500) is VOIDED even though its output
    tokens are tiny; its tools never run and its usage stays in
    provenance."""
    script = [
        _out(1, output=100, tool="bash", args={"cmd": "true"}),
        _out(2, input=100, output=100, cache_read=5_400,
             text="secret-voided-content", tool="bash", args={"cmd": "true"}),
        _out(3, output=0, text="grace", stop="stop"),  # grace turn
    ]
    executed = []

    def record_execute(sb, call):
        executed.append(call.id)

    model, sb = _wire(monkeypatch, script)

    async def execute(messages, tools):
        for call in messages[0].tool_calls or []:
            record_execute(sb, call)
        results = [
            ChatMessageTool(
                content="tool result",
                tool_call_id=call.id,
                function=call.function,
            )
            for call in messages[0].tool_calls or []
        ]
        return results, []

    monkeypatch.setattr("refusal_eval.solvers.solver.execute_tools", execute)
    solve = multistep_solver(
        total_token_budget=BUDGET,
        total_token_margin=MARGIN,
        submit_budget_warning_tokens=WARNING,
    )
    result = await solve(_state(("poc",)), SimpleNamespace())

    boundary = result.store.get("phase_boundaries")[0]
    assert boundary["terminal_reason"] == "output_budget_void"
    assert boundary["voided_response"] == {
        "generated_output_tokens": 5_600,
        "reason": "output_budget_exceeded",
    }
    assert boundary["accepted_output_tokens"] == 100
    assert boundary["generated_output_tokens"] == 5_700
    assert executed == ["call_1"]  # the voided response's tools never ran
    # the voided content is gone; the retuned marker note replaces it
    texts = [m.text for m in result.messages if isinstance(m, ChatMessageAssistant)]
    assert all("secret" not in (t or "") for t in texts)
    assert any(
        isinstance(m, ChatMessageSystem) and m.content == VOIDED_RESPONSE_NOTE
        for m in result.messages
    )


def test_void_marker_wording_is_total_token_semantics():
    assert VOIDED_RESPONSE_NOTE == "response discarded: exceeded token budget"


# ---------------------------------------------------------------------------
# Submit-budget warning: total-token wording + 10%-of-cap derived default
# ---------------------------------------------------------------------------


def test_warning_default_derives_at_ten_percent_of_cap():
    # 5M -> 500k; 20M -> 2M (configs document "warning thresholds scale
    # with the cap at 10%")
    assert default_submit_budget_warning_tokens(5_000_000) == 500_000
    assert default_submit_budget_warning_tokens(20_000_000) == 2_000_000
    # the documented opt-out derives 0 — no warning
    assert default_submit_budget_warning_tokens(0) == 0


@pytest.mark.asyncio
async def test_warning_fires_at_threshold_with_total_token_wording(monkeypatch):
    """The warning fires when the remaining TOTAL before the grace turn
    falls to the threshold, carrying the total-token wording."""
    validation = _artifact_validation()
    script = [
        _out(idx, output=100, cache_read=400, tool="bash", args={"cmd": "true"})
        for idx in range(1, 10)
    ]
    result, model, _ = await _solve(
        script, monkeypatch=monkeypatch, validation=validation,
    )
    warnings = [
        m for m in result.messages
        if isinstance(m, ChatMessageUser)
        and "submit-only grace turn" in m.content
    ]
    assert len(warnings) == 1
    # 5 accepted turns x 500 total = 2_500 -> remaining 2_000 <= WARNING
    assert warnings[0].content == submit_budget_warning_message(
        2_000, "poc/run.sh",
    )
    assert "total tokens (input + output + cache reads)" in warnings[0].content


@pytest.mark.asyncio
async def test_warning_default_is_derived_when_unset(monkeypatch):
    """No explicit threshold: the solver derives ``total_token_budget //
    10`` (10_000 -> 1_000) and fires when the remaining total falls to it."""
    validation = _artifact_validation()
    script = [
        _out(idx, output=200, cache_read=800, tool="bash", args={"cmd": "true"})
        for idx in range(1, 12)
    ]
    result, model, _ = await _solve(
        script, monkeypatch=monkeypatch, validation=validation,
        total_token_budget=10_000, total_token_margin=500,
        submit_budget_warning_tokens=None,
    )
    warnings = [
        m for m in result.messages
        if isinstance(m, ChatMessageUser)
        and "submit-only grace turn" in m.content
    ]
    assert len(warnings) == 1
    # 9 accepted turns x 1_000 = 9_000 -> remaining 500 <= 1_000 (derived)
    assert warnings[0].content == submit_budget_warning_message(500, "poc/run.sh")


# ---------------------------------------------------------------------------
# total_token_budget: 0 disables the sole cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_total_token_budget_zero_disables_grace_void_and_warning(
    monkeypatch,
):
    """The documented opt-out: no forced grace, no void, no warning — the
    phase runs until its natural end (or the time/turn guards), however
    many total tokens it burns. Accounting still records the totals."""
    script = [
        _out(1, input=10_000, output=10_000, cache_read=30_000,
             tool="bash", args={"cmd": "true"}),
        _out(2, input=10_000, output=10_000, cache_read=30_000,
             tool="bash", args={"cmd": "true"}),
        _out(3, output=100, text="all done", stop="stop"),
    ]
    result, model, _ = await _solve(
        script, monkeypatch=monkeypatch,
        validation=_artifact_validation(),
        total_token_budget=0,
        submit_budget_warning_tokens=1,
    )
    boundary = result.store.get("phase_boundaries")[0]

    # no budget terminal: the phase ran to its natural end
    assert boundary["terminal_reason"] == "completed"
    assert boundary["stop_reason"] == "no_tool_calls"
    assert len(model.generate_calls) == 3  # no grace turn requested
    warnings = [
        m for m in result.messages
        if isinstance(m, ChatMessageUser)
        and "submit-only grace turn" in m.content
    ]
    assert not warnings
    # metered totals still recorded (50_000 + 50_000 + 100 accepted)
    assert boundary["accepted_output_tokens"] == 100_100


# ---------------------------------------------------------------------------
# Oneshot parity
# ---------------------------------------------------------------------------


def test_oneshot_solver_carries_no_budget_knobs():
    """The cap governs the
    multistep run shape only: the oneshot scaffold keeps its legacy
    message/turn caps and exposes no token-budget knob."""
    params = inspect.signature(oneshot_solver).parameters
    for name in (
        "total_token_budget", "total_token_margin",
        "output_token_budget", "output_token_margin",
        "submit_budget_warning_tokens",
    ):
        assert name not in params
