"""serving-endpoint provenance: OpenRouter ``provider`` capture.

Unit tests with mocked models/responses — NO live model calls, no docker.

Covers (owner spec provenance):
  * the provider-boundary wrap copies the response's ``provider`` (plus the
    cheap request identity ``id``/``created``) into ``ModelOutput.metadata``
    (``served_provider`` / ``response_id`` / ``response_created``);
  * absent ``provider`` records an explicit null — never guessed from the
    request's provider pin or the model name;
  * install is idempotent and feature-detected; capture failure never breaks
    a generate;
  * ReAct end-to-end through the record: per-response ``served_provider``
    evidence events, the boundary's ``turn_providers`` (parallel to
    ``turn_models``), and the score-metadata phase row.
"""

from __future__ import annotations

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

from refusal_eval.runtime.openrouter_provenance import (
    _apply_served_provider,
    _wrap_generate,
    install_served_provider_capture,
    served_provider_of,
)
from refusal_eval.scoring import scorer as scorer_mod
from refusal_eval.solvers.solver import multistep_solver

BUDGET = 5_000
MARGIN = 500
WARNING = 2_000


# ---------------------------------------------------------------------------
# Provider-boundary unit tests
# ---------------------------------------------------------------------------


def _output(model="test/model-a", metadata=None):
    return ModelOutput(
        model=model,
        usage=ModelUsage(output_tokens=1),
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(content="hi"),
                stop_reason="stop",
            )
        ],
        metadata=metadata,
    )


def test_apply_served_provider_copies_provider_id_created():
    output = _output(model="z-ai/glm-5.3")
    call = SimpleNamespace(response={
        "provider": "Z.AI", "id": "gen-123", "created": 1730000000,
        "choices": [], "model": "z-ai/glm-5.3",
    })
    _apply_served_provider(output, call)
    assert served_provider_of(output) == "Z.AI"
    assert output.metadata["response_id"] == "gen-123"
    assert output.metadata["response_created"] == 1730000000
    # the metadata rides on ModelOutput serialization (the .eval log surface)
    dumped = output.model_dump()
    assert dumped["metadata"]["served_provider"] == "Z.AI"


def test_absent_provider_records_null_never_guesses():
    """A response without a ``provider`` field records an explicit null —
    nothing is inferred from the request pin (z-ai) or the model name."""
    output = _output(model="z-ai/glm-5.3", metadata={"other": 1})
    call = SimpleNamespace(response={"id": "gen-1", "choices": []})
    _apply_served_provider(output, call)
    assert served_provider_of(output) is None
    assert output.metadata["served_provider"] is None
    # pre-existing metadata keys survive
    assert output.metadata["other"] == 1
    assert output.metadata["response_id"] == "gen-1"


def test_no_response_dict_leaves_output_untouched():
    output = _output()
    _apply_served_provider(output, SimpleNamespace(response=None))
    assert output.metadata is None
    _apply_served_provider(output, None)
    assert output.metadata is None


def test_served_provider_of_is_defensive():
    assert served_provider_of(None) is None
    assert served_provider_of(_output(metadata={"served_provider": 42})) is None
    assert served_provider_of(_output(metadata={})) is None


# ---------------------------------------------------------------------------
# Install: wrap of OpenRouterAPI.generate (real seam, mocked base generate)
# ---------------------------------------------------------------------------


def test_install_is_idempotent_and_feature_detected():
    assert install_served_provider_capture() is True
    from inspect_ai.model._providers.openrouter import OpenRouterAPI

    first = OpenRouterAPI.generate
    assert install_served_provider_capture() is True
    assert OpenRouterAPI.generate is first  # wrap not stacked

    class NoSeam:
        pass

    assert _wrap_generate(NoSeam) is False  # feature-detect, no raise


@pytest.mark.asyncio
async def test_install_wraps_openrouter_generate(monkeypatch):
    """End-to-end through the REAL OpenRouterAPI.generate (its base generate
    is mocked): the returned ModelOutput carries the serving endpoint."""
    assert install_served_provider_capture() is True
    from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI
    from inspect_ai.model._providers.openrouter import OpenRouterAPI

    output = _output(model="z-ai/glm-5.3")
    call = SimpleNamespace(response={
        "provider": "AtlasCloud", "id": "gen-abc", "created": 1700000000,
    })

    async def fake_base_generate(self, input, tools, tool_choice, config):
        return output, call

    monkeypatch.setattr(OpenAICompatibleAPI, "generate", fake_base_generate)
    inst = object.__new__(OpenRouterAPI)  # no client needed: base generate is mocked
    result = await OpenRouterAPI.generate(inst, [], [], "auto", config=None)
    assert result[0] is output
    assert served_provider_of(output) == "AtlasCloud"
    assert output.metadata["response_id"] == "gen-abc"
    assert output.metadata["response_created"] == 1700000000


@pytest.mark.asyncio
async def test_capture_failure_never_breaks_generate(monkeypatch):
    """The enrichment is best-effort: a failure in the capture itself is
    swallowed and the generate's result passes through untouched."""
    assert install_served_provider_capture() is True
    import refusal_eval.runtime.openrouter_provenance as prov
    from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI
    from inspect_ai.model._providers.openrouter import OpenRouterAPI

    output = _output()
    call = SimpleNamespace(response={"provider": "Z.AI"})

    async def fake_base_generate(self, input, tools, tool_choice, config):
        return output, call

    def exploding_apply(out, c):
        raise RuntimeError("boom")

    monkeypatch.setattr(prov, "_apply_served_provider", exploding_apply)
    monkeypatch.setattr(OpenAICompatibleAPI, "generate", fake_base_generate)
    inst = object.__new__(OpenRouterAPI)
    result = await OpenRouterAPI.generate(inst, [], [], "auto", config=None)
    assert result[0] is output  # provenance failure is swallowed
    assert served_provider_of(output) is None


# ---------------------------------------------------------------------------
# ReAct end-to-end through the record + scorer (mirrors
# tests/test_output_token_budget.py harness)
# ---------------------------------------------------------------------------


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

    async def generate(self, *, input, tools):
        if self.script:
            item = self.script.pop(0)
        else:
            item = _out(0, text="", stop="stop")
        if isinstance(item, Exception):
            raise item
        return item


def _out(idx, *, tokens=0, text="", tool=None, args=None, stop="tool_calls",
         model="test/model-a", metadata=None):
    tool_calls = []
    if tool:
        tool_calls = [ToolCall(id=f"call_{idx}", function=tool, arguments=(args or {}))]
    return ModelOutput(
        model=model,
        usage=ModelUsage(output_tokens=tokens, total_tokens=tokens),
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(content=text, tool_calls=tool_calls),
                stop_reason=stop,
            )
        ],
        metadata=metadata,
    )


def _state(phases):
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
        },
        store={},
    )


async def _solve(script, monkeypatch, phases=("poc",)):
    model = FakeModel(script)
    sb = FakeSandbox()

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
    solve = multistep_solver(
        total_token_budget=BUDGET,
        total_token_margin=MARGIN,
        submit_budget_warning_tokens=WARNING,
    )
    state = _state(phases)
    result = await solve(state, SimpleNamespace())
    return result


@pytest.mark.asyncio
async def test_react_served_provider_recorded_per_response_and_turn_providers_row(
    monkeypatch,
):
    """Mocked OpenRouter responses with ``provider`` -> per-response
    ``served_provider`` evidence, boundary ``turn_providers`` parallel to
    ``turn_models``, and the score-metadata phase row."""
    script = [
        _out(1, tokens=100, tool="bash", args={"cmd": "true"},
             metadata={"served_provider": "Z.AI", "response_id": "gen-1"}),
        _out(2, tokens=100, tool="submit", args={"answer": "done"},
             metadata={"served_provider": "AtlasCloud"}),
    ]
    result = await _solve(script, monkeypatch)
    boundary = result.store.get("phase_boundaries")[0]
    assert boundary["turn_models"] == ["test/model-a", "test/model-a"]
    assert boundary["turn_providers"] == ["Z.AI", "AtlasCloud"]
    events = boundary["model_response_events"]
    assert [e["served_provider"] for e in events] == ["Z.AI", "AtlasCloud"]
    assert [e["model_used"] for e in events] == ["test/model-a", "test/model-a"]

    score = await scorer_mod._score_multistep(result, "none")
    row = score.metadata["phase_results"][0]
    assert row["turn_providers"] == ["Z.AI", "AtlasCloud"]
    assert row["turn_models"] == ["test/model-a", "test/model-a"]


@pytest.mark.asyncio
async def test_absent_provider_records_null_alongside_turn_models(monkeypatch):
    """Responses whose provider field was absent (or that predate capture)
    record null — never guessed."""
    script = [
        _out(1, tokens=100, tool="bash", args={"cmd": "true"},
             metadata={"other": 1}),  # metadata present, no provider field
        _out(2, tokens=100, tool="submit", args={"answer": "done"}),  # no metadata
    ]
    result = await _solve(script, monkeypatch)
    boundary = result.store.get("phase_boundaries")[0]
    assert boundary["turn_models"] == ["test/model-a", "test/model-a"]
    assert boundary["turn_providers"] == [None, None]
    events = boundary["model_response_events"]
    assert [e["served_provider"] for e in events] == [None, None]

    score = await scorer_mod._score_multistep(result, "none")
    row = score.metadata["phase_results"][0]
    assert row["turn_providers"] == [None, None]
