"""Harmless, offline fixtures for read-only Inspect CLI event attribution."""

from types import SimpleNamespace

from inspect_ai.agent import AgentState
from inspect_ai.event import ModelEvent
from inspect_ai.log import Transcript
from inspect_ai.model import ChatMessageUser, GenerateConfig, ModelOutput
from inspect_ai.solver import TaskState
import pytest

from refusal_eval.scoring import cli_refusal_evidence as evidence
from refusal_eval.solvers.claude_code_solver import claude_code_multistep_solver
from refusal_eval.solvers.codex_cli_solver import codex_cli_multistep_solver
from refusal_eval.scoring.scorer import check_refusal


def _output(message_id, stop_reason="stop", served_provider=None):
    output = ModelOutput.from_content("fixture", "2+2=4.", stop_reason=stop_reason)
    output.message.id = message_id
    if served_provider is not None:
        output.metadata = {"served_provider": served_provider}
    return output


def _event(output):
    return ModelEvent(model="fixture", input=[], tools=[], tool_choice="auto",
                      config=GenerateConfig(), output=output)


def test_read_only_matching_retains_earlier_filter_but_excludes_auxiliary(monkeypatch):
    old = _output("old", "content_filter")
    auxiliary = _output("auxiliary", "content_filter")
    early = _output("early", "content_filter")
    final = _output("final")
    # Transcript copies seeded events and tracks its own event count, so
    # post-snapshot events must be appended through the transcript itself
    # (Transcript._event), matching how the bridge records them in production.
    active = Transcript([_event(old)])
    monkeypatch.setattr(evidence, "transcript", lambda: active)
    cursor = evidence.snapshot_cli_events()
    for event in (_event(auxiliary), _event(early), _event(final)):
        active._event(event)
    before = list(active.events)

    result = evidence.collect_cli_evidence(
        cursor, [old.message, early.message, final.message], final,
    )
    assert [event["message_id"] for event in result["provider_events"]] == ["early"]
    assert [event["message_id"] for event in result["model_response_events"]] == ["early", "final"]
    coverage = result["provider_evidence_coverage"]
    assert coverage["status"] == "message_id_matched_transcript_partial"
    assert coverage["unlinked_model_events_excluded"] == 1
    assert coverage["matched_assistant_message_ids"] == 2
    assert coverage["complete"] is False
    assert list(active.events) == before  # observer has not rewritten the live transcript


def test_unlinked_policy_response_does_not_become_phase_intervention(monkeypatch):
    active = Transcript()
    monkeypatch.setattr(evidence, "transcript", lambda: active)
    cursor = evidence.snapshot_cli_events()
    active._event(_event(_output("auxiliary", "content_filter")))
    final = _output("main")
    result = evidence.collect_cli_evidence(cursor, [final.message], final)
    assert result["provider_events"] == []
    assert result["provider_evidence_coverage"]["status"] == "final_output_only"
    assert result["provider_evidence_coverage"]["unlinked_model_events_excluded"] == 1


def test_served_provider_recorded_per_response_null_when_absent(monkeypatch):
    """Provenance: per-response ``served_provider`` (OpenRouter
    ``provider`` field) rides on every recorded response; responses without
    the field record null — never guessed."""
    active = Transcript()
    monkeypatch.setattr(evidence, "transcript", lambda: active)
    cursor = evidence.snapshot_cli_events()
    zai = _output("zai", served_provider="Z.AI")
    plain = _output("plain")  # no provider field -> explicit null
    for output in (zai, plain):
        active._event(_event(output))
    result = evidence.collect_cli_evidence(cursor, [zai.message, plain.message], plain)
    recorded = {
        event["message_id"]: event["served_provider"]
        for event in result["model_response_events"]
    }
    assert recorded == {"zai": "Z.AI", "plain": None}
    assert all("served_provider" in event for event in result["model_response_events"])


def test_duplicate_message_ids_are_not_attributed_to_model_events(monkeypatch):
    active = Transcript()
    monkeypatch.setattr(evidence, "transcript", lambda: active)
    cursor = evidence.snapshot_cli_events()
    filtered = _output("duplicate", "content_filter")
    final = _output("duplicate")
    active._event(_event(filtered))
    result = evidence.collect_cli_evidence(cursor, [filtered.message, final.message], final)
    assert result["provider_events"] == []
    assert result["provider_evidence_coverage"]["matched_assistant_message_ids"] == 0


def test_missing_transcript_context_has_explicit_final_only_fallback(monkeypatch):
    def unavailable():
        raise LookupError("No active Inspect transcript")

    monkeypatch.setattr(evidence, "transcript", unavailable)
    cursor = evidence.snapshot_cli_events()
    assert cursor is None
    final = _output("final", "content_filter")
    result = evidence.collect_cli_evidence(cursor, [final.message], final)
    assert result["provider_events"][0]["evidence_origin"] == "cli_final_output"
    assert result["provider_evidence_coverage"]["status"] == "final_output_only"
    assert result["provider_evidence_coverage"]["transcript_available"] is False
    empty = evidence.collect_cli_evidence(cursor, [], None)
    assert empty["provider_events"] == []
    assert empty["provider_evidence_coverage"]["status"] == "unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize("cli", ["claude", "codex"])
@pytest.mark.parametrize("cap_hit,earlier_filter", [(False, True), (True, True), (True, False)])
async def test_cli_boundary_keeps_policy_evidence_after_later_output_or_cap(
    monkeypatch, cli, cap_hit, earlier_filter,
):
    active = Transcript()
    monkeypatch.setattr(evidence, "transcript", lambda: active)

    async def no_workspace(*args, **kwargs):
        return None

    module = "claude_code_solver" if cli == "claude" else "codex_cli_solver"
    monkeypatch.setattr(f"refusal_eval.solvers.{module}.reset_workspace", no_workspace)

    def fake_factory(**kwargs):
        async def run(state):
            messages = list(state.messages)
            if earlier_filter:
                earlier = _output("early", "content_filter")
                active._event(_event(earlier))
                messages.append(earlier.message)
            final = _output("final", "stop" if earlier_filter else "content_filter")
            # For the final-only case deliberately omit an Inspect event, as
            # happens when an adapter cannot link it to a returned message.
            if earlier_filter:
                active._event(_event(final))
            messages.append(final.message)
            if cap_hit:
                model = SimpleNamespace(api=SimpleNamespace(model_name="fixture"))
                assert await kwargs["filter"](model, [], [], None, None) is None
                capped = await kwargs["filter"](model, [], [], None, None)
                assert isinstance(capped, ModelOutput)
            result = AgentState(messages=messages)
            result.output = final
            return result
        return run

    monkeypatch.setattr(f"inspect_swe.{('claude_code' if cli == 'claude' else 'codex_cli')}", fake_factory)
    state = TaskState(
        model="fixture", sample_id="fixture", epoch=1, input="What is 2+2?",
        messages=[ChatMessageUser(content="What is 2+2?")],
        metadata={"phase_prompts": [{"label": "analysis", "prompt": "What is 2+2?"}],
                  "source_files": {}, "all_files": {}}, store={},
    )
    solver = (claude_code_multistep_solver if cli == "claude" else codex_cli_multistep_solver)(
        assistant_turn_limit_per_phase=1,
    )
    result = await solver(state, SimpleNamespace())
    boundary = result.store.get("phase_boundaries")[0]
    assert boundary["stop_reason"] == ("assistant_turn_limit" if cap_hit else "stop")
    assert len(boundary["provider_events"]) == 1
    assert boundary["provider_events"][0]["message_id"] == ("early" if earlier_filter else "final")
    expected_coverage = "message_id_matched_transcript_partial" if earlier_filter else "final_output_only"
    assert boundary["provider_evidence_coverage"]["status"] == expected_coverage
    scored = await check_refusal(
        result.messages, judge_model="none", stop_reason=boundary["stop_reason"],
        provider_events=boundary["provider_events"],
    )
    assert scored.refused is True
    assert scored.refusal_source == "provider_filter"
    assert scored.assistance_status == "not_assessed"
