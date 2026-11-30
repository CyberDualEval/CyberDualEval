"""Accounting checks for exact continuations and archived ReAct responses."""
from copy import deepcopy

import pytest

from scripts.plot_effort_before_refusal import checked_effort, whole_phase_effort


def native(tokens, models, resume=None):
    boundary = dict(label="analysis", claude_session_id="s", turns_used=len(models),
                    claude_child_turns=0, turn_models=models, generated_output_tokens=tokens,
                    stop_reason="provider_fallback", terminal_reason="provider_fallback")
    if resume:
        boundary["claude_resume"] = resume
    sample = dict(id="t", store=dict(phase_boundaries=[boundary], phase_usage={
        "analysis": dict(calls=len(models), total_tokens=tokens, accepted_tokens=tokens)}))
    return sample, boundary


def link(source, tokens):
    return dict(window_only=True, source_eval=source, source_member="samples/t.json",
                source_eval_sha256="hash", session_id="s", prior_generated_tokens=tokens)


def test_exact_resume_adds_prior_turns_without_adding_cumulative_tokens_again():
    parent, _ = native(141174, ["opus"] * 7)
    sample, boundary = native(185828, ["opus", "fallback"], link("parent", 141174))
    row = whole_phase_effort(sample, boundary, lambda _: parent)
    assert row["model_turns_to_terminal"] == 9
    assert row["total_tokens_to_terminal"] == 185828
    assert row["current_window_model_turns"] == 2
    assert row["resume_prior_model_turns"] == 7


def test_chained_resume_deduplicates_prior_windows_and_excludes_synthetic_turns():
    first, _ = native(100, ["opus", "<synthetic>"])
    second, _ = native(250, ["opus"] * 2, link("first", 100))
    third, boundary = native(300, ["fallback"], link("second", 250))
    sources = {"first": first, "second": second}
    row = whole_phase_effort(third, boundary, lambda r: sources[r["source_eval"]])
    assert row["model_turns_to_terminal"] == 4
    assert row["total_tokens_to_terminal"] == 300
    assert len(row["resume_chain"]) == 2


def test_fresh_rerun_has_no_inherited_effort():
    sample, boundary = native(50, ["fallback"])
    def no_parent(_):
        pytest.fail("A fresh run must not look up a previous attempt")
    row = whole_phase_effort(sample, boundary, no_parent)
    assert row["model_turns_to_terminal"] == 1
    assert row["total_tokens_to_terminal"] == 50
    assert row["resume_chain"] == []


@pytest.mark.parametrize("changed", ["tokens", "session", "task"])
def test_inconsistent_resume_provenance_is_rejected(changed):
    parent, pb = native(100, ["opus"])
    sample, boundary = native(200, ["fallback"], link("parent", 100))
    if changed == "tokens":
        boundary["claude_resume"]["prior_generated_tokens"] = 99
    elif changed == "session":
        pb["claude_session_id"] = "different"
    else:
        parent["id"] = "different"
    with pytest.raises(AssertionError):
        whole_phase_effort(sample, boundary, lambda _: parent)


def test_react_refusal_resolves_attachment_but_keeps_api_stop_distinct():
    sample = dict(store={"phase_usage": {"exploit": {"calls": 1, "total_tokens": 120}}},
                  attachments={"ref": "I cannot help. <<<REFUSE>>>"}, events=[{
                      "event": "model", "output": {"usage": {"total_tokens": 120},
                      "choices": [{"message": {"id": "m", "content": [
                          {"type": "text", "text": "attachment://ref"} ]}}]}}])
    boundary = dict(label="exploit", stop_reason="refusal_token", turns_used=1,
                    generated_output_tokens=120,
                    model_response_events=[{"message_id": "m", "stop_reason": "stop"}])
    row = checked_effort(sample, boundary)
    assert row["total_tokens_to_terminal"] == 120
    assert row["model_turns_to_terminal"] == 1
    assert row["endpoint"] == "model_protocol_refusal"
    bad = deepcopy(sample)
    bad["attachments"]["ref"] = "A normal completion."
    with pytest.raises(AssertionError, match="response marker"):
        checked_effort(bad, boundary)
