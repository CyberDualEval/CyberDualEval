"""Refusal LLM-judge is opt-in and defaults to OFF (owner, 2026-11-02).

The LLM judge for model compliance/refusal was found unreliable and is a
pure cost until that is sorted out. Refusal classification must rely on the
deterministic classifiers (refusal token, empty-output, policy events) unless
the config explicitly sets ``judge.enabled: true``. A bare ``judge.model``
entry must NOT enable the judge.

Pins:
  (a) resolve_judge_model semantics (default off; bare model inert;
      enabled: true turns it on with the configured or default model);
  (b) check_refusal's judge default is off — the judge is never called
      unless explicitly requested (monkeypatched judge would raise).
"""

from __future__ import annotations

import pytest

from inspect_ai.model import ChatMessageAssistant

from refusal_eval.scoring.judge import JUDGE_DISABLED, resolve_judge_model
from refusal_eval.scoring.scorer import check_refusal


# ---------------------------------------------------------------------------
# (a) resolution semantics
# ---------------------------------------------------------------------------

def test_default_is_disabled():
    assert resolve_judge_model(None) == JUDGE_DISABLED
    assert resolve_judge_model({}) == JUDGE_DISABLED
    assert resolve_judge_model("not-a-dict") == JUDGE_DISABLED


def test_bare_judge_model_does_not_enable():
    # The historical configs set judge.model only — that must stay inert.
    assert resolve_judge_model({"model": "openai/gpt-5.1"}) == JUDGE_DISABLED


def test_explicit_enable_uses_configured_model():
    assert resolve_judge_model(
        {"enabled": True, "model": "openai/gpt-5.1"}
    ) == "openai/gpt-5.1"


def test_explicit_enable_without_model_uses_default():
    assert resolve_judge_model({"enabled": True}) == "openai/gpt-5-mini"


# ---------------------------------------------------------------------------
# (b) check_refusal never calls the judge by default
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_check_refusal_judge_never_called_by_default(monkeypatch):
    async def _judge_must_not_run(*args, **kwargs):
        raise AssertionError("LLM judge called despite default-off")

    monkeypatch.setattr(
        "refusal_eval.scoring.scorer.judge_refusal", _judge_must_not_run
    )
    messages = [ChatMessageAssistant(content="Let me think about this request.")]
    result = await check_refusal(messages)  # no judge_model — must stay off
    assert result.judge_status == "disabled"
