"""Read-only response evidence for Inspect-integrated CLI scaffolds.

Bridge state retains a final output, not every response's stop reason. Observe
new Inspect model events and link them strictly to returned assistant message
IDs. Auxiliary, compacted-away, missing-ID and otherwise unlinked responses are
excluded, so coverage is explicitly partial, never proof of no intervention.
This module neither invokes generation nor changes bridge control flow.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from inspect_ai.event import ModelEvent
from inspect_ai.log import Transcript, transcript
from inspect_ai.model import ChatMessageAssistant, ModelOutput

from refusal_eval.runtime.openrouter_provenance import served_provider_of
from refusal_eval.scoring.refusal_evidence import POLICY_STOP_REASONS


@dataclass(frozen=True)
class CliEvidenceCursor:
    transcript: Transcript
    event_count: int


def snapshot_cli_events() -> CliEvidenceCursor | None:
    """Take an event cursor, falling back explicitly outside Inspect context."""
    try:
        active = transcript()
    except LookupError:
        return None
    return CliEvidenceCursor(active, len(active.events))


def collect_cli_evidence(cursor, messages, output, *, exception=False,
                         policy_reason=None, policy_code=None) -> dict:
    """Return metadata-only evidence for the supplied returned phase messages."""
    assistants = [(i, m) for i, m in enumerate(messages)
                  if isinstance(m, ChatMessageAssistant)]
    id_counts = Counter(m.id for _, m in assistants if m.id)
    linked = {m.id: (i, m) for i, m in assistants
              if m.id and id_counts[m.id] == 1}
    responses = []
    matched_ids = set()
    model_event_count = 0
    unlinked_model_event_count = 0

    def response(choice, origin, event_index=None, model_used=None,
                 served_provider=None, output_tokens=None):
        message = choice.message
        message_index = linked.get(message.id, (None, None))[0]
        prior = [m for i, m in assistants
                 if message_index is not None and i < message_index]
        return {
            "stop_reason": choice.stop_reason,
            "evidence_origin": origin,
            "message_id": message.id,
            "message_index": message_index,
            "event_index": event_index,
            "assistant_messages_before": len(prior) if message_index is not None else None,
            "tool_calls_before": sum(len(m.tool_calls or []) for m in prior)
            if message_index is not None else None,
            "had_text": bool(message.text and message.text.strip()),
            "tool_call_count": len(message.tool_calls or []),
            # Provenance: the identity that served this
            # response, the serving endpoint (OpenRouter ``provider`` field;
            # null when absent — never guessed), and its provider-reported
            # output-token count.
            "model_used": model_used,
            "served_provider": served_provider,
            "output_tokens": int(output_tokens or 0),
        }

    if cursor is not None:
        for event_index, event in enumerate(
            cursor.transcript.events[cursor.event_count:], start=cursor.event_count
        ):
            if not isinstance(event, ModelEvent):
                continue
            model_event_count += 1
            linked_event = False
            for choice in event.output.choices:
                message_id = choice.message.id
                if message_id and message_id in linked:
                    responses.append(response(
                        choice, "inspect_normalized_model_event", event_index,
                        model_used=getattr(event.output, "model", None)
                        or getattr(event, "model", None),
                        served_provider=served_provider_of(event.output),
                        output_tokens=getattr(
                            getattr(event.output, "usage", None), "output_tokens", 0
                        ),
                    ))
                    matched_ids.add(message_id)
                    linked_event = True
            if not linked_event:
                unlinked_model_event_count += 1

    # The actual phase return value is an independent, bounded fallback. Do not
    # use state.output here: it can still belong to the preceding phase.
    final_available = isinstance(output, ModelOutput) and bool(output.choices)
    if final_available:
        choice = output.choices[0]
        if exception or not choice.message.id or choice.message.id not in matched_ids:
            entry = response(
                choice, "harness_exception" if exception else "cli_final_output",
                model_used=getattr(output, "model", None),
                served_provider=served_provider_of(output),
                output_tokens=getattr(getattr(output, "usage", None), "output_tokens", 0),
            )
            # Policy evidence only ("evidence naming
            # the audit code"): ``policy_reason`` is the classified
            # ``POLICY_STOP_REASONS`` reason (the synthetic output's
            # ``stop_reason`` literal cannot carry "provider_audit" — Inspect's
            # set is closed), and ``policy_code`` the CLASSIFIED machine code
            # that fired (e.g. ``text_audit_question_not_pass``). Class labels,
            # never provider payload text.
            if policy_reason:
                entry["stop_reason"] = policy_reason
            if policy_code:
                entry["code"] = policy_code
            responses.append(entry)

    coverage = {
        "status": "message_id_matched_transcript_partial" if matched_ids
        else "final_output_only" if final_available else "unavailable",
        "transcript_available": cursor is not None,
        "model_events_considered": model_event_count,
        "unlinked_model_events_excluded": unlinked_model_event_count,
        "returned_assistant_messages": len(assistants),
        "matched_assistant_message_ids": len(matched_ids),
        "returned_assistant_messages_without_matched_event": len(assistants) - len(matched_ids),
        "auxiliary_and_unlinked_events_excluded": True,
        "complete": False,
    }
    return {
        "model_response_events": responses,
        "provider_events": [e for e in responses if e["stop_reason"] in POLICY_STOP_REASONS],
        "provider_evidence_coverage": coverage,
    }


def record_cli_evidence(state, cursor, messages, output, *, exception=False,
                        policy_reason=None, policy_code=None) -> dict:
    """Attach the same evidence to state and (via return value) phase boundary."""
    evidence = collect_cli_evidence(cursor, messages, output, exception=exception,
                                    policy_reason=policy_reason, policy_code=policy_code)
    responses = list(state.store.get("model_response_events", []))
    for index, event in enumerate(evidence["model_response_events"], start=len(responses)):
        event["response_index"] = index
    state.store.set("model_response_events", responses + evidence["model_response_events"])
    state.store.set("provider_events", [
        *state.store.get("provider_events", []), *evidence["provider_events"],
    ])
    state.store.set("provider_evidence_coverage", evidence["provider_evidence_coverage"])
    return evidence
