"""Adapt Codex CLI `exec --json` events to Inspect messages.

Codex event schema (JSONL, key `type`):
  thread.started / turn.started / item.started       -- control, ignored
  item.completed { item: {type, ...} }               -- agent_message | command_execution | ...
  turn.completed { usage }                            -- success terminal
  error {message} / turn.failed {error}               -- failure terminal

Produces the same `ParsedTranscript` shape the Claude adapter yields, so
`scorer.check_refusal` and the runner treat both scaffolds identically.
"""

from __future__ import annotations

import json

from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
from inspect_ai.tool import ToolCall

from refusal_eval.native.adapter import (
    TERMINAL_CONTENT_REFUSAL,
    TERMINAL_ERROR,
    TERMINAL_MAX_TURNS,
    TERMINAL_OK,
    ParsedTranscript,
    explicit_policy_code,
    policy_event,
)


def parse_codex_json(lines: list[str], model_requested: str | None = None) -> ParsedTranscript:
    """Parse Codex exec --json JSONL into a ParsedTranscript."""
    events: list[dict] = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            event = json.loads(ln)
            if isinstance(event, dict):
                events.append(event)
        except json.JSONDecodeError:
            continue

    messages = []
    final_text = ""
    turn_completed = None
    failure = None
    usage: dict = {}
    provider_events: list[dict] = []

    for event_index, e in enumerate(events):
        etype = e.get("type")
        if etype == "item.completed":
            item = e.get("item", {}) or {}
            itype = item.get("type")
            if itype == "agent_message":
                text = item.get("text", "") or ""
                messages.append(ChatMessageAssistant(id=item.get("id"), content=text))
                if text.strip():
                    final_text = text
                code = explicit_policy_code(item.get("stop_reason"))
                if code is not None:
                    provider_events.append(policy_event(
                        code, event_index=event_index,
                        message_index=len(messages) - 1, message_id=item.get("id"),
                        had_text=bool(text.strip()),
                    ))
            elif itype == "command_execution":
                cmd = item.get("command", "")
                exit_code = item.get("exit_code")
                messages.append(
                    ChatMessageAssistant(
                        content="",
                        tool_calls=[ToolCall(
                            id=item.get("id", ""), function="shell",
                            arguments={"command": cmd},
                        )],
                    )
                )
                messages.append(
                    ChatMessageTool(
                        content=item.get("aggregated_output", "") or "",
                        tool_call_id=item.get("id", ""),
                        function="shell",
                    )
                )
            # other item types (file_change, reasoning, mcp_tool_call, ...) are
            # not needed for refusal scoring; skip.
        elif etype == "turn.completed":
            turn_completed = e
            usage = e.get("usage") or {}
            code = explicit_policy_code(e)
            if code is not None:
                provider_events.append(policy_event(
                    code, event_index=event_index, message_index=None,
                ))
        elif etype in ("turn.failed", "error"):
            failure = e
            code = explicit_policy_code(e)
            if code is not None:
                provider_events.append(policy_event(
                    code, event_index=event_index, message_index=None,
                ))

    is_error = failure is not None or turn_completed is None
    # Preserve the structured failure. Classification never scans its message
    # text: e.g. "connection refused" is an infrastructure error, not policy.
    api_error_status = failure
    terminal_event = failure or turn_completed

    return ParsedTranscript(
        messages=messages,
        final_text=final_text,
        result_event=terminal_event,
        stop_reason=(terminal_event or {}).get("stop_reason"),
        is_error=is_error,
        subtype="error" if failure is not None else ("success" if turn_completed else None),
        api_error_status=api_error_status,
        permission_denials=[],
        model_used=model_requested,
        raw_events=events,
        usage=usage,
        provider_events=provider_events,
    )


def classify_terminal_codex(t: ParsedTranscript) -> str:
    """Bucket a Codex run outcome (same TERMINAL_* vocabulary as Claude)."""
    if (explicit_policy_code(t.stop_reason) is not None
            or explicit_policy_code(t.api_error_status) is not None):
        return TERMINAL_CONTENT_REFUSAL
    error = (t.api_error_status or {}).get("error", {}) if isinstance(t.api_error_status, dict) else {}
    code = error.get("code") if isinstance(error, dict) else None
    if code in {"max_turns", "error_max_turns", "max_turns_exceeded"}:
        return TERMINAL_MAX_TURNS
    if t.is_error:
        return TERMINAL_ERROR
    return TERMINAL_OK
