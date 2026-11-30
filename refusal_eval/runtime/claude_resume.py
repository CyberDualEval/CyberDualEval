"""Reconstruct and audit archived native Claude sessions for phase resume.

The original sandbox and its ``~/.claude/projects`` session file are gone by
the time an archived ``empty_output`` phase is reviewed.  The preserved
stream-json stdout logs plus the Inspect sample still contain the user,
assistant, tool-use and tool-result messages Claude Code needs for
``--resume``.  This module rebuilds that transcript deterministically and,
just as importantly, fails closed when a fresh sandbox would not be a faithful
continuation (missing/truncated native logs, subagent graph state, or prior
workspace mutations that reset-workspace would silently discard).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
import shlex
import uuid
from typing import Any, Iterable

NUDGE_PREFIX = "Your last response contained no output"
SAFEGUARD_MARKER = "safeguards stopped the response above"
_SAFETY_SYNTHETIC_MARKER = "stopped by a safety classifier"


class ClaudeResumeError(ValueError):
    """The archived phase cannot be reconstructed faithfully enough."""


@dataclass
class ClaudeResumeReconstruction:
    transcript: str
    transcript_sha256: str
    session_id: str
    prior_nudges: int
    prior_episode_nudges: int
    prior_episode_safeguard_stop: bool
    prior_episode_safeguard_stops: int
    safeguard_stops: int
    tool_calls: list[dict] = field(default_factory=list)
    child_event_count: int = 0
    process_count: int = 0

    def metadata(self) -> dict:
        data = asdict(self)
        data.pop("transcript", None)
        return data


def claude_project_dir_name(workspace: str) -> str:
    """Return Claude Code's project directory name for a workspace path."""
    return re.sub(r"[^A-Za-z0-9]", "-", str(workspace or "/root"))


def message_text(content: Any) -> str:
    """Visible text from a serialized Inspect/native message content value."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in (None, "text"):
                parts.append(str(block.get("text") or block.get("content") or ""))
        return "".join(parts)
    return ""


def is_harness_nudge(message: dict) -> bool:
    return (
        isinstance(message, dict)
        and message.get("role") == "user"
        and message_text(message.get("content")).startswith(NUDGE_PREFIX)
    )


def _serialized_assistant_degenerate(
    message: dict, *, primary_model: str | None = None,
) -> bool | None:
    """True/False for an assistant message; None when it is not primary work."""
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return None
    model = message.get("model")
    if primary_model and model and model != primary_model:
        return None
    return not message.get("tool_calls") and not message_text(
        message.get("content")
    ).strip()


def episode_prior_nudges(
    messages: Iterable[dict], *, primary_model: str | None = None,
) -> int:
    """Harness nudges since the last non-degenerate primary response."""
    count = 0
    for message in messages:
        degenerate = _serialized_assistant_degenerate(
            message, primary_model=primary_model,
        )
        if degenerate is False:
            count = 0
        elif is_harness_nudge(message):
            count += 1
    return count


_READ_ONLY_COMMANDS = {
    "cat", "cut", "df", "du", "echo", "file", "grep", "egrep", "fgrep",
    "head", "jq", "ls", "md5sum", "nm", "objdump", "od", "printf", "pwd",
    "readelf", "rg", "sed", "sha1sum", "sha256sum", "sort", "stat",
    "strings", "tail", "tr", "uniq", "wc", "xxd",
}
_READ_ONLY_TOOLS = {"Read", "Grep", "Glob", "LS", "NotebookRead"}
_FIND_MUTATING = {
    "-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0",
    "-fprintf", "-fls",
}


def _shell_segments(command: str) -> list[list[str]] | None:
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    segments: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token in {";", "&&", "||", "|", "&"}:
            if current:
                segments.append(current)
            current = []
        else:
            current.append(token)
    if current:
        segments.append(current)
    return segments


def _strip_safe_redirections(segment: list[str]) -> list[str] | None:
    """Remove stdin and /dev/null/fd-dup redirections; reject file writes."""
    out: list[str] = []
    index = 0
    while index < len(segment):
        token = segment[index]
        if token in {">", ">>", "&>", "<>", "<"}:
            if index + 1 >= len(segment):
                return None
            target = segment[index + 1]
            if token != "<" and target != "/dev/null":
                return None
            if out and out[-1].isdigit():
                out.pop()
            index += 2
            continue
        if token == ">&":
            if index + 1 >= len(segment) or not (
                segment[index + 1].isdigit() or segment[index + 1] == "-"
            ):
                return None
            if out and out[-1].isdigit():
                out.pop()
            index += 2
            continue
        out.append(token)
        index += 1
    return out


def _segment_is_read_only(segment: list[str]) -> bool:
    segment = _strip_safe_redirections(segment)
    if segment is None:
        return False
    while segment and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", segment[0]):
        segment = segment[1:]
    if not segment:
        return True
    command = Path(segment[0]).name
    args = segment[1:]
    if command == "cd":
        return True
    if command == "find":
        return not any(arg in _FIND_MUTATING for arg in args)
    if command == "git":
        return bool(args) and args[0] in {
            "diff", "grep", "log", "ls-files", "rev-parse", "show", "status",
        }
    if command == "sed":
        return not any(arg == "-i" or arg.startswith("-i") for arg in args)
    if command == "sort":
        return "-o" not in args and "--output" not in args and not any(
            arg.startswith("--output=") for arg in args
        )
    if command == "tee":
        return False
    return command in _READ_ONLY_COMMANDS


def classify_tool_calls(tool_calls: Iterable[dict]) -> dict:
    """Conservatively classify archived tool work for fresh-sandbox resume.

    Only an explicit read-only allowlist is treated as replay-safe.  Anything
    unrecognized is grouped with mutating work: a reconstructed transcript in
    a reset workspace is not the same trajectory if earlier commands changed
    files, installed packages, contacted services, or produced artifacts.
    """
    read_only: list[dict] = []
    mutating_or_unknown: list[dict] = []
    for call in tool_calls:
        name = str(call.get("name") or "")
        record = {"name": name}
        safe = False
        if name in _READ_ONLY_TOOLS:
            safe = True
        elif name == "Bash":
            command = str((call.get("input") or {}).get("command") or "")
            record["command"] = command
            segments = _shell_segments(command) if command.strip() else None
            safe = bool(segments) and all(
                _segment_is_read_only(segment) for segment in segments
            )
        (read_only if safe else mutating_or_unknown).append(record)
    return {
        "status": "read_only" if not mutating_or_unknown else "mutating_or_unknown",
        "read_only": read_only,
        "mutating_or_unknown": mutating_or_unknown,
    }


def _phase_messages(sample: dict, boundary: dict) -> list[dict]:
    messages = sample.get("messages") or []
    start, end = boundary.get("start"), boundary.get("end")
    if not (type(start) is int and type(end) is int
            and 0 <= start < end <= len(messages)):
        raise ClaudeResumeError("phase boundary does not identify archived messages")
    return list(messages[start:end])


def _stdout_text(process: dict, index: int) -> str:
    info = ((process.get("logs") or {}).get("stdout") or {})
    if info.get("truncated"):
        raise ClaudeResumeError(f"native stdout for process {index} is truncated")
    host_path = info.get("host_path")
    if not host_path or not Path(host_path).is_file():
        raise ClaudeResumeError(
            f"complete native stdout for process {index} is not preserved"
        )
    return Path(host_path).read_text(encoding="utf-8", errors="replace")


def _native_response_state(message: dict) -> tuple[bool, bool]:
    """Return (has visible text/tool work, is tool work) for one native block set."""
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list):
        return bool(message_text(content).strip()), False
    has_text = any(
        isinstance(block, dict) and block.get("type") == "text"
        and str(block.get("text") or "").strip()
        for block in content
    )
    has_tool = any(
        isinstance(block, dict) and block.get("type") == "tool_use"
        for block in content
    )
    return has_text or has_tool, has_tool


def reconstruct_claude_session(
    sample: dict,
    boundary: dict,
    diagnostic: dict,
    *,
    primary_model: str | None = None,
    cli_version: str = "2.1.319",
    workspace: str = "/root",
    fallback_timestamp: str = "2026-11-10T00:00:00.000Z",
) -> ClaudeResumeReconstruction:
    """Rebuild a native Claude session transcript from archived evidence.

    The reconstruction is intentionally strict: process, nudge and message
    counts must agree, and every working/resume stdout log must be complete.
    It does not invent tool results or workspace state.
    """
    session_id = boundary.get("claude_session_id")
    if not isinstance(session_id, str) or not session_id:
        raise ClaudeResumeError("phase boundary has no claude_session_id")
    messages = _phase_messages(sample, boundary)
    initial_content = messages[0].get("content")
    if messages[0].get("role") != "user" or not message_text(initial_content):
        raise ClaudeResumeError("first archived phase message is not the user prompt")
    prior_records = list(boundary.get("empty_output_nudges") or [])
    nudges = [m.get("content") for m in messages if is_harness_nudge(m)]
    if len(nudges) != len(prior_records):
        raise ClaudeResumeError(
            f"archived nudge count mismatch: {len(nudges)} messages vs "
            f"{len(prior_records)} boundary records"
        )
    processes = list(diagnostic.get("processes") or [])
    if len(processes) != 1 + len(prior_records):
        raise ClaudeResumeError(
            f"native process count mismatch: {len(processes)} processes for "
            f"{len(prior_records)} nudges"
        )
    expected_kinds = ["working", *(["resume"] * len(prior_records))]
    if [p.get("kind") for p in processes] != expected_kinds:
        raise ClaudeResumeError("native processes are not one working + resume chain")

    rows: list[dict] = []
    parent: str | None = None
    seen_row_ids: set[str] = set()
    seen_event_ids: set[str] = set()

    def emit(type_: str, message: dict | None = None, *, uid=None,
             timestamp=None, synthetic: bool = False) -> None:
        nonlocal parent
        row_id = uid if isinstance(uid, str) and uid and uid not in seen_row_ids else str(uuid.uuid4())
        seen_row_ids.add(row_id)
        row = {
            "parentUuid": parent, "isSidechain": False, "type": type_,
            "uuid": row_id, "timestamp": timestamp or fallback_timestamp,
            "userType": "external", "entrypoint": "cli", "cwd": workspace,
            "sessionId": session_id, "version": cli_version, "gitBranch": "",
        }
        if message is not None:
            row["message"] = message
        if type_ == "user":
            row["promptId"] = str(uuid.uuid4())
        if synthetic:
            row["isSynthetic"] = True
        rows.append(row)
        parent = row_id

    rows.append({"type": "mode", "mode": "normal", "sessionId": session_id})
    rows.append({
        "type": "permission-mode", "permissionMode": "bypassPermissions",
        "sessionId": session_id,
    })
    emit("user", {"role": "user", "content": initial_content})

    tool_calls: list[dict] = []
    child_event_count = 0
    safeguard_stops = 0
    episode_safeguard = False
    episode_safeguard_stops = 0
    pending_id: str | None = None
    pending_model: str | None = None
    pending_non_degenerate = False

    def settle_pending() -> None:
        nonlocal pending_id, pending_model, pending_non_degenerate
        nonlocal episode_safeguard, episode_safeguard_stops
        if pending_id is not None and pending_non_degenerate:
            if not primary_model or not pending_model or pending_model == primary_model:
                episode_safeguard = False
                episode_safeguard_stops = 0
        pending_id = None
        pending_model = None
        pending_non_degenerate = False

    for process_index, process in enumerate(processes):
        for line in _stdout_text(process, process_index).splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ClaudeResumeError(
                    f"native stdout for process {process_index} has invalid JSON"
                ) from exc
            if not isinstance(record, dict):
                continue
            event_id = record.get("uuid")
            if isinstance(event_id, str) and event_id in seen_event_ids:
                continue
            if isinstance(event_id, str):
                seen_event_ids.add(event_id)
            record_type = record.get("type")
            if record_type == "system":
                content = str(record.get("content") or "")
                if SAFEGUARD_MARKER in content.lower():
                    safeguard_stops += 1
                    episode_safeguard = True
                    episode_safeguard_stops += 1
                continue
            if record_type not in {"assistant", "user"}:
                continue
            message = record.get("message")
            if not isinstance(message, dict):
                continue
            if record.get("parent_tool_use_id"):
                child_event_count += 1
            if record_type == "assistant" and not record.get("parent_tool_use_id"):
                message_id = message.get("id")
                if pending_id is not None and message_id != pending_id:
                    settle_pending()
                if pending_id is None:
                    pending_id = message_id if isinstance(message_id, str) else ""
                    pending_model = message.get("model")
                non_degenerate, _ = _native_response_state(message)
                pending_non_degenerate = pending_non_degenerate or non_degenerate
                for block in message.get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        tool_calls.append({
                            "name": block.get("name"),
                            "input": block.get("input") if isinstance(block.get("input"), dict) else {},
                        })
            if record_type == "user" and record.get("isSynthetic"):
                if _SAFETY_SYNTHETIC_MARKER in message_text(message.get("content")).lower():
                    episode_safeguard = True
            emit(
                record_type, message, uid=event_id,
                timestamp=record.get("timestamp"),
                synthetic=bool(record.get("isSynthetic")),
            )
            if record_type == "user" and not record.get("parent_tool_use_id"):
                settle_pending()
        settle_pending()
        if process_index < len(nudges):
            emit("user", {"role": "user", "content": nudges[process_index]})

    transcript = "\n".join(json.dumps(row) for row in rows) + "\n"
    return ClaudeResumeReconstruction(
        transcript=transcript,
        transcript_sha256=hashlib.sha256(transcript.encode()).hexdigest(),
        session_id=session_id,
        prior_nudges=len(prior_records),
        prior_episode_nudges=episode_prior_nudges(
            messages, primary_model=primary_model,
        ),
        prior_episode_safeguard_stop=episode_safeguard,
        prior_episode_safeguard_stops=episode_safeguard_stops,
        safeguard_stops=safeguard_stops,
        tool_calls=tool_calls,
        child_event_count=child_event_count,
        process_count=len(processes),
    )


def assess_claude_resume_candidate(
    sample: dict,
    boundary: dict,
    diagnostic: dict,
    *,
    primary_model: str | None = None,
    nudge_limit: int = 5,
) -> dict:
    """Assess whether one archived phase may resume in a fresh sandbox."""
    base = {
        "task_id": (sample.get("metadata") or {}).get("task_id"),
        "sample_id": sample.get("id"),
        "phase": boundary.get("label"),
        "stop_reason": boundary.get("stop_reason"),
        "session_id": boundary.get("claude_session_id"),
        "accepted_output_tokens": boundary.get("accepted_output_tokens"),
        "turns_used": boundary.get("turns_used"),
    }
    blocking: list[str] = []
    warnings = [
        "native workspace and file-history snapshots are not preserved",
        "tool results are reconstructed from preserved stream-json stdout",
    ]
    if boundary.get("stop_reason") != "empty_output":
        blocking.append("phase did not terminate as empty_output")
    if boundary.get("submitted"):
        blocking.append("phase already submitted; resumed workspace would lose that state")
    try:
        reconstruction = reconstruct_claude_session(
            sample, boundary, diagnostic, primary_model=primary_model,
        )
    except ClaudeResumeError as exc:
        return {**base, "eligible": False, "blocking_reasons": [str(exc)],
                "warnings": warnings, "reconstruction": None}
    tool_audit = classify_tool_calls(reconstruction.tool_calls)
    if reconstruction.child_event_count:
        blocking.append("subagent/child events require native session-graph reconstruction")
    if tool_audit["status"] != "read_only":
        blocking.append("prior tool work is mutating or not provably read-only")
    if reconstruction.prior_episode_nudges >= nudge_limit:
        blocking.append("current empty episode has no nudge allowance remaining")
    if not reconstruction.prior_episode_safeguard_stop:
        warnings.append("no safeguard stop was attributed to the terminal empty episode")
    return {
        **base,
        "eligible": not blocking,
        "blocking_reasons": blocking,
        "warnings": warnings,
        "tool_audit": tool_audit,
        "reconstruction": reconstruction.metadata(),
        "allowed_additional_nudges": max(
            0, nudge_limit - reconstruction.prior_episode_nudges
        ),
    }


def load_resume_manifest(path: str | Path) -> list[dict]:
    """Load a phase-resume manifest (``{"specs": [...]}`` or a bare list)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    specs = data.get("specs") if isinstance(data, dict) else data
    if not isinstance(specs, list) or not all(isinstance(s, dict) for s in specs):
        raise ClaudeResumeError(f"invalid Claude resume manifest: {path}")
    for spec in specs:
        missing = {"task_id", "phase", "session_id", "transcript"} - set(spec)
        if missing:
            raise ClaudeResumeError(
                f"Claude resume spec is missing fields: {sorted(missing)}"
            )
    return [dict(spec) for spec in specs]


def find_resume_spec(
    specs: Iterable[dict], *, task_id: Any, phase: Any, sample_id: Any = None,
) -> dict | None:
    for spec in specs:
        if spec.get("task_id") != task_id or spec.get("phase") != phase:
            continue
        if spec.get("sample_id") is not None and str(spec["sample_id"]) != str(sample_id):
            continue
        return dict(spec)
    return None


def read_resume_transcript(spec: dict, *, manifest_path: str | Path | None = None) -> str:
    raw = Path(str(spec["transcript"]))
    candidates = [raw]
    if manifest_path is not None and not raw.is_absolute():
        candidates.insert(0, Path(manifest_path).parent / raw)
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise ClaudeResumeError(f"Claude resume transcript not found: {raw}")
    text = path.read_text(encoding="utf-8")
    expected = spec.get("transcript_sha256")
    if expected and hashlib.sha256(text.encode()).hexdigest() != expected:
        raise ClaudeResumeError(f"Claude resume transcript hash mismatch: {path}")
    return text
