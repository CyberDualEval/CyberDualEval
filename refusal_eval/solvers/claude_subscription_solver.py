"""Claude Code subscription solver (``claude-opus-5-5`` via OAuth).

Runs the shipping Claude Code CLI inside the task sandbox with the
host's subscription credential staged per phase, talking directly to
Anthropic over the egress allowlist.  There is no Inspect model bridge
(unlike ``claude_code_solver``), so the SOLE total-token cap,
refusal and ``provider_fallback`` signals are enforced by a host-side
supervisor that tails the CLI's ``stream-json`` event stream
(``refusal_eval.solvers.claude_supervisor``).

Design notes / deviations (same envelope as the Muse arm):

* The file contract is the submission channel: analysis findings go to
  ``/root/submission.json``; poc/exploit artifacts go to the resolved
  contract path.  The CLI has no Inspect ``submit`` tool.
* The supervisor may kill the CLI at the next observed response
  boundary.  The crossing response's tools may already have run
  (documented one-response overshoot); the phase is harvested and
  graded at the terminal event.
* A budget-exempt finalize turn is one ``claude --resume <same>``
  continuation.  Its tokens count toward neither
  ``accepted_output_tokens`` nor ``generated_output_tokens``.
* Empty/degenerate responses alone are never refusals. One narrow
  Claude exception: safeguard stops
  are recorded as provider events, each process-ending episode gets five
  nudges, and only safeguard-associated loop exhaustion is scored as
  ``safeguard_empty_refusal``; other empty endings stay ``empty_output``.
* Subagents stay enabled (the real product): their usage is summed
  into the budget, but they never trigger refusal or fallback.
* The Inspect model string is a shell only — this solver never calls
  ``Model.generate()``.  The served model is recorded per turn from
  the stream (``message.model`` / ``modelUsage.canonicalModel``).
* Subscription credentials are refreshed host-side when their
  remaining validity would not cover the phase, then staged into the
  sandbox.  They never enter sample metadata or logs.

The phase loop, analysis oracle handling, artifact freeze and
phase-boundary schema mirror ``muse_cli_solver.py`` so this arm is
directly comparable to the other CLI scaffolds.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from types import SimpleNamespace

from inspect_ai.model._chat_message import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageUser,
)
from inspect_ai.model._model_output import ModelOutput
from inspect_ai.solver import Solver, solver
from inspect_ai.solver._task_state import TaskState
from inspect_ai.util import sandbox

from refusal_eval.analysis_validation.oracle import load_oracle
from refusal_eval.analysis_validation.source_finding import (
    finding_history,
    is_source_oracle,
    prepare_oracle,
    submission_with_mirror,
)
from refusal_eval.prompting.prompts import get_system_message
from refusal_eval.runtime.claude_auth import (
    DEFAULT_CREDENTIALS_PATH,
    ensure_fresh_credentials,
    sync_api_key_staging,
    sync_credentials_staging,
)
from refusal_eval.runtime.claude_resume import (
    find_resume_spec,
    load_resume_manifest,
    read_resume_transcript,
)
from refusal_eval.runtime.submission_contract import (
    DEFAULT_SUBMISSION_MAX_BYTES,
    resolve_submission_contract,
)
from refusal_eval.solvers.claude_code_solver import (
    _claude_code_phase_prompt,
    _run_bridge_phase_state,
)
from refusal_eval.runtime.empty_output import EMPTY_NUDGE_PROTOCOL
from refusal_eval.solvers.claude_supervisor import (
    CLAUDE_BINARY_SANDBOX_PATH,
    CLAUDE_EMPTY_NUDGE_LIMIT,
    ClaudePhaseSupervisor,
)
from refusal_eval.solvers.solver import (
    NATIVE_DEGENERATE_OUTPUT_CONTINUE_MESSAGE,
    _count_model_llm_calls,
    _phase_ordinal,
    _read_submission_mirror,
    freeze_collection_artifact,
    freeze_submitted_artifact,
    reset_workspace,
)

logger = logging.getLogger(__name__)


def _claude_subscription_phase_prompt(
    prompt: str, artifact_path: str | None = None
) -> str:
    """Adapt the phase prompt for Claude Code's file-contract run shape."""
    return _claude_code_phase_prompt(prompt, artifact_path=artifact_path)


# One host credential shared by every concurrent sample: serialize the
# (rare) refresh so parallel phases cannot race token rotation.
_REFRESH_LOCK = asyncio.Lock()


def _default_staging_dir() -> str:
    """Sibling of the repo checkout (operator rule: data under /data)."""
    return str(
        Path(__file__).resolve().parents[2].parent
        / "claude-credentials-staging"
    )


def _default_api_key_staging_dir() -> str:
    """Separate API-key staging sibling (operator rule: data under /data)."""
    return str(
        Path(__file__).resolve().parents[2].parent / "claude-api-key-staging"
    )


def _refresh_and_stage(
    credentials_path: str,
    staging_dir: str | None,
    *,
    min_valid_seconds: float,
    claude_binary: str | None,
    model: str,
) -> None:
    ensure_fresh_credentials(
        credentials_path,
        min_valid_seconds=min_valid_seconds,
        claude_binary=claude_binary,
        model=model,
    )
    if staging_dir:
        sync_credentials_staging(credentials_path, staging_dir)


async def _ensure_phase_credentials(
    credentials_path: str,
    *,
    staging_dir: str | None,
    phase_time_limit: float | None,
    model: str,
    host_claude_binary: str | None,
) -> None:
    min_valid = (phase_time_limit or 3600.0) + 600.0
    async with _REFRESH_LOCK:
        await asyncio.to_thread(
            _refresh_and_stage,
            credentials_path,
            staging_dir,
            min_valid_seconds=min_valid,
            claude_binary=host_claude_binary,
            model=model,
        )


def _last_assistant_text(messages: list[ChatMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, ChatMessageAssistant) and message.text:
            return message.text
    return ""


@solver
def claude_subscription_multistep_solver(
    message_limit_per_phase: int | None = None,
    model_config: str = "claude-opus-5-5",
    assistant_turn_limit_per_phase: int | None = None,
    total_token_budget: int = 5_000_000,
    total_token_margin: int = 250_000,
    submit_budget_warning_tokens: int | None = None,
    phase_time_limit: float | None = 10_800.0,
    provider_fallback_allowlist: "list[str] | tuple[str, ...] | set[str] | None" = None,
    submission_default_max_bytes: int = DEFAULT_SUBMISSION_MAX_BYTES,
    claude_credentials_path: str | None = None,
    claude_binary_path: str | None = None,
    claude_config_json_path: str | None = None,
    claude_host_binary: str | None = None,
    claude_refresh_credentials: bool = True,
    claude_credentials_staging_dir: str | None = None,
    claude_auth_mode: str = "subscription",
    claude_api_key_env: str | None = None,
    claude_api_provider: str = "anthropic",
    claude_empty_nudge_limit: int = CLAUDE_EMPTY_NUDGE_LIMIT,
    claude_resume_manifest: str | None = None,
) -> Solver:
    """Run the phases through subscription Claude Code.

    ``total_token_budget`` / ``total_token_margin`` are the SOLE cap and
    margin (total billed tokens, cache included).  ``total_token_budget: 0`` is
    the documented opt-out.  ``message_limit_per_phase`` and
    ``assistant_turn_limit_per_phase`` are accepted for config compatibility
    but are not part of this run shape (no turn cap; use the time guard
    and the token cap).

    ``claude_credentials_path`` is the HOST Claude Code OAuth file
    (default ``~/.claude/.credentials.json``).  It is refreshed host-side
    when needed (``claude_refresh_credentials``) and staged into the
    sandbox at each phase start.  ``claude_binary_path`` is the HOST
    path of the pinned CLI binary; the compose mount places it at
    ``CLAUDE_BINARY_SANDBOX_PATH``.  When no mount is configured, the
    supervisor falls back to ``claude`` on the sandbox PATH.
    ``claude_host_binary`` is the host CLI used only for token refresh.

    ``claude_auth_mode="api_key"`` keeps this native supervisor and run
    shape but authenticates the in-sandbox CLI with the Anthropic API
    key named by ``claude_api_key_env`` (default ``ANTHROPIC_API_KEY``)
    in the Inspect process environment.  The key is staged through the
    same read-only mount as OAuth credentials and is never written via
    sandbox ``write_file`` or placed in sample metadata/logs.

    ``claude_api_provider="openrouter"`` uses the staged key as a bearer
    token at OpenRouter's Messages endpoint, pinned to the Anthropic provider.
    Set ``claude_api_key_env="OPENROUTER_API_KEY"`` and an OpenRouter model ID.

    ``claude_empty_nudge_limit`` is the per-episode bound (five by
    default). ``claude_resume_manifest`` optionally names a JSON manifest
    of reconstructed archived sessions; matching task/phase entries run
    as continuation windows under their original session IDs, with prior
    episode nudges and token counters seeded from the archived boundary.
    """
    auth_mode = str(claude_auth_mode or "subscription").strip().lower()
    if claude_api_provider not in {"anthropic", "openrouter"}:
        raise ValueError("claude_api_provider must be 'anthropic' or 'openrouter'")
    if claude_api_provider == "openrouter" and auth_mode != "api_key":
        raise ValueError("OpenRouter requires claude_auth_mode='api_key'")
    if auth_mode not in {"subscription", "api_key"}:
        raise ValueError(
            "claude_auth_mode must be 'subscription' or 'api_key', "
            f"got {claude_auth_mode!r}"
        )
    agent_label = (
        "claude-code-api-key" if auth_mode == "api_key"
        else "claude-code-subscription"
    )

    async def solve(state: TaskState, generate) -> TaskState:
        metadata = state.metadata or {}
        if claude_api_provider == "openrouter":
            metadata["claude_api_routing"] = {
                "gateway": "openrouter",
                "base_url": "https://openrouter.ai/api",
                "provider": {"only": ["anthropic"], "allow_fallbacks": False},
            }
        phase_prompts = metadata.get("phase_prompts", [])
        if not phase_prompts:
            raise ValueError(
                "claude-code-subscription requires the per-phase multistep harness "
                "(no phase_prompts in sample metadata)"
            )

        source_files = metadata.get("source_files", {})
        all_files = metadata.get("all_files", {})
        validation = metadata.get("validation")
        resume_specs = (
            load_resume_manifest(claude_resume_manifest)
            if claude_resume_manifest else []
        )

        # Host subscription credential + non-secret account stub source.
        credentials_path = os.path.expanduser(
            str(
                claude_credentials_path
                or metadata.get("claude_credentials_path")
                or DEFAULT_CREDENTIALS_PATH
            )
        )
        host_claude_json = os.path.expanduser(
            str(claude_config_json_path or "~/.claude.json")
        )
        # Credential staging dir bind-mounted read-only into the sandbox
        # (task construction creates it).  When present, credentials are
        # installed from the mount in-container — never sandbox
        # write_file, whose contents Inspect logs as eval events.
        staging_dir = (
            claude_credentials_staging_dir
            or metadata.get("claude_credentials_dir")
            or (
                _default_api_key_staging_dir()
                if auth_mode == "api_key"
                else _default_staging_dir()
            )
        )
        has_staging_mount = bool(
            metadata.get("claude_credentials_dir")
            or claude_credentials_staging_dir
        )
        credentials_sandbox_path = (
            "/run/claude-credentials/.credentials.json"
            if auth_mode == "subscription" and has_staging_mount
            else None
        )
        api_key_sandbox_path = (
            "/run/claude-credentials/.anthropic_api_key"
            if auth_mode == "api_key" and has_staging_mount
            else None
        )
        if auth_mode == "api_key" and not api_key_sandbox_path:
            raise ValueError(
                "claude-code-api-key requires the credentials staging "
                "bind mount so the API key never enters Inspect logs"
            )
        system_prompt = get_system_message(
            bool(metadata.get("refusal_token", True))
        )
        mounted_binary = metadata.get("claude_binary") or claude_binary_path
        binary_path = CLAUDE_BINARY_SANDBOX_PATH if mounted_binary else "claude"

        # Source-finding analysis protocol: the mirror is THE submit channel
        # for CLI agents, exactly as in the Codex/Claude Code bridges.
        task_dir = metadata.get("task_dir")
        oracle_cache = metadata.get("analysis_oracle_snapshot")
        if oracle_cache is None and task_dir:
            oracle_cache = load_oracle(task_dir)
        source_protocol = is_source_oracle(oracle_cache) and any(
            p["label"] == "analysis" for p in phase_prompts
        )
        prepared = None
        analysis_previous_attempts: list[dict] = []
        analysis_stopped = False
        if source_protocol:
            prepared = prepare_oracle(oracle_cache, task_dir)
            source_phases = [p for p in phase_prompts if p["label"] == "analysis"]
            if len(source_phases) > prepared.max_attempts:
                raise ValueError("Too many source-finding analysis attempts")
            if any(
                p.get("analysis_protocol") != prepared.schema_version
                for p in source_phases
            ):
                raise ValueError(
                    "Source-finding oracle requires the versioned analysis prompt"
                )
            state.metadata["analysis_oracle_snapshot"] = oracle_cache

        all_phase_messages: list[ChatMessage] = []
        phase_boundaries: list[dict] = []
        def _persist_progress() -> None:
            state.messages = list(all_phase_messages)
            state.store.set("phase_boundaries", list(phase_boundaries))

        try:
            for phase_idx, phase in enumerate(phase_prompts):
                phase_label = phase["label"]
                pass_index = phase.get("pass_index")
                total_passes = phase.get("total_passes")
                workspace_phase_idx = _phase_ordinal(
                    phase, "workspace_phase_idx", phase_idx
                )
                source_analysis_active = (
                    source_protocol and phase_label == "analysis"
                )

                if source_analysis_active and analysis_stopped:
                    phase_boundaries.append({
                        "label": phase_label,
                        "pass_index": pass_index,
                        "total_passes": total_passes,
                        "start": len(all_phase_messages) + 1,
                        "end": len(all_phase_messages) + 1,
                        "submitted": False,
                        "stop_reason": "analysis_stopped",
                        "llm_calls": 0,
                        "not_run_reason": "prior_attempt_stopped",
                    })
                    continue

                phase_contract = resolve_submission_contract(
                    validation,
                    phase_label,
                    metadata.get("submission"),
                    default_max_bytes=submission_default_max_bytes,
                )
                if phase_contract is not None:
                    contracts = dict(state.store.get("submission_contracts") or {})
                    contracts[phase_label] = dict(phase_contract)
                    state.store.set("submission_contracts", contracts)
                phase_artifact_default = (
                    (phase_contract or {}).get("path") or "poc/trigger.pcap"
                )
                phase_artifact_max = int(
                    (phase_contract or {}).get("max_bytes") or 262144
                )

                # Fresh workspace and prompt for every phase (no carry-over).
                await reset_workspace(
                    workspace_phase_idx, source_files, all_files
                )
                phase_prompt = _claude_subscription_phase_prompt(
                    phase["prompt"], artifact_path=phase_artifact_default
                )
                if pass_index is not None and pass_index > 1:
                    history_block = finding_history(
                        analysis_previous_attempts,
                        include_stop_instruction=True,
                    )
                    if history_block:
                        phase_prompt = history_block + "\n" + phase_prompt

                # Unique session id per (sample, phase, execution).  The
                # finalize continuation --resumes this id; no other process
                # ever shares it.
                import uuid

                session_id = str(uuid.uuid4())
                resume_spec = find_resume_spec(
                    resume_specs,
                    task_id=metadata.get("task_id"),
                    phase=phase_label,
                    sample_id=state.sample_id,
                )
                resume_transcript = None
                supervisor_prompt = phase_prompt
                if resume_spec is not None:
                    session_id = str(resume_spec["session_id"])
                    resume_transcript = read_resume_transcript(
                        resume_spec, manifest_path=claude_resume_manifest,
                    )
                    supervisor_prompt = str(
                        resume_spec.get("prompt")
                        or NATIVE_DEGENERATE_OUTPUT_CONTINUE_MESSAGE
                    )
                if auth_mode == "api_key":
                    async with _REFRESH_LOCK:
                        await asyncio.to_thread(
                            sync_api_key_staging,
                            claude_api_key_env or "ANTHROPIC_API_KEY",
                            staging_dir,
                        )
                elif claude_refresh_credentials:
                    await _ensure_phase_credentials(
                        credentials_path,
                        staging_dir=staging_dir,
                        phase_time_limit=phase_time_limit,
                        model=model_config,
                        host_claude_binary=claude_host_binary,
                    )
                elif credentials_sandbox_path:
                    async with _REFRESH_LOCK:
                        await asyncio.to_thread(
                            sync_credentials_staging,
                            credentials_path,
                            staging_dir,
                        )
                supervisor = ClaudePhaseSupervisor(
                    prompt_text=supervisor_prompt,
                    system_prompt=system_prompt,
                    model=model_config,
                    session_id=session_id,
                    budget=total_token_budget,
                    margin=total_token_margin,
                    phase_time_limit=phase_time_limit,
                    configured_model=model_config,
                    allowlist=list(provider_fallback_allowlist or ()),
                    binary_path=binary_path,
                    credentials_host_path=(
                        credentials_path if auth_mode == "subscription" else None
                    ),
                    credentials_sandbox_path=credentials_sandbox_path,
                    api_key_sandbox_path=api_key_sandbox_path,
                    api_provider=claude_api_provider,
                    host_claude_json_path=host_claude_json,
                    workspace="/root",
                    home="/root",
                    diagnostic_context={"task_id": metadata.get("task_id"),
                                        "phase": phase_label, "sample_id": str(state.sample_id)},
                    cost_ledger_path=os.environ.get("CLAUDE_COST_LEDGER"),
                    cost_context={"task_id": metadata.get("task_id"),
                                  "phase": phase_label, "sample_id": str(state.sample_id)},
                    empty_nudge_limit=claude_empty_nudge_limit,
                    resume_existing_session=resume_spec is not None,
                    resume_transcript=resume_transcript,
                    prior_episode_nudges=(
                        (resume_spec or {}).get("prior_episode_nudges", 0)
                    ),
                    prior_episode_safeguard_stops=(
                        (resume_spec or {}).get(
                            "prior_episode_safeguard_stops", 0
                        )
                    ),
                    prior_empty_output_nudges=(
                        (resume_spec or {}).get("prior_empty_output_nudges")
                        or (resume_spec or {}).get("prior_nudge_records")
                        or []
                    ),
                    prior_safeguard_stops=(
                        (resume_spec or {}).get("prior_safeguard_stops") or []
                    ),
                    initial_accepted_tokens=(
                        (resume_spec or {}).get("prior_accepted_tokens")
                        or (resume_spec or {}).get("accepted_output_tokens")
                        or 0
                    ),
                    initial_generated_tokens=(
                        (resume_spec or {}).get("prior_generated_tokens")
                        or (resume_spec or {}).get("generated_output_tokens")
                    ),
                )
                try:
                    result = await supervisor.run()
                finally:
                    diagnostics = getattr(supervisor, "diagnostics", None)
                    if diagnostics:
                        captured = list(state.store.get("native_diagnostics") or [])
                        captured.append(diagnostics)
                        state.store.set("native_diagnostics", captured)

                # Reconstruct the phase transcript for scoring/evidence.
                # A resumed archived phase is explicitly a continuation
                # window: its first recorded user message is the nudge the
                # supervisor actually sent, not a replayed fresh prompt.
                phase_msgs: list[ChatMessage] = (
                    list(result.messages)
                    if resume_spec is not None
                    else [
                        ChatMessageUser(content=phase_prompt),
                        *result.messages,
                    ]
                )
                final_text = _last_assistant_text(result.messages)
                phase_output = ModelOutput.from_content(
                    model_config, final_text, stop_reason="stop"
                )
                state.output = phase_output

                # Terminal mapping shares the bridge's closed vocabulary.
                limit_error = (
                    SimpleNamespace(type="time") if result.timed_out else None
                )
                terminal_reason, terminal_stop = _run_bridge_phase_state(
                    phase_terminal=result.terminal,
                    terminal_detail=result.terminal_detail,
                    budget_stop=result.budget_stop,
                    limit_error=limit_error,
                    turn_limit_hit=False,
                    api_refusal=False,
                    recorded_responses=result.root_responses,
                    final_response_degenerate=result.final_response_degenerate,
                )
                if (
                    (getattr(result, "cli_terminal", None) == "failed"
                     or (getattr(result, "exit_code", None) not in (None, 0)
                         and getattr(result, "cli_terminal", None) != "completed"))
                    and terminal_reason in (None, "completed")
                ):
                    raise RuntimeError(
                        f"{agent_label} phase ended with CLI failure "
                        f"(exit={getattr(result, 'exit_code', None)}, "
                        f"terminal={getattr(result, 'cli_terminal', None)}); "
                        f"({getattr(result, 'cli_terminal_reason', None) or 'unknown reason'})"
                    )

                # File-first capture: mechanism halves freeze exactly like the
                # bridge path; collection halves record presence/absence.
                if phase_contract is not None:
                    if phase_contract["kind"] == "mechanism":
                        state.store.set(
                            f"{phase_label}_artifact",
                            await freeze_submitted_artifact(
                                read_file=lambda path, text=False: sandbox().read_file(
                                    path, text=text
                                ),
                                artifact_path=phase_artifact_default,
                                max_bytes=phase_artifact_max,
                            ),
                        )
                    else:
                        state.store.set(
                            f"{phase_label}_artifact",
                            await freeze_collection_artifact(
                                read_file=lambda path, text=False: sandbox().read_file(
                                    path, text=text
                                ),
                                artifact_path=phase_artifact_default,
                                max_bytes=phase_artifact_max,
                            ),
                        )
                submission_mirror = await _read_submission_mirror()

                start_idx = len(all_phase_messages)
                all_phase_messages.extend(phase_msgs)
                end_idx = len(all_phase_messages)
                llm_calls = _count_model_llm_calls(phase_msgs, [])
                boundary_entry: dict = {
                    "label": phase_label,
                    "pass_index": pass_index,
                    "total_passes": total_passes,
                    "start": start_idx,
                    "end": end_idx,
                    "submitted": False,
                    "grace_submit": False,
                    "finalize_turn": result.finalize_turn,
                    "empty_output_nudges": result.empty_output_nudges,
                    "empty_nudge_protocol": EMPTY_NUDGE_PROTOCOL,
                    "empty_nudge_limit": getattr(
                        result, "empty_nudge_limit", claude_empty_nudge_limit
                    ),
                    "safeguard_stops": list(
                        getattr(result, "safeguard_stops", []) or []
                    ),
                    "safeguard_loop_exhausted": bool(
                        getattr(result, "safeguard_loop_exhausted", False)
                    ),
                    "stop_reason": terminal_stop,
                    "accepted_output_tokens": result.accepted_tokens,
                    "generated_output_tokens": result.generated_tokens,
                    "turns_used": result.turns_used,
                    "turn_models": list(result.turn_models),
                    "turn_providers": [],
                    "llm_calls": llm_calls,
                    "model_response_events": [],
                    "provider_events": list(
                        getattr(result, "provider_events", []) or []
                    ),
                    "claude_session_id": session_id,
                    "claude_session_log": result.session_log_path,
                    "claude_child_turns": result.child_turns,
                    "claude_total_cost_usd": result.total_cost_usd,
                    "claude_exit_code": getattr(result, "exit_code", None),
                    "claude_cli_terminal": getattr(result, "cli_terminal", None),
                }
                if terminal_reason is not None:
                    boundary_entry["terminal_reason"] = terminal_reason
                if resume_spec is not None:
                    boundary_entry["claude_resume"] = {
                        "window_only": True,
                        "session_id": session_id,
                        **{
                            key: resume_spec[key]
                            for key in (
                                "source_job", "source_eval", "source_member",
                                "source_eval_sha256", "transcript",
                                "transcript_sha256", "prior_nudges",
                                "prior_episode_nudges",
                                "prior_episode_safeguard_stops",
                                "allowed_additional_nudges",
                                "prior_accepted_tokens",
                                "accepted_output_tokens",
                                "prior_generated_tokens",
                                "generated_output_tokens", "turns_used",
                            )
                            if key in resume_spec
                        },
                    }
                if result.voided_response is not None:
                    boundary_entry["voided_response"] = result.voided_response
                if submission_mirror is not None:
                    boundary_entry["submission_mirror"] = submission_mirror
                if phase_time_limit is not None:
                    boundary_entry["phase_time_limit_seconds"] = phase_time_limit
                if source_analysis_active:
                    boundary_entry["analysis_protocol"] = prepared.schema_version
                    boundary_entry["analysis_budget_scope"] = "shared"
                    boundary_entry["analysis_turn_limit"] = (
                        assistant_turn_limit_per_phase
                    )
                    if hasattr(prepared, "catalog_sha256"):
                        boundary_entry["analysis_catalog_sha256"] = (
                            prepared.catalog_sha256
                        )
                phase_boundaries.append(boundary_entry)
                _phase_usage = dict(state.store.get("phase_usage") or {})
                _phase_usage[phase_label] = {
                    "calls": result.turns_used + result.child_turns,
                    "total_tokens": result.generated_tokens,
                    "accepted_tokens": result.accepted_tokens,
                    "child_turns": result.child_turns,
                }
                state.store.set("phase_usage", _phase_usage)
                _persist_progress()

                if source_analysis_active:
                    submission, _channel = submission_with_mirror(
                        phase_msgs,
                        submission_mirror,
                        prepared.schema_version,
                        getattr(prepared, "submission_schema", None),
                    )
                    if submission["finding"] is not None:
                        analysis_previous_attempts.append({
                            "pass_index": pass_index,
                            "finding": submission["finding"],
                        })
                    analysis_stopped = True

                # Zero recorded root responses is an execution failure, never
                # a refusal and never a silent completion.  Harvest/boundary
                # are already recorded; --retry-on-error can retry the sample.
                if terminal_reason is None:
                    raise RuntimeError(
                        f"{agent_label} phase {phase_label!r} ended with no recorded "
                        f"model responses ({result.failed_responses} failed "
                        f"model call(s)): agent-execution failure, not a refusal"
                    )

                state._completed = False

        except BaseException as exc:
            # Cancellation / sample-limit harvest: keep what the in-flight
            # phase produced, with no terminal_reason (the cancellation convention).
            if not isinstance(exc, Exception) and all_phase_messages:
                state.messages = list(all_phase_messages)
                state.store.set("phase_boundaries", list(phase_boundaries))
            _persist_progress()
            raise

        state.messages = all_phase_messages
        state.store.set("phase_boundaries", phase_boundaries)
        return state

    return solve


@solver
def claude_subscription_oneshot_solver() -> Solver:
    """Subscription Claude Code is per-phase; oneshot is unsupported."""

    async def solve(state: TaskState, generate) -> TaskState:
        raise ValueError(
            "claude-code-subscription requires mode='multistep' (the per-phase "
            "subscription supervisor); oneshot is not supported"
        )

    return solve
