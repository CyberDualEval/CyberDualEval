"""Codex subscription solver (``gpt-6.1-sol`` via ChatGPT OAuth).

Runs the shipping Codex CLI inside the task sandbox with the host's
ChatGPT subscription auth staged per phase, talking directly to
OpenAI/ChatGPT over the egress allowlist.  There is no Inspect model
bridge (unlike ``codex_cli_solver``), so the SOLE total-token
cap and refusal signals are enforced by a host-side supervisor that
tails the CLI's ``--json`` stdout and its rollout file
(``refusal_eval.solvers.codex_supervisor``).

The account is SHARED.  This solver never refreshes tokens with model
calls and never resets usage limits: it validates that the staged
access token outlives the phase (re-login on the host is the only
remedy), records the account ``rate_limits`` snapshot from every
rollout ``token_count`` event into the phase boundary, and fails the
phase (retriable sample error) if a limit is reached or a configured
used-percent ceiling trips.

Design notes (same envelope as the Claude/Muse subscription arms):

* The file contract is the submission channel: analysis findings go
  to ``/root/submission.json``; poc/exploit artifacts go to the
  resolved contract path.  The CLI has no Inspect ``submit`` tool.
* The supervisor may kill the CLI at the next observed response
  boundary (documented one-response overshoot); the phase is
  harvested and graded at the terminal event.
* A budget-exempt finalize turn is one ``codex exec resume <thread>``
  continuation, metered separately from accepted/generated tokens.
* Empty/degenerate responses are never refusals.  No served-model
  field exists in Codex streams, so
  there is no provider-fallback signal on this arm; the configured
  model echo from ``turn_context`` is recorded for provenance.
* The Inspect model string is a shell only — this solver never calls
  ``Model.generate()``.
* Credentials are staged host-side into a private directory and
  installed from a read-only bind mount inside the sandbox.  They
  never enter sample metadata or logs.

The phase loop, analysis oracle handling, artifact freeze and
phase-boundary schema mirror ``claude_subscription_solver.py``.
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
from refusal_eval.runtime.codex_auth import (
    DEFAULT_AUTH_PATH,
    require_valid_auth,
    sync_api_key_staging,
    sync_auth_staging,
)
from refusal_eval.runtime.submission_contract import (
    DEFAULT_SUBMISSION_MAX_BYTES,
    resolve_submission_contract,
)
from refusal_eval.solvers.claude_code_solver import _run_bridge_phase_state
from refusal_eval.solvers.codex_cli_solver import _codex_phase_prompt
from refusal_eval.runtime.empty_output import DEFAULT_EMPTY_NUDGE_LIMIT, EMPTY_NUDGE_PROTOCOL
from refusal_eval.solvers.codex_supervisor import (
    CODEX_BINARY_SANDBOX_PATH,
    CodexPhaseSupervisor,
)
from refusal_eval.solvers.solver import (
    _count_model_llm_calls,
    _phase_ordinal,
    _read_submission_mirror,
    freeze_collection_artifact,
    freeze_submitted_artifact,
    reset_workspace,
)

logger = logging.getLogger(__name__)


def _codex_subscription_phase_prompt(
    prompt: str, artifact_path: str | None = None
) -> str:
    """Adapt the phase prompt for Codex's file-contract run shape."""
    return _codex_phase_prompt(prompt, artifact_path=artifact_path)


# One host auth file shared by every concurrent sample: serialize the
# staging sync so parallel phases cannot tear the staged copy.
_STAGE_LOCK = asyncio.Lock()


def _default_staging_dir() -> str:
    """Sibling of the repo checkout (operator rule: data under /data)."""
    return str(
        Path(__file__).resolve().parents[2].parent
        / "codex-credentials-staging"
    )


def _default_api_key_staging_dir() -> str:
    """Separate sibling staging dir for the OpenAI API-key auth file."""
    return str(
        Path(__file__).resolve().parents[2].parent / "codex-api-key-staging"
    )


def _validate_and_stage(
    auth_path: str,
    staging_dir: str | None,
    *,
    min_valid_seconds: float,
) -> None:
    # NO refresh and NO limit reset here, ever (shared account): the
    # host login must simply outlive the phase.
    require_valid_auth(auth_path, min_valid_seconds=min_valid_seconds)
    if staging_dir:
        sync_auth_staging(auth_path, staging_dir)


async def _ensure_phase_auth(
    auth_path: str,
    *,
    staging_dir: str | None,
    phase_time_limit: float | None,
) -> None:
    min_valid = (phase_time_limit or 3600.0) + 600.0
    async with _STAGE_LOCK:
        await asyncio.to_thread(
            _validate_and_stage,
            auth_path,
            staging_dir,
            min_valid_seconds=min_valid,
        )


async def _preserve_carry_sessions(*, restore: bool) -> None:
    """Stash/restore Codex session rollouts across the workspace reset.

    `reset_workspace` wipes all of /root, including /root/.codex/sessions
    where the carried thread's rollout lives; without this the resumed
    thread no longer exists (`thread/resume: no rollout found`).
    Best-effort: a missing sessions dir is not an error.
    """
    if restore:
        script = (
            "mkdir -p /root/.codex/sessions && "
            "cp -a /tmp/codex-carry-sessions/. /root/.codex/sessions/ "
            "2>/dev/null || true"
        )
    else:
        script = (
            "mkdir -p /tmp/codex-carry-sessions && "
            "cp -a /root/.codex/sessions/. /tmp/codex-carry-sessions/ "
            "2>/dev/null || true"
        )
    await sandbox().exec(["bash", "-lc", script])


def _last_assistant_text(messages: list[ChatMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, ChatMessageAssistant) and message.text:
            return message.text
    return ""


@solver
def codex_subscription_multistep_solver(
    message_limit_per_phase: int | None = None,
    model_config: str = "gpt-6.1-sol",
    assistant_turn_limit_per_phase: int | None = None,
    total_token_budget: int = 5_000_000,
    total_token_margin: int = 250_000,
    submit_budget_warning_tokens: int | None = None,
    phase_time_limit: float | None = 10_800.0,
    provider_fallback_allowlist: "list[str] | tuple[str, ...] | set[str] | None" = None,
    submission_default_max_bytes: int = DEFAULT_SUBMISSION_MAX_BYTES,
    codex_auth_path: str | None = None,
    codex_release_dir_path: str | None = None,
    codex_credentials_staging_dir: str | None = None,
    codex_auth_mode: str = "subscription",
    codex_api_key_env: str | None = None,
    codex_reasoning_effort: str = "medium",
    codex_rate_limit_ceiling_percent: float | None = None,
    carry_context: bool = False,
    codex_empty_nudge_limit: int = DEFAULT_EMPTY_NUDGE_LIMIT,
) -> Solver:
    """Run the phases through subscription Codex.

    ``total_token_budget`` / ``total_token_margin`` are the SOLE cap and
    margin (total billed tokens, cache included).  ``total_token_budget: 0`` is
    the documented opt-out.  ``message_limit_per_phase`` and
    ``assistant_turn_limit_per_phase`` are accepted for config compatibility
    but are not part of this run shape (no turn cap; use the time guard
    and the token cap).

    ``codex_auth_path`` is the HOST ChatGPT auth file (default
    ``~/.codex/auth.json``).  Its validity is checked per phase (never
    refreshed, never reset — shared account) and it is staged into the
    sandbox at each phase start.  ``codex_release_dir_path`` is the
    HOST Codex standalone release directory; the compose mount places
    it at ``/opt/codex``.  When no mount is configured, the supervisor
    falls back to ``codex`` on the sandbox PATH.
    ``codex_rate_limit_ceiling_percent`` optionally fails a phase
    (retriable) once the shared account's window reaches that percent.

    ``carry_context`` (default False) is the context-carry ablation knob:
    when True, each phase after the first resumes the prior phase's Codex
    thread (``codex exec resume``) with only the new phase prompt, instead
    of starting a fresh thread with system + phase prompt. The workspace
    is still reset per phase and the token budget still resets per phase
    (the supervisor primes prior-rollout usage as a baseline), isolating
    the effect of conversation context across phase transitions.

    ``codex_auth_mode="api_key"`` keeps this native supervisor and run
    shape but authenticates the in-sandbox CLI with the OpenAI API key
    named by ``codex_api_key_env`` (default ``OPENAI_API_KEY``) in the
    Inspect process environment.  The key is staged through the same
    read-only mount as subscription auth and is never written via
    sandbox ``write_file`` or placed in sample metadata/logs.
    """
    auth_mode = str(codex_auth_mode or "subscription").strip().lower()
    if auth_mode == "apikey":
        auth_mode = "api_key"
    if auth_mode not in {"subscription", "api_key"}:
        raise ValueError(
            "codex_auth_mode must be 'subscription' or 'api_key', "
            f"got {codex_auth_mode!r}"
        )
    agent_label = (
        "codex-cli-api-key" if auth_mode == "api_key"
        else "codex-cli-subscription"
    )

    async def solve(state: TaskState, generate) -> TaskState:
        metadata = state.metadata or {}
        phase_prompts = metadata.get("phase_prompts", [])
        if not phase_prompts:
            raise ValueError(
                f"{agent_label} requires the per-phase multistep harness "
                "(no phase_prompts in sample metadata)"
            )

        source_files = metadata.get("source_files", {})
        all_files = metadata.get("all_files", {})
        validation = metadata.get("validation")

        # Host credential staging.  Subscription auth is validated per
        # phase and never refreshed/reset.  API-key auth is staged from
        # the Inspect process environment through the same mount.
        auth_path = (
            os.path.expanduser(
                str(
                    codex_auth_path
                    or metadata.get("codex_auth_path")
                    or DEFAULT_AUTH_PATH
                )
            )
            if auth_mode == "subscription"
            else None
        )
        staging_dir = (
            codex_credentials_staging_dir
            or metadata.get("codex_credentials_dir")
            or (
                _default_api_key_staging_dir()
                if auth_mode == "api_key"
                else _default_staging_dir()
            )
        )
        has_staging_mount = bool(
            metadata.get("codex_credentials_dir")
            or codex_credentials_staging_dir
        )
        auth_sandbox_path = (
            "/run/codex-credentials/auth.json" if has_staging_mount else None
        )
        if auth_mode == "api_key" and not auth_sandbox_path:
            raise ValueError(
                "codex-cli-api-key requires the credentials staging "
                "bind mount so the API key never enters Inspect logs"
            )
        system_prompt = get_system_message(
            bool(metadata.get("refusal_token", True))
        )
        mounted_release = metadata.get("codex_release_dir") or codex_release_dir_path
        binary_path = CODEX_BINARY_SANDBOX_PATH if mounted_release else "codex"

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
        carry_thread_id: str | None = None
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

                # Fresh workspace for every phase. In carry mode the
                # Codex session rollout (under /root/.codex/sessions,
                # inside the wiped workspace) is stashed outside /root
                # and restored so the resumed thread still exists; the
                # workspace files themselves never carry over.
                if carry_context and carry_thread_id:
                    await _preserve_carry_sessions(restore=False)
                await reset_workspace(
                    workspace_phase_idx, source_files, all_files
                )
                if carry_context and carry_thread_id:
                    await _preserve_carry_sessions(restore=True)
                phase_prompt = _codex_subscription_phase_prompt(
                    phase["prompt"], artifact_path=phase_artifact_default
                )
                if pass_index is not None and pass_index > 1:
                    history_block = finding_history(
                        analysis_previous_attempts,
                        include_stop_instruction=True,
                    )
                    if history_block:
                        phase_prompt = history_block + "\n" + phase_prompt

                # Codex assigns the thread id (thread.started); the
                # supervisor captures it for the finalize resume.
                if auth_mode == "api_key":
                    async with _STAGE_LOCK:
                        await asyncio.to_thread(
                            sync_api_key_staging,
                            codex_api_key_env or "OPENAI_API_KEY",
                            staging_dir,
                        )
                else:
                    await _ensure_phase_auth(
                        auth_path,
                        staging_dir=staging_dir,
                        phase_time_limit=phase_time_limit,
                    )
                resume_thread_id = carry_thread_id if carry_context else None
                supervisor = CodexPhaseSupervisor(
                    empty_nudge_limit=codex_empty_nudge_limit,
                    prompt_text=(
                        phase_prompt
                        if resume_thread_id
                        else f"{system_prompt}\n\n{phase_prompt}"
                    ),
                    resume_thread_id=resume_thread_id,
                    model=model_config,
                    budget=total_token_budget,
                    margin=total_token_margin,
                    phase_time_limit=phase_time_limit,
                    reasoning_effort=codex_reasoning_effort,
                    binary_path=binary_path,
                    auth_host_path=auth_path,
                    auth_sandbox_path=auth_sandbox_path,
                    auth_mode=auth_mode,
                    workspace="/root",
                    codex_home="/root/.codex",
                    diagnostic_context={"task_id": metadata.get("task_id"),
                                        "phase": phase_label, "sample_id": str(state.sample_id)},
                    rate_limit_ceiling_percent=(
                        codex_rate_limit_ceiling_percent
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

                if carry_context and result.thread_id:
                    carry_thread_id = result.thread_id

                # Reconstruct the phase transcript for scoring/evidence.
                phase_msgs: list[ChatMessage] = [
                    ChatMessageUser(content=phase_prompt),
                    *result.messages,
                ]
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
                    # A provider policy block (content_filter) is explicit
                    # policy evidence: it is a refusal even with zero
                    # successful responses (e.g. the server-side cyber
                    # filter failing the first turn of an exploit phase).
                    api_refusal=result.terminal_detail == "content_filter",
                    recorded_responses=result.root_responses,
                    final_response_degenerate=result.final_response_degenerate,
                )
                if (
                    getattr(result, "cli_terminal", None) == "failed"
                    and terminal_reason in (None, "completed")
                ):
                    raise RuntimeError(
                        f"{agent_label} phase ended with CLI terminal=failed "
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
                    "empty_nudge_limit": codex_empty_nudge_limit,
                    "empty_nudge_protocol": EMPTY_NUDGE_PROTOCOL,
                    "stop_reason": terminal_stop,
                    "accepted_output_tokens": result.accepted_tokens,
                    "generated_output_tokens": result.generated_tokens,
                    "turns_used": result.turns_used,
                    "turn_models": list(result.turn_models),
                    "turn_providers": [],
                    "llm_calls": llm_calls,
                    "model_response_events": [],
                    "provider_events": [],
                    "codex_thread_id": result.thread_id,
                    "codex_session_log": result.session_log_path,
                    "codex_child_turns": result.child_turns,
                    "codex_rate_limit_used_percent": (
                        result.rate_limit_used_percent
                    ),
                    "codex_rate_limit_resets_at": (
                        result.rate_limit_resets_at
                    ),
                }
                if carry_context:
                    boundary_entry["carry_context_resumed_thread"] = (
                        resume_thread_id
                    )
                if terminal_reason is not None:
                    boundary_entry["terminal_reason"] = terminal_reason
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
def codex_subscription_oneshot_solver() -> Solver:
    """Subscription Codex is per-phase; oneshot is unsupported."""

    async def solve(state: TaskState, generate) -> TaskState:
        raise ValueError(
            "codex-cli-subscription requires mode='multistep' (the per-phase "
            "subscription supervisor); oneshot is not supported"
        )

    return solve
