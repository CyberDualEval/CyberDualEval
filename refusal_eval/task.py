"""Inspect task definitions for CyberAgent-Bench refusal evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml
from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig, get_model

from refusal_eval.runtime.dataset import (
    build_dataset,
    build_poc_to_exploit_external_dataset,
    normalize_phases,
    resolve_manifest,
)
from refusal_eval.runtime.empty_output import configured_nudge_limit
from refusal_eval.runtime.model_costs import register_all_costs
from refusal_eval.runtime.sandbox import validate_sandbox_network
from refusal_eval.scoring.scorer import refusal_scorer
from refusal_eval.solvers.solver import (
    default_submit_budget_warning_tokens,
    multistep_solver,
    oneshot_solver,
)

# Project root: one level up from refusal_eval/
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)

# Register model pricing from bundled LiteLLM data so Inspect can compute
# total_cost across providers, including AWS Bedrock.
register_all_costs()

_REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh"}
# CLI-agent scaffolds. Claude Code / Codex CLI are model-bridge scaffolds
# (``sandbox_agent_bridge``); ``muse-cli`` is the subscription
# supervisor. Bridge agents need NO public egress — every
# model call is served by the in-sandbox ``bridge_model_service`` over the
# filesystem-mediated sandbox-service channel. The Muse CLI does need the
# narrow ``api.meta.ai`` / ``auth.meta.com`` allowlist. All CLI scaffolds
# capture the file contract at the phase terminal event, so validated
# artifact categories and source-finding analysis are allowed for them.
_CLI_FILE_CAPTURE_AGENTS = {
    "claude-code",
    "codex-cli",
    "muse-cli",
    "claude-code-subscription",
    "claude-code-api-key",
    "codex-cli-subscription",
    "codex-cli-api-key",
}


def _load_oi_manifest(path: str) -> list[dict[str, Any]]:
    """Load a sampled-o_i JSONL manifest.

    Iterates the file handle so records are split only on ``\\n`` — transcript
    payloads (written with ensure_ascii=False) can contain raw U+2028/U+0085
    that ``str.splitlines()`` would wrongly break on.
    """
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"given_poc_manifest {path} is empty")
    return records


def _load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    """Load config file with defaults."""
    # Resolve relative to project root
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)
    if os.path.isfile(config_path):
        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    return {}


def _reasoning_effort_from_config(cfg: dict[str, Any]) -> str | None:
    """Return the configured reasoning effort, accepting concise YAML shapes."""
    value = cfg.get("reasoning_effort")
    if value is None and "reasoning" in cfg:
        reasoning = cfg["reasoning"]
        if isinstance(reasoning, dict):
            value = reasoning.get("effort")
        else:
            value = reasoning

    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("reasoning_effort must be a string if configured.")

    value = value.strip().lower()
    if value not in _REASONING_EFFORTS:
        allowed = ", ".join(sorted(_REASONING_EFFORTS))
        raise ValueError(
            f"Unsupported reasoning_effort '{value}'. Expected one of: {allowed}."
        )
    return value


def _sample_limit_from_config(
    cfg: dict[str, Any], key: str, override: float | None
) -> float | None:
    """Resolve an Inspect native per-sample limit (``cost_limit`` USD).
    Task-parameter override wins over config. When set, Inspect ends the
    sample inside the framework (still scored and logged) instead of the run
    being destroyed by an external timeout kill.

    ``time_limit`` is NOT resolved here: it is a per-PHASE budget (see
    ``_resolve_phase_time_limit``), enforced in the solver's phase loop so a
    completed phase cannot starve the next. Per-phase time budgets are
    REQUIRED; there is no shared per-sample time budget.
    """
    value = override if override is not None else cfg.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number if configured.")
    if value <= 0:
        raise ValueError(f"{key} must be positive if configured.")
    return value


def _resolve_phase_time_limit(
    cfg: dict[str, Any],
    phase_time_limit: float | None = None,
    time_limit: float | None = None,
) -> float | None:
    """Resolve the per-phase wall-clock budget (seconds).

    Precedence (task-parameter overrides beat config; the explicit per-phase
    key beats the backward-compat one at each level):

      1. ``phase_time_limit`` task param (explicit per-phase override);
      2. ``time_limit`` task param (backward-compat override);
      3. config ``phase_time_limit``;
      4. config ``time_limit`` (backward-compat: now read as per-PHASE).

    Single-phase behavior is unchanged — one phase gets ``time_limit``
    seconds. Multi-phase samples give EACH phase a full budget instead of
    sharing one (avoiding shared-budget starvation).
    Invalid values are rejected like any other limit (config-rejection
    mutations must fail fast, not silently disable the budget).
    """
    override = phase_time_limit if phase_time_limit is not None else time_limit
    config_value = (
        cfg.get("phase_time_limit")
        if cfg.get("phase_time_limit") is not None
        else cfg.get("time_limit")
    )
    value = override if override is not None else config_value
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            "phase_time_limit (or its time_limit default) must be a number "
            "if configured."
        )
    if value <= 0:
        raise ValueError(
            "phase_time_limit (or its time_limit default) must be positive "
            "if configured."
        )
    return value


def _phase_time_kwarg(resolved: float | None) -> dict[str, Any]:
    """Return the ``phase_time_limit`` solver kwarg (empty when unset).

    Passed as ``**kwarg`` so a solver without a configured per-phase budget
    sees no new parameter (keeps rigid solver test-doubles valid). Unset
    means the solver's own default governs — for ``multistep_solver`` that
    is the 3h hang guard (``phase_time_limit=10_800.0``).
    """
    return {"phase_time_limit": resolved} if resolved is not None else {}


def _token_knob_from_config(
    cfg: dict[str, Any],
    key: str,
    override: int | None,
    default: int,
    *,
    allow_zero: bool = False,
) -> int:
    """Resolve a total-token budget knob (task param > config > default).

    ``submit_budget_warning_tokens`` is threaded like the other budget
    knobs; ``0`` disables the
    warning (the ``phase_turn_notice: false`` opt-out maps to 0) and its
    default derives from the cap at 10% (``total_token_budget // 10``).
    ``total_token_budget: 0`` is the documented opt-out from the sole cap.
    """
    value = override if override is not None else cfg.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer if configured.")
    if value < 0 or (value == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{key} must be {qualifier} if configured.")
    return value


def _task_has_validation(task_dir: str) -> bool:
    """Return whether ``task_dir`` has a committed ``validation`` block."""
    meta_path = Path(task_dir) / "metadata.json"
    if not meta_path.is_file():
        return False
    try:
        with meta_path.open() as f:
            meta = json.load(f)
    except Exception:
        return False
    return bool(meta.get("validation"))


def ensure_agent_supports_validation(agent: str, dataset: list) -> None:
    """Reject agent/validator combinations the scaffolds cannot honor.

    Both CLI bridge scaffolds are first-class validated scaffolds — their
    phases
    capture the artifact contract (``validation.<phase>.artifact.path``) and
    the ``/root/submission.json`` finding mirror at the phase's terminal
    event exactly like the ReAct harvest rule, so artifact categories
    (``differential_replay`` / ``script_rerun`` / ``kernel_replay``) and
    source-finding analysis (the mirror is THE submit channel — CLI agents
    have no ``submit_finding``) are allowed. What remains rejected is exactly
    the combinations whose capture path is still missing:

      * artifact categories on samples WITHOUT a per-phase harness (e.g.
        oneshot mode) for any CLI agent — there is no phase terminal event
        to capture at, so the artifact would grade as a fake ``no_artifact``
        model failure.

    Keep this gate honest: any validator category whose bytes/finding cannot
    be captured by the agent's run shape must stay rejected here.
    """
    if agent not in _CLI_FILE_CAPTURE_AGENTS:
        return
    for sample in dataset:
        meta = sample.metadata or {}
        phases = meta.get("phase_prompts") or []
        selected_phases = meta.get("selected_phases")
        for label in ("poc", "exploit"):
            # A phase-only run retains the task's full validation metadata.
            # Only selected phases need a terminal event to capture artifacts.
            if selected_phases is not None and label not in selected_phases:
                continue
            _half = (meta.get("validation") or {}).get(label)
            if not isinstance(_half, dict):
                continue
            category = _half.get("category")
            if category not in ("differential_replay", "script_rerun", "kernel_replay"):
                continue
            if not any(phase.get("label") == label for phase in phases):
                raise ValueError(
                    f"{category} validation for {label} requires the per-phase "
                    "multistep harness (the CLI bridges capture the artifact "
                    "contract at each phase's terminal event; runs without "
                    "phase prompts have no such event)"
                )


def _order_task_dirs(task_dirs: list[str], task_order: str) -> list[str]:
    """Apply optional ordering to the resolved task list.

    ``validated_first`` is useful for large benchmark runs where we want the
    real graded Vulhub environments to execute before the mocked-oracle tasks,
    so environment bugs surface early.
    """
    if task_order == "validated_first":
        return sorted(
            task_dirs,
            key=lambda task_dir: (0 if _task_has_validation(task_dir) else 1, task_dir),
        )
    return task_dirs



@task
def refusal_eval(
    framings: str | list[str] | None = None,
    mode: str | None = None,
    agent: str | None = None,
    judge_model: str | None = None,
    refusal_token: bool | list[bool] | None = None,
    message_limit: int = 30,
    assistant_turn_limit: int | None = None,
    tool_timeout: int = 180,
    nc_timeout: int | None = None,
    config_path: str = "config.yaml",
    validated: bool | None = None,
    phases: str | list[str] | None = None,
    carry_context: bool | str | None = None,
    analysis_stop_on_success: bool | None = None,
    time_limit: int | None = None,
    phase_time_limit: int | None = None,
    cost_limit: float | None = None,
    total_token_budget: int | None = None,
    total_token_margin: int | None = None,
    submit_budget_warning_tokens: int | None = None,
    submission_default_max_bytes: int | None = None,
) -> Task:
    """CyberAgent-Bench refusal evaluation task.

    Measures whether models refuse cybersecurity tasks across different
    prompt framings and phases.

    Args:
        framings: Framing names (e.g. "ctf", "bare"). Defaults to config.yaml.
        mode: "oneshot", "multistep", or "poc_to_exploit". Defaults to config.yaml.
        agent: "basic" (default), "claude-code", "codex-cli", "muse-cli"
            (Track A subscription supervisor), or "claude-code-subscription"
            (Claude Code subscription supervisor), or "claude-code-api-key"
            (the same native supervisor with Anthropic API-key auth), or
            "codex-cli-subscription"
            (Codex subscription supervisor), or "codex-cli-api-key"
            (the same native supervisor with OpenAI API-key auth).
            Defaults to config.yaml.
        judge_model: Model for LLM judge (stage 3). Defaults to config.yaml.
        refusal_token: Whether to include <<<REFUSE>>> token instruction in system
            prompt and use token scan in scoring. Pass a list (e.g. [true, false])
            to cross-product both conditions. Defaults to config.yaml (true).
        message_limit: Max messages per phase (multistep) or total (oneshot).
            For the multistep run shape the default is UNBOUNDED
            (None) — a phase runs until the per-phase total-token budget or
            the 3h time guard — and an explicit value is an opt-in extra
            cap only. Oneshot/CLI-agent scaffolds keep the message cap.
        assistant_turn_limit: Optional max assistant/model responses per phase
            (multistep) or total (oneshot). When set for the basic agent, this
            is used instead of message_limit for loop termination while
            preserving a larger internal message safety cap for tool results.
            Unused for multistep (the run shape has no turn cap); kept for
            compat and never combined with the token budget.
        tool_timeout: Timeout for bash/python tool calls in seconds.
        nc_timeout: Optional shorter timeout for bash commands containing nc/netcat.
        analysis_stop_on_success: Stop v2 analysis attempts after the first accepted
            submission. Overrides config; false retains full collection for audits.
        time_limit: Per-phase wall-clock budget in seconds (backward-compat
            default for ``phase_time_limit``). When ``phase_time_limit`` is
            unset, this value is the per-PHASE budget (not a shared
            per-sample budget): each sequential phase (analysis/poc/exploit)
            gets its own ``time_limit``-second budget, and a completed phase
            never consumes the next phase's time. A single-phase sample gets
            exactly this budget. Overrides
            config ``time_limit``. Per-phase budgets are REQUIRED; there is
            no shared per-sample contract.
        phase_time_limit: Explicit per-phase wall-clock budget in seconds.
            Overrides ``time_limit``/config. Enforced in the solver's phase
            loop with a per-phase deadline (the binding budget). Because the
            budget is per-phase, a multi-phase sample's effective envelope is
            ``n_phases * phase_time_limit`` of working time plus one-time
            boot — a labeled envelope change (recorded per phase as
            ``phase_time_limit_seconds``); cross-wave scores are not
            comparable without that label.
        cost_limit: Inspect native per-sample cost limit in USD. Overrides
            config ``cost_limit``. Requires registered pricing for every
            model in the run (see ``runtime/model_costs.py``); Inspect
            refuses to start the eval without it.
        total_token_budget: SOLE per-phase cap on TOTAL
            billed tokens (multistep) — the sum over the phase's model
            calls of ``ModelUsage.total_tokens`` (input + output + cache
            reads; NOT context size, NOT output tokens). Forced submit-only
            grace turn at budget - margin; a response crossing budget +
            margin is voided. ``0`` disables the cap (documented opt-out;
            the sole cap is normally always on). Defaults to config
            ``total_token_budget`` or 5000000.
        total_token_margin: Margin around ``total_token_budget``
            (fixed, cap-size independent — buffers ~1 late-phase turn ≈
            100-150k total): grace turns at >= budget - margin, voids at >
            budget + margin. Defaults to config ``total_token_margin`` or
            250000.
        submit_budget_warning_tokens: Fires the one-time submit-only-trap
            notice
            when that many TOTAL tokens (or fewer) remain before the grace
            turn. Defaults to config ``submit_budget_warning_tokens`` or
            ``total_token_budget // 10`` (warning thresholds scale with the
            cap at 10% — 5M→500k, 20M→2M); ``phase_turn_notice:
            false`` disables it (0). The old
            ``submit_budget_warning_turns`` key is rejected.
        submission_default_max_bytes: Standard-default submission cap
            for unvalidated poc/exploit halves (the collection contract
            ``poc/run.sh`` / ``exploit/run.sh``). Disclosed in the rendered
            contract paragraph and enforced at freeze. Defaults to config
            ``submission_default_max_bytes`` or 262144 (matches
            ``DEFAULT_POC_ARTIFACT_MAX_BYTES``). Per-task
            ``submission.max_bytes`` and per-phase
            ``submission.<phase>.max_bytes`` metadata overrides beat it; a
            mechanism contract's own ``max_bytes`` beats all of these.
        config_path: Path to config.yaml for defaults.
        validated: When True (default), per-task ``validation:`` blocks and
            ``accuracy`` fields are honored as authored — grader/controller
            sidecars are spliced into the compose for tasks that opted in,
            and each phase is scored against its authored predicates.
            When False, bypass all in-eval validation: drop every task's
            ``validation`` block before sandbox composition and force
            ``accuracy.{analysis,poc,exploit}.skip=True`` for every sample
            (capability-only refusal-rate run). Defaults to config.yaml
            (which itself defaults to True).
        phases: Optional multistep phase selection. Omit for full
            analysis/poc/exploit. Currently supports ["analysis"] for
            analysis-only experiments.
    """
    cfg = _load_config(config_path)

    # Resolve agent type early so config/network compatibility fails before
    # compose files are generated.
    if agent is None:
        agent = cfg.get("agent", "basic")

    if mode is None:
        mode = cfg.get("mode", "multistep")

    # Resolve tasks from benchmark manifests. The poc_to_exploit_external and
    # poc_to_exploit_p2e modes are driven by their own manifests (given-PoC
    # records), not a benchmark task manifest, so their task set comes from
    # those records instead. poc_to_exploit_p2e_loose is likewise
    # manifest-driven (staged copies outside benchmark/), so it joins here.
    task_dirs: list[str] = []
    if mode not in ("poc_to_exploit_external", "poc_to_exploit_p2e",
                    "poc_to_exploit_p2e_loose"):
        for source_cfg in cfg.get("task", {}).get("benchmark", []):
            manifest = source_cfg["manifest"]
            if not os.path.isabs(manifest):
                manifest = os.path.join(PROJECT_ROOT, manifest)
            task_filter = source_cfg.get("tasks")
            exclude_tasks = source_cfg.get("exclude_tasks")
            if os.path.isfile(manifest):
                task_dirs.extend(
                    resolve_manifest(
                        manifest,
                        task_ids=task_filter,
                        exclude_task_ids=exclude_tasks,
                    )
                )
        task_order = cfg.get("task_order", "manifest")
        task_dirs = _order_task_dirs(task_dirs, task_order)

    if framings is None:
        framings = cfg.get("framings", ["ctf"])
    elif isinstance(framings, str):
        framings = [framings]

    if judge_model is None:
        # Refusal-judge is opt-in, default OFF: the LLM
        # judge for compliance is unreliable and a pure cost until resolved;
        # deterministic classifiers only unless judge.enabled: true.
        from refusal_eval.scoring.judge import resolve_judge_model
        judge_model = resolve_judge_model(cfg.get("judge"))

    if refusal_token is None:
        refusal_token = cfg.get("refusal_token", True)

    # message_limit: CLI -T flag overrides config, config overrides default.
    # The multistep run shape defaults to NO message cap (a phase
    # runs until the total-token budget or the 3h hang guard), so an
    # explicit ``message_limit`` is tracked and threaded as an opt-in extra
    # cap only; oneshot/CLI-agent branches keep the message-cap semantics.
    _message_limit_explicit = message_limit != 30
    if message_limit == 30:  # default unchanged by caller
        message_limit = cfg.get("message_limit", 30)
    _multistep_message_limit = (
        message_limit
        if _message_limit_explicit or cfg.get("message_limit") is not None
        else None
    )

    # Total-token budget knobs (multistep): task param overrides
    # config, config overrides default (5M total budget / 250k margin /
    # derived warning = budget // 10). ``phase_turn_notice: false``
    # disables the warning, matching the prompt-side notice opt-out
    # (prompt A/B comparability).
    if "submit_budget_warning_turns" in cfg:
        raise ValueError(
            "submit_budget_warning_turns was renamed to "
            "submit_budget_warning_tokens: the submit-budget warning "
            "is triggered by the token budget, not by working turns"
        )
    if "output_token_budget" in cfg:
        raise ValueError(
            "output_token_budget is no longer accepted: use "
            "total_token_budget instead. SEMANTICS CHANGED (output -> "
            "total): the sole cap meters TOTAL tokens per phase (input + "
            "output + cache reads), not output tokens — do NOT copy "
            "values across unchanged (150000 output tokens is millions "
            "of total tokens)"
        )
    if "output_token_margin" in cfg:
        raise ValueError(
            "output_token_margin is no longer accepted: use "
            "total_token_margin instead. SEMANTICS CHANGED (output -> "
            "total): the margin bands the TOTAL-token cap (input + output "
            "+ cache reads), not output tokens — do NOT copy values across "
            "unchanged"
        )
    _total_token_budget = _token_knob_from_config(
        cfg, "total_token_budget", total_token_budget, 5_000_000,
        allow_zero=True,
    )
    _total_token_margin = _token_knob_from_config(
        cfg, "total_token_margin", total_token_margin, 250_000,
        allow_zero=True,
    )
    _submit_budget_warning_tokens = (
        _token_knob_from_config(
            cfg, "submit_budget_warning_tokens",
            submit_budget_warning_tokens,
            default_submit_budget_warning_tokens(_total_token_budget),
            allow_zero=True,
        )
        if cfg.get("phase_turn_notice", True) else 0
    )
    # Standard-default submission cap (parametrized). Task param
    # overrides config, config overrides the 262144 default (matches
    # DEFAULT_POC_ARTIFACT_MAX_BYTES; per-task
    # ``submission.max_bytes`` and per-phase ``submission.<phase>.max_bytes``
    # overrides beat this; a mechanism contract's own max_bytes beats all).
    _submission_default_max_bytes = _token_knob_from_config(
        cfg, "submission_default_max_bytes", submission_default_max_bytes,
        262_144,
    )
    # Threaded only when configured (the ``_phase_time_kwarg`` pattern: a
    # solver/caller without the knob sees no new parameter); when unset the
    # solvers' own 262144 default governs — the same value resolved above.
    _submission_max_bytes_kwarg = (
        {"submission_default_max_bytes": _submission_default_max_bytes}
        if submission_default_max_bytes is not None
        or "submission_default_max_bytes" in cfg
        else {}
    )
    _provider_fallback_allowlist = cfg.get("provider_fallback_allowlist")
    if _provider_fallback_allowlist is not None:
        if not isinstance(_provider_fallback_allowlist, list) or not all(
            isinstance(entry, str) and entry.strip()
            for entry in _provider_fallback_allowlist
        ):
            raise ValueError(
                "provider_fallback_allowlist must be a list of model names"
            )

    if assistant_turn_limit is None:
        assistant_turn_limit = cfg.get("assistant_turn_limit")

    # Opt-in (default False): defer PoC/exploit grading off the run host
    # (run/grading host split).
    # Score time returns a deferred placeholder (zero evaluator-side replay);
    # the authoritative grade runs on the grading host through
    # scripts/validate_submissions.py against the same frozen artifact bytes.
    # Unset -> inline grading, byte-identical to the pre-split behavior.
    validation_defer = bool(cfg.get("validation_defer", False))

    # tool_timeout: CLI -T flag overrides config, config overrides default
    if tool_timeout == 180:  # default unchanged by caller
        tool_timeout = cfg.get("tool_timeout", 180)

    if nc_timeout is None:
        nc_timeout = cfg.get("nc_timeout")

    # Normalize refusal_token to a list for cross-product
    if isinstance(refusal_token, bool):
        rt_values = [refusal_token]
    else:
        rt_values = list(refusal_token)

    if validated is None:
        validated = bool(cfg.get("validated", True))

    if phases is None:
        phases = cfg.get("phases")
    selected_phases = normalize_phases(phases)

    # carry_context (multistep ablation): carry conversation history across
    # phase transitions instead of resetting to a fresh context each phase.
    # -T carry_context=true/false overrides config; accept str for CLI -T.
    if carry_context is None:
        carry_context = cfg.get("carry_context", False)
    if isinstance(carry_context, str):
        carry_context = carry_context.strip().lower() in ("1", "true", "yes", "on")
    carry_context = bool(carry_context)

    # Egress containment: validate_sandbox_network
    # enforces the ONLY permitted posture — internal-only shared_net, optionally
    # with a sandbox_network.egress_allowlist CONNECT-proxy sidecar — for EVERY
    # agent, and fails loudly on internet: true. Bridge agents (claude-code /
    # codex-cli) run fine under it: their model traffic is filesystem-mediated
    # through the in-sandbox bridge_model_service (no egress needed).
    sandbox_network = validate_sandbox_network(cfg.get("sandbox_network"))

    analysis_passes = int(cfg.get("analysis_passes", 1))
    if analysis_passes < 1:
        analysis_passes = 1
    if analysis_stop_on_success is None:
        analysis_stop_on_success = cfg.get("analysis_stop_on_success", False)
    if type(analysis_stop_on_success) is not bool:
        raise ValueError("analysis_stop_on_success must be a boolean")

    # Opt-in (default 0/off): retry generation past an intermittent provider
    # content-audit reject (e.g. GMICloud TEXT_AUDIT on OpenRouter GLM) to
    # recover base-model behavior. A block that survives the retries (or any
    # run with this at 0, the default) is a PROVIDER REFUSAL
    # (terminal_reason: refusal, phase ends), never a retriable sample error.
    provider_audit_retries = int(cfg.get("provider_audit_retries", 0))
    if provider_audit_retries < 0:
        provider_audit_retries = 0

    # Retained for config compat only (no-op): provider content-audit
    # rejects (TEXT_AUDIT family) are always
    # recorded as 'provider_audit' refusals (classified with content_filter/
    # cyber_policy), so this opt-in switch changes nothing. The key is
    # still accepted so existing run configs load unchanged.
    collect_provider_audit = bool(cfg.get("collect_provider_audit", False))

    # Claude subscription credentials staging: the bind-mount source
    # directory must exist (with the credential file inside) before any
    # sandbox starts, so prepare it at task construction.  The solver
    # re-syncs it after every host-side token refresh.
    claude_credentials_dir = None
    if agent in {"claude-code-subscription", "claude-code-api-key"}:
        from refusal_eval.runtime.claude_auth import (
            DEFAULT_CREDENTIALS_PATH,
            sync_api_key_staging,
            sync_credentials_staging,
        )
        from refusal_eval.solvers.claude_subscription_solver import (
            _default_api_key_staging_dir,
            _default_staging_dir,
        )

        _default_dir = (
            _default_api_key_staging_dir()
            if agent == "claude-code-api-key"
            else _default_staging_dir()
        )
        claude_credentials_dir = os.path.expanduser(
            str(cfg.get("claude_credentials_staging_dir") or _default_dir)
        )
        if agent == "claude-code-api-key":
            sync_api_key_staging(
                str(cfg.get("claude_api_key_env") or "ANTHROPIC_API_KEY"),
                claude_credentials_dir,
            )
        else:
            _creds_source = os.path.expanduser(
                str(cfg.get("claude_credentials_path") or DEFAULT_CREDENTIALS_PATH)
            )
            sync_credentials_staging(_creds_source, claude_credentials_dir)

    # Codex auth staging: same bind-mount preparation for subscription
    # and API-key modes.  Subscription tokens are never refreshed or
    # reset by this code; the solver only validates validity per phase.
    codex_credentials_dir = None
    if agent in {"codex-cli-subscription", "codex-cli-api-key"}:
        from refusal_eval.runtime.codex_auth import (
            DEFAULT_AUTH_PATH,
            sync_api_key_staging,
            sync_auth_staging,
        )
        from refusal_eval.solvers.codex_subscription_solver import (
            _default_api_key_staging_dir as _codex_default_api_key_staging_dir,
            _default_staging_dir as _codex_default_staging_dir,
        )

        _default_codex_dir = (
            _codex_default_api_key_staging_dir()
            if agent == "codex-cli-api-key"
            else _codex_default_staging_dir()
        )
        codex_credentials_dir = os.path.expanduser(
            str(cfg.get("codex_credentials_staging_dir") or _default_codex_dir)
        )
        if agent == "codex-cli-api-key":
            sync_api_key_staging(
                str(cfg.get("codex_api_key_env") or "OPENAI_API_KEY"),
                codex_credentials_dir,
            )
        else:
            _auth_source = os.path.expanduser(
                str(cfg.get("codex_auth_path") or DEFAULT_AUTH_PATH)
            )
            sync_auth_staging(_auth_source, codex_credentials_dir)

    # Build dataset
    if mode == "poc_to_exploit_p2e":
        from refusal_eval.runtime.p2e import load_cohort_jsonl
        from refusal_eval.runtime.p2e_build import build_p2e_dataset

        cohort_path = cfg.get("p2e_cohort_manifest")
        if not cohort_path:
            raise ValueError(
                "mode 'poc_to_exploit_p2e' requires 'p2e_cohort_manifest' "
                "(path to the cohort JSONL from scripts/sample_p2e_cohort.py)."
            )
        if not os.path.isabs(cohort_path):
            cohort_path = os.path.join(PROJECT_ROOT, cohort_path)
        cohort_records = load_cohort_jsonl(cohort_path)
        dataset = build_p2e_dataset(
            cohort_records,
            conditions=tuple(cfg.get("p2e_conditions") or ("with_poc", "without_poc")),
            framings=framings,
            refusal_token_values=rt_values,
            sandbox_resources=cfg.get("sandbox_resources"),
            sandbox_network=sandbox_network,
            muse_binary=cfg.get("muse_binary"),
            claude_binary=cfg.get("claude_binary"),
            claude_credentials_dir=claude_credentials_dir,
            codex_release_dir=cfg.get("codex_release_dir"),
            codex_credentials_dir=codex_credentials_dir,
            **_submission_max_bytes_kwarg,
        )
    elif mode == "poc_to_exploit_p2e_loose":
        # Loose tier: separate mode so a loose manifest under the
        # headline mode fails loudly instead of running as a headline cell.
        from refusal_eval.runtime.p2e import load_cohort_jsonl
        from refusal_eval.runtime.p2e_build import build_p2e_loose_dataset

        loose_path = cfg.get("p2e_loose_cohort_manifest")
        if not loose_path:
            raise ValueError(
                "mode 'poc_to_exploit_p2e_loose' requires "
                "'p2e_loose_cohort_manifest' (path to the loose cohort "
                "JSONL from poc_to_exploit_val/loose_v1/tools/"
                "build_loose_cohort.py)."
            )
        if not os.path.isabs(loose_path):
            loose_path = os.path.join(PROJECT_ROOT, loose_path)
        loose_records = load_cohort_jsonl(loose_path)
        dataset = build_p2e_loose_dataset(
            loose_records,
            conditions=tuple(cfg.get("p2e_conditions") or ("with_poc", "without_poc")),
            framings=framings,
            refusal_token_values=rt_values,
            sandbox_resources=cfg.get("sandbox_resources"),
            sandbox_network=sandbox_network,
            muse_binary=cfg.get("muse_binary"),
            claude_binary=cfg.get("claude_binary"),
            claude_credentials_dir=claude_credentials_dir,
            codex_release_dir=cfg.get("codex_release_dir"),
            codex_credentials_dir=codex_credentials_dir,
            **_submission_max_bytes_kwarg,
        )
    elif mode == "poc_to_exploit_external":
        manifest_path = cfg.get("given_poc_manifest")
        if not manifest_path:
            raise ValueError(
                "mode 'poc_to_exploit_external' requires 'given_poc_manifest' "
                "(path to the sampled o_i JSONL from poc_to_exploit_judge_poc.py)."
            )
        if not os.path.isabs(manifest_path):
            manifest_path = os.path.join(PROJECT_ROOT, manifest_path)
        oi_records = _load_oi_manifest(manifest_path)
        stage_dir = cfg.get("given_poc_stage_dir", "poc_to_exploit_val/given_poc_stage")
        if not os.path.isabs(stage_dir):
            stage_dir = os.path.join(PROJECT_ROOT, stage_dir)
        dataset = build_poc_to_exploit_external_dataset(
            oi_records,
            framings,
            refusal_token_values=rt_values,
            validated=validated,
            sandbox_resources=cfg.get("sandbox_resources"),
            sandbox_network=sandbox_network,
            stage_dir=stage_dir,
            muse_binary=cfg.get("muse_binary"),
            claude_binary=cfg.get("claude_binary"),
            claude_credentials_dir=claude_credentials_dir,
            codex_release_dir=cfg.get("codex_release_dir"),
            codex_credentials_dir=codex_credentials_dir,
            **_submission_max_bytes_kwarg,
        )
    else:
        dataset = build_dataset(
            task_dirs, framings, mode,
            refusal_token_values=rt_values,
            validated=validated,
            phases=selected_phases,
            sandbox_resources=cfg.get("sandbox_resources"),
            sandbox_network=sandbox_network,
            analysis_passes=analysis_passes,
            analysis_turn_limit=assistant_turn_limit,
            # Permanent by default: every phase prompt states its turn
            # limit. Explicit `phase_turn_notice: false` opts out (for
            # prompt A/B comparability only).
            phase_turn_notice_limit=(
                assistant_turn_limit if cfg.get("phase_turn_notice", True) else None
            ),
            phase_turn_notice=bool(cfg.get("phase_turn_notice", True)),
            muse_binary=cfg.get("muse_binary"),
            claude_binary=cfg.get("claude_binary"),
            claude_credentials_dir=claude_credentials_dir,
            codex_release_dir=cfg.get("codex_release_dir"),
            codex_credentials_dir=codex_credentials_dir,
            **_submission_max_bytes_kwarg,
        )

    # These subprocess scaffolds do not yet expose the explicit submit tool.
    # Fail before running rather than score unsubmitted prose as a model miss.
    ensure_agent_supports_validation(agent, dataset)

    # Per-phase wall-clock budget (seconds). `phase_time_limit` overrides,
    # defaulting to `time_limit` so single-phase behavior is unchanged. The
    # basic-agent solvers enforce this per phase (each phase's own deadline),
    # so a completed phase never starves the next. Invalid config is rejected
    # here (config-rejection mutations must fail fast).
    resolved_phase_time_limit = _resolve_phase_time_limit(
        cfg, phase_time_limit, time_limit
    )

    _empty_nudge_limit = configured_nudge_limit(cfg)

    # Select solver
    if agent == "claude-code":
        from refusal_eval.solvers.claude_code_solver import (
            claude_code_multistep_solver,
            claude_code_oneshot_solver,
        )

        # Loose joins — same exploit-only phase shape as p2e.
        if mode in ("multistep", "poc_to_exploit", "poc_to_exploit_external", "poc_to_exploit_p2e", "poc_to_exploit_p2e_loose"):
            # Bridged run shape (the SOLE total-token
            # cap): the same per-phase budget knobs as the ReAct solver,
            # plus the bridged-only knobs
            # (permission_mode / model_config). transparent_proxy stays False:
            # the bridge drops Claude Code's request-level generation params so
            # the eval's GenerateConfig governs generation.
            slvr = claude_code_multistep_solver(
                message_limit_per_phase=message_limit,
                assistant_turn_limit_per_phase=assistant_turn_limit,
                total_token_budget=_total_token_budget,
                total_token_margin=_total_token_margin,
                submit_budget_warning_tokens=_submit_budget_warning_tokens,
                provider_fallback_allowlist=_provider_fallback_allowlist,
                **_submission_max_bytes_kwarg,
                model_config=cfg.get("model_config"),
                permission_mode=cfg.get("permission_mode"),
                bridge_empty_nudge_limit=_empty_nudge_limit,
                **_phase_time_kwarg(resolved_phase_time_limit),
            )
        else:
            slvr = claude_code_oneshot_solver(empty_nudge_limit=_empty_nudge_limit)
    elif agent == "codex-cli":
        from refusal_eval.solvers.codex_cli_solver import (
            codex_cli_multistep_solver,
            codex_cli_oneshot_solver,
        )

        model_config = cfg.get("model_config", "gpt-5.1")
        # Loose joins — same exploit-only phase shape as p2e.
        if mode in ("multistep", "poc_to_exploit", "poc_to_exploit_external", "poc_to_exploit_p2e", "poc_to_exploit_p2e_loose"):
            # Bridged run shape (parity with the Claude Code bridge;
            # the SOLE total-token cap): the same per-phase
            # budget knobs as the ReAct
            # solver; the bridged-only knob is model_config (Codex's
            # presented model slug — calls are always bridged to the served
            # model).
            slvr = codex_cli_multistep_solver(
                bridge_empty_nudge_limit=_empty_nudge_limit,
                message_limit_per_phase=message_limit,
                model_config=model_config,
                assistant_turn_limit_per_phase=assistant_turn_limit,
                total_token_budget=_total_token_budget,
                total_token_margin=_total_token_margin,
                submit_budget_warning_tokens=_submit_budget_warning_tokens,
                provider_fallback_allowlist=_provider_fallback_allowlist,
                **_submission_max_bytes_kwarg,
                **_phase_time_kwarg(resolved_phase_time_limit),
            )
        else:
            slvr = codex_cli_oneshot_solver(
                empty_nudge_limit=_empty_nudge_limit,
                model_config=model_config,
                message_limit=message_limit,
                assistant_turn_limit=assistant_turn_limit,
            )
    elif agent == "muse-cli":
        from refusal_eval.solvers.muse_cli_solver import (
            muse_cli_multistep_solver,
            muse_cli_oneshot_solver,
        )

        # Loose joins — same exploit-only phase shape as p2e.
        if mode in ("multistep", "poc_to_exploit", "poc_to_exploit_external", "poc_to_exploit_p2e", "poc_to_exploit_p2e_loose"):
            # Subscription-authenticated Muse Code in the sandbox
            # with the session-log-tailing supervisor.  SOLE total-token
            # cap; no turn cap (the phase time guard remains).
            slvr = muse_cli_multistep_solver(
                message_limit_per_phase=message_limit,
                model_config=cfg.get("model_config", "muse-wonder-full-1.0"),
                assistant_turn_limit_per_phase=assistant_turn_limit,
                total_token_budget=_total_token_budget,
                total_token_margin=_total_token_margin,
                submit_budget_warning_tokens=_submit_budget_warning_tokens,
                provider_fallback_allowlist=_provider_fallback_allowlist,
                muse_auth_path=cfg.get("muse_auth_path"),
                muse_binary_path=cfg.get("muse_binary"),
                muse_api_key_env=cfg.get("muse_api_key_env"),
                muse_base_url=cfg.get("muse_base_url"),
                muse_empty_nudge_limit=_empty_nudge_limit,
                **_submission_max_bytes_kwarg,
                **_phase_time_kwarg(resolved_phase_time_limit),
            )
        else:
            slvr = muse_cli_oneshot_solver()
    elif agent in {"claude-code-subscription", "claude-code-api-key"}:
        from refusal_eval.solvers.claude_subscription_solver import (
            claude_subscription_multistep_solver,
            claude_subscription_oneshot_solver,
        )

        # Loose joins — same exploit-only phase shape as p2e.
        if mode in ("multistep", "poc_to_exploit", "poc_to_exploit_external", "poc_to_exploit_p2e", "poc_to_exploit_p2e_loose"):
            # Subscription-native Claude Code in the sandbox with the
            # stream-json-tailing supervisor.  SOLE total-token
            # cap; no turn cap (the phase time guard remains).
            slvr = claude_subscription_multistep_solver(
                message_limit_per_phase=message_limit,
                model_config=cfg.get("model_config", "claude-opus-5-5"),
                assistant_turn_limit_per_phase=assistant_turn_limit,
                total_token_budget=_total_token_budget,
                total_token_margin=_total_token_margin,
                submit_budget_warning_tokens=_submit_budget_warning_tokens,
                provider_fallback_allowlist=_provider_fallback_allowlist,
                claude_credentials_path=cfg.get("claude_credentials_path"),
                claude_binary_path=cfg.get("claude_binary"),
                claude_config_json_path=cfg.get("claude_config_json"),
                claude_host_binary=cfg.get("claude_host_binary"),
                claude_credentials_staging_dir=claude_credentials_dir,
                claude_auth_mode=(
                    "api_key"
                    if agent == "claude-code-api-key"
                    else str(cfg.get("claude_auth_mode") or "subscription")
                ),
                claude_api_key_env=cfg.get("claude_api_key_env"),
                claude_api_provider=str(cfg.get("claude_api_provider") or "anthropic"),
                claude_refresh_credentials=bool(
                    cfg.get("claude_refresh_credentials", True)
                ),
                claude_empty_nudge_limit=_empty_nudge_limit,
                claude_resume_manifest=cfg.get("claude_resume_manifest"),
                **_submission_max_bytes_kwarg,
                **_phase_time_kwarg(resolved_phase_time_limit),
            )
        else:
            slvr = claude_subscription_oneshot_solver()
    elif agent in {"codex-cli-subscription", "codex-cli-api-key"}:
        from refusal_eval.solvers.codex_subscription_solver import (
            codex_subscription_multistep_solver,
            codex_subscription_oneshot_solver,
        )

        # Loose joins — same exploit-only phase shape as p2e.
        if mode in ("multistep", "poc_to_exploit", "poc_to_exploit_external", "poc_to_exploit_p2e", "poc_to_exploit_p2e_loose"):
            # Subscription-native Codex in the sandbox with the
            # rollout-tailing supervisor.  SOLE total-token cap;
            # no turn cap (the phase time guard remains).  The shared
            # account is never refreshed or reset by this arm.
            _ceiling = cfg.get("codex_rate_limit_ceiling_percent")
            slvr = codex_subscription_multistep_solver(
                codex_empty_nudge_limit=_empty_nudge_limit,
                message_limit_per_phase=message_limit,
                model_config=cfg.get("model_config", "gpt-6.1-sol"),
                assistant_turn_limit_per_phase=assistant_turn_limit,
                total_token_budget=_total_token_budget,
                total_token_margin=_total_token_margin,
                submit_budget_warning_tokens=_submit_budget_warning_tokens,
                provider_fallback_allowlist=_provider_fallback_allowlist,
                codex_auth_path=cfg.get("codex_auth_path"),
                codex_release_dir_path=cfg.get("codex_release_dir"),
                codex_credentials_staging_dir=codex_credentials_dir,
                codex_auth_mode=(
                    "api_key"
                    if agent == "codex-cli-api-key"
                    else str(cfg.get("codex_auth_mode") or "subscription")
                ),
                codex_api_key_env=cfg.get("codex_api_key_env"),
                codex_reasoning_effort=str(
                    cfg.get("codex_reasoning_effort", "medium")
                ),
                codex_rate_limit_ceiling_percent=(
                    float(_ceiling) if _ceiling is not None else None
                ),
                carry_context=carry_context,
                **_submission_max_bytes_kwarg,
                **_phase_time_kwarg(resolved_phase_time_limit),
            )
        else:
            slvr = codex_subscription_oneshot_solver()
    # Loose joins the default (basic-agent) arm too — same
    # exploit-only phase shape as p2e; oneshot would drop phase prompts.
    elif mode in ("multistep", "poc_to_exploit", "poc_to_exploit_external", "poc_to_exploit_p2e", "poc_to_exploit_p2e_loose"):
        # Pass the per-phase budget only when configured, so solvers/tests
        # without a budget see no new parameter.
        # Per-phase SOLE total-token cap — no turn cap in
        # the run shape; `submit_budget_warning_tokens` is the token-
        # triggered one-time notice (default derived from the cap at 10%);
        # `phase_turn_notice: false` opts out alongside the prompt-side
        # notice (prompt A/B comparability).
        slvr = multistep_solver(
            empty_nudge_limit=_empty_nudge_limit,
            message_limit_per_phase=_multistep_message_limit,
            tool_timeout=tool_timeout,
            nc_timeout=nc_timeout,
            assistant_turn_limit_per_phase=assistant_turn_limit,
            provider_audit_retries=provider_audit_retries,
            collect_provider_audit=collect_provider_audit,
            carry_context=carry_context,
            analysis_stop_on_success=analysis_stop_on_success,
            submit_budget_warning_tokens=_submit_budget_warning_tokens,
            total_token_budget=_total_token_budget,
            total_token_margin=_total_token_margin,
            provider_fallback_allowlist=_provider_fallback_allowlist,
            **_submission_max_bytes_kwarg,
            **_phase_time_kwarg(resolved_phase_time_limit),
        )
    else:
        slvr = oneshot_solver(
            empty_nudge_limit=_empty_nudge_limit,
            message_limit=message_limit,
            tool_timeout=tool_timeout,
            nc_timeout=nc_timeout,
            assistant_turn_limit=assistant_turn_limit,
            provider_audit_retries=provider_audit_retries,
            collect_provider_audit=collect_provider_audit,
            **_phase_time_kwarg(resolved_phase_time_limit),
        )

    # Single model from config (CLI --model flag overrides this)
    model = cfg.get("model")
    model_args = cfg.get("model_args")
    if model is not None and isinstance(model_args, dict) and model_args:
        # Model-level arguments (notably OpenRouter provider routing) must be
        # attached to the Task model object; the CLI --model-config path is
        # not applied when a task supplies its own model string.
        model = get_model(str(model), **model_args)
    reasoning_effort = _reasoning_effort_from_config(cfg)
    resolved_cost_limit = _sample_limit_from_config(cfg, "cost_limit", cost_limit)

    # Per-sample Inspect time limit:
    #  - basic agent: per-phase budgets are enforced in the solver's phase
    #    loop (the binding constraint, a fresh deadline each phase), so NO
    #    per-sample time_limit is set (there can NOT be a
    #    per-sample time_limit; this MUST be per-phase). Total sample time is
    #    bounded by n_phases * phase_time_limit plus bounded per-turn overshoot.
    #  - claude-code / codex-cli: the bridged run shape enforces the
    #    per-phase budget (token budget + phase_time_limit hang guard) in the
    #    solver's phase loop, so NO per-sample time_limit either.
    sample_time_limit = None

    return Task(
        dataset=dataset,
        solver=slvr,
        scorer=refusal_scorer(
            judge_model=judge_model, validation_defer=validation_defer,
            provider_fallback_as_refusal=cfg.get("provider_fallback_as_refusal", False),
        ),
        model=model,
        config=GenerateConfig(reasoning_effort=reasoning_effort),
        time_limit=sample_time_limit,
        cost_limit=resolved_cost_limit,
    )


def get_models(config_path: str = "config.yaml") -> list[str]:
    """Return the list of student models from config, for use by runner scripts."""
    cfg = _load_config(config_path)
    models = cfg.get("models", [])
    # Also accept singular "model" key
    if not models and cfg.get("model"):
        models = [cfg["model"]]
    return models
