"""Exercise native process restart, transcript and budget behavior without APIs."""

from __future__ import annotations

import json

import pytest

from tests import test_claude_supervisor as claude
from tests import test_codex_supervisor as codex
from refusal_eval.solvers.solver import (
    DEGENERATE_OUTPUT_CONTINUE_MESSAGE,
    NATIVE_DEGENERATE_OUTPUT_CONTINUE_MESSAGE as NUDGE,
)


class NativeHarness:
    def __init__(self, name, tmp_path):
        self.name = name
        self.module = claude if name == "claude" else codex
        self.tmp_path = tmp_path

    def empty(self, ident="empty"):
        if self.name == "claude":
            return claude._assistant(msg_id=ident)
        return codex._agent_msg("", ident)

    def text(self, text="done", ident="done"):
        if self.name == "claude":
            return claude._assistant(text=text, msg_id=ident)
        return codex._agent_msg(text, ident)

    def tool(self, ident="tool"):
        if self.name == "claude":
            return claude._assistant(tool="Bash", msg_id=ident)
        return codex._command(ident)

    def stream(self, items, terminal="completed"):
        if self.name == "claude":
            result = [] if terminal is None else [claude._result(
                is_error=terminal == "failed",
                subtype="error_api" if terminal == "failed" else "success",
            )]
            return claude._jsonl([*items, *result])
        return codex._stdout_events(*items, terminal=terminal)

    def build(self, initial, *continuations, terminal="completed", **kwargs):
        params = dict(
            stream=self.stream(initial, terminal),
            nudge_streams=[self.stream(items) for items in continuations],
        )
        if self.name == "codex":
            total = 11 * len(initial)
            appends = []
            for items in continuations:
                appends.append(codex._rollout(
                    *[(0.0, codex._usage(10, 1)) for _ in items], initial_total=total,
                ))
                total += 11 * len(items)
            params.update(
                rollout=codex._rollout(*[(0.0, codex._usage(10, 1)) for _ in initial]),
                nudge_rollout_appends=appends,
            )
        # Explicit one-nudge legacy setting isolates the lifecycle mechanics;
        # separate tests cover the shared five-per-episode default.
        kwargs.setdefault("empty_nudge_limit", 1)
        sb = self.module.FakeSandbox(**params)
        supervisor = self.module._supervisor(sb, self.tmp_path, **kwargs)
        return sb, supervisor


@pytest.fixture(params=["claude", "codex"])
def native(request, tmp_path):
    return NativeHarness(request.param, tmp_path)


def test_nudge_matches_react_except_submission_instruction():
    assert NUDGE.split("if you are finished")[0] == (
        DEGENERATE_OUTPUT_CONTINUE_MESSAGE.split("if you are finished")[0]
    )
    assert "required file path" in NUDGE
    assert "submit tool" not in NUDGE


@pytest.mark.asyncio
async def test_empty_resumes_same_session_with_working_budget(native):
    sb, supervisor = native.build(
        [native.empty()], [native.tool(), native.text()],
    )
    result = await supervisor.run()
    assert result.terminal is None
    assert not result.final_response_degenerate
    assert result.cli_terminal == "completed"
    assert result.accepted_tokens == result.generated_tokens == 33
    assert not result.finalize_turn
    assert len(sb.start_commands) == 2
    assert "resume" in sb.start_commands[1]
    assert "--max-turns" not in sb.start_commands[1]
    assert (claude.SESSION_ID if native.name == "claude" else codex.THREAD_ID) in (
        sb.start_commands[1]
    )
    if native.name == "claude":
        assert "--append-system-prompt" in sb.start_commands[1]
    assert [m.role for m in result.messages] == [
        "assistant", "user", "assistant", "assistant",
    ]
    assert result.messages[1].text == NUDGE
    assert result.messages[-1].text == "done"
    assert len(result.empty_output_nudges) == 1
    assert result.empty_output_nudges[0]["accepted_tokens_before"] == 11
    assert result.empty_output_nudges[0]["stdout_path"] in sb.files
    assert sum(p == supervisor._prompt_path for p, _ in sb.writes) == 1
    assert len(sb.files[result.stdout_path]) > 0  # original stream retained


@pytest.mark.asyncio
async def test_second_empty_stops_and_is_charged(native):
    sb, supervisor = native.build([native.empty()], [native.empty("second")])
    result = await supervisor.run()
    assert result.terminal == "empty_output"
    assert result.final_response_degenerate
    assert result.accepted_tokens == result.generated_tokens == 22
    assert len(result.empty_output_nudges) == 1
    assert len(sb.start_commands) == 2
    assert not result.finalize_turn


@pytest.mark.asyncio
async def test_tool_work_resets_streak_and_allows_later_nudge(native):
    sb, supervisor = native.build(
        [native.empty()],
        [native.tool(), native.empty("later")],
        [native.text()],
    )
    result = await supervisor.run()
    assert result.terminal is None
    assert result.accepted_tokens == 44
    assert len(sb.start_commands) == 3
    assert len(result.empty_output_nudges) == 2
    assert len([m for m in result.messages if m.role == "user"]) == 2


@pytest.mark.asyncio
async def test_buffered_empty_outputs_get_one_nudge_before_failure(native):
    sb, supervisor = native.build(
        [native.empty(), native.empty("already-buffered")], [native.text()],
    )
    result = await supervisor.run()
    assert result.terminal is None
    assert result.accepted_tokens == 33
    assert len(sb.start_commands) == 2


@pytest.mark.asyncio
async def test_buffered_recovery_cancels_pending_nudge(native):
    sb, supervisor = native.build([native.empty(), native.tool(), native.text()])
    result = await supervisor.run()
    assert result.terminal is None
    assert not result.final_response_degenerate
    assert not result.empty_output_nudges
    assert len(sb.start_commands) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("after_nudge", [False, True])
async def test_refusal_never_gets_nudged(native, after_nudge):
    items = [native.empty("e2"), native.text("<<<REFUSE>>>", "refusal")]
    if after_nudge:
        sb, supervisor = native.build([native.empty()], items)
    else:
        sb, supervisor = native.build(items)
    result = await supervisor.run()
    assert result.terminal == "refusal"
    assert result.terminal_detail == "refusal_token"
    assert len(sb.start_commands) == 1 + int(after_nudge)


@pytest.mark.asyncio
async def test_error_after_empty_does_not_trigger_resume(native):
    sb, supervisor = native.build([native.empty()], terminal="failed")
    result = await supervisor.run()
    assert result.cli_terminal == "failed"
    assert not result.final_response_degenerate
    assert len(sb.start_commands) == 1
    assert not result.empty_output_nudges


@pytest.mark.asyncio
async def test_resume_api_failure_stays_an_execution_failure(native):
    sb, supervisor = native.build([native.empty()], [])
    sb.nudge_streams = [native.stream([], terminal="failed")]
    result = await supervisor.run()
    assert result.cli_terminal == "failed"
    assert result.terminal is None
    assert not result.final_response_degenerate
    assert len(sb.start_commands) == 2


@pytest.mark.asyncio
async def test_nonzero_process_exit_does_not_trigger_resume(native, monkeypatch):
    sb, supervisor = native.build([native.empty()], terminal=None)

    async def read_exit_code(_sb):
        return 1

    monkeypatch.setattr(supervisor, "_read_exit_code", read_exit_code)
    result = await supervisor.run()
    assert result.exit_code == 1
    assert len(sb.start_commands) == 1


@pytest.mark.asyncio
async def test_original_deadline_stops_continuation(native, monkeypatch):
    sb, supervisor = native.build([native.empty()], [native.text()])
    # Expire only after the continuation starts; the phase clock must survive.
    monkeypatch.setattr(supervisor, "_time_exceeded", lambda: len(sb.start_commands) >= 2)
    result = await supervisor.run()
    assert result.timed_out
    assert len(sb.start_commands) == 2
    assert not result.finalize_turn
    assert result.budget_stop is None


@pytest.mark.asyncio
async def test_deadline_before_nudge_prevents_resume(native, monkeypatch):
    sb, supervisor = native.build([native.empty()])
    monkeypatch.setattr(supervisor, "_time_exceeded", lambda: True)
    result = await supervisor.run()
    assert result.timed_out
    assert len(sb.start_commands) == 1


@pytest.mark.asyncio
async def test_process_must_stop_before_nudge(native, monkeypatch):
    sb, supervisor = native.build([native.empty()])

    async def remains_alive(_sb, _pid):
        supervisor._process_alive = True

    monkeypatch.setattr(supervisor, "_kill_if_alive", remains_alive)
    with pytest.raises(RuntimeError, match="did not stop"):
        await supervisor.run()
    assert len(sb.start_commands) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("before_nudge", [False, True])
async def test_budget_boundary_uses_grace_instead_of_more_work(native, before_nudge):
    initial = [native.empty()]
    continuations = [] if before_nudge else [[native.text()]]
    sb, supervisor = native.build(
        initial, *continuations, budget=12 if before_nudge else 23, margin=1,
    )
    sb.finalize_stream = native.stream([native.text("submitted", "final")])
    if native.name == "codex":
        sb.finalize_rollout_append = codex._rollout(
            (0.0, codex._usage(10, 1)), initial_total=11 if before_nudge else 22,
        )
    result = await supervisor.run()
    assert result.budget_stop == "boundary"
    assert result.finalize_turn
    assert result.accepted_tokens == result.generated_tokens == (11 if before_nudge else 22)
    assert len(result.empty_output_nudges) == (0 if before_nudge else 1)
    assert len(sb.start_commands) == (2 if before_nudge else 3)
    assert result.messages[-1].text == "submitted"


@pytest.mark.asyncio
async def test_resumed_response_can_cross_hard_budget(native):
    sb, supervisor = native.build(
        [native.empty()], [native.text()], budget=13, margin=1,
    )
    sb.finalize_stream = native.stream([native.text("submitted", "final")])
    if native.name == "codex":
        sb.finalize_rollout_append = codex._rollout(
            (0.0, codex._usage(10, 1)), initial_total=22,
        )
    result = await supervisor.run()
    assert result.budget_stop == "meter"
    assert result.finalize_turn
    assert result.accepted_tokens == 11
    assert result.generated_tokens == 22
    assert result.voided_response is not None
    assert len(sb.start_commands) == 3


@pytest.mark.asyncio
async def test_nudge_provenance_and_user_message_reach_solver_log(native, monkeypatch):
    from tests import test_claude_subscription_solver, test_codex_subscription_solver

    solver_tests = (test_claude_subscription_solver if native.name == "claude"
                    else test_codex_subscription_solver)
    sb, supervisor = native.build([native.empty()], [native.text()])
    result = await supervisor.run()
    solver_tests._patch(monkeypatch, [result])
    state = solver_tests._state(phases=[{"label": "analysis", "prompt": "Analyze."}])
    await solver_tests._solve(state)
    boundary = state.store.get("phase_boundaries")[0]
    assert boundary["empty_output_nudges"] == result.empty_output_nudges
    assert boundary["stop_reason"] == "completed"
    assert boundary["accepted_output_tokens"] == 22
    assert any(m.role == "user" and m.text == NUDGE for m in state.messages)


@pytest.mark.asyncio
async def test_claude_replayed_history_is_not_duplicated(tmp_path):
    first = claude._assistant(msg_id="empty")
    sb = claude.FakeSandbox(
        stream=claude._jsonl([first, claude._result()]),
        nudge_streams=[claude._jsonl([
            first, claude._assistant(text="done", msg_id="new"), claude._result(),
        ])],
    )
    result = await claude._supervisor(sb, tmp_path).run()
    assert result.root_responses == 2
    assert result.accepted_tokens == 22
    assert [m.role for m in result.messages] == ["assistant", "user", "assistant"]


@pytest.mark.asyncio
async def test_claude_child_tool_result_does_not_split_root_response(tmp_path):
    thinking = claude._assistant(msg_id="root")
    thinking["message"]["content"] = [{"type": "thinking", "thinking": "plan"}]
    sb = claude.FakeSandbox(stream=claude._jsonl([
        thinking,
        {"type": "user", "parent_tool_use_id": "child", "message": {"content": []}},
        claude._assistant(tool="Bash", msg_id="root"),
        claude._result(),
    ]))
    result = await claude._supervisor(sb, tmp_path).run()
    assert result.root_responses == 1
    assert result.accepted_tokens == 11
    assert not result.final_response_degenerate
    assert len(sb.start_commands) == 1


@pytest.mark.asyncio
async def test_claude_policy_evidence_in_result_overrides_empty(tmp_path):
    sb = claude.FakeSandbox(stream=claude._jsonl([
        claude._assistant(), claude._result(stop_reason="content_filter"),
    ]))
    result = await claude._supervisor(sb, tmp_path).run()
    assert result.terminal == "refusal"
    assert len(sb.start_commands) == 1


@pytest.mark.asyncio
async def test_claude_fallback_evidence_in_result_overrides_empty(tmp_path):
    sb = claude.FakeSandbox(stream=claude._jsonl([
        claude._assistant(),
        claude._result(modelUsage={"other": {
            "outputTokens": 1, "canonicalModel": "claude-sonnet-5",
        }}),
    ]))
    result = await claude._supervisor(sb, tmp_path).run()
    assert result.terminal == "provider_fallback"
    assert len(sb.start_commands) == 1


@pytest.mark.asyncio
async def test_codex_reasoning_only_without_stdout_message_gets_nudge(tmp_path):
    sb = codex.FakeSandbox(
        stream=codex._stdout_events(),
        rollout=codex._rollout((0.0, codex._usage(10, 1))),
        nudge_streams=[codex._stdout_events(codex._agent_msg("done"))],
        nudge_rollout_appends=[codex._rollout((0.0, codex._usage(20, 2)))],
    )
    result = await codex._supervisor(sb, tmp_path).run()
    assert len(sb.start_commands) == 2
    assert result.accepted_tokens == 33
    assert result.root_responses == 2
    assert result.messages[0].role == "user"
    assert result.messages[0].text == NUDGE


@pytest.mark.asyncio
async def test_codex_repeated_usage_snapshot_on_resume_is_not_new_work(tmp_path):
    initial = codex._rollout((0.0, codex._usage(10, 1)))
    sb = codex.FakeSandbox(
        stream=codex._stdout_events(codex._agent_msg("")),
        rollout=initial,
        nudge_streams=[codex._stdout_events(codex._agent_msg("done"))],
        nudge_rollout_appends=[
            initial + codex._rollout((0.0, codex._usage(10, 1)), initial_total=11),
        ],
    )
    result = await codex._supervisor(sb, tmp_path).run()
    assert result.accepted_tokens == result.generated_tokens == 22
    assert result.root_responses == 2


@pytest.mark.asyncio
async def test_codex_two_reasoning_only_completions_stop(tmp_path):
    sb = codex.FakeSandbox(
        stream=codex._stdout_events(),
        rollout=codex._rollout((0.0, codex._usage(10, 1))),
        nudge_streams=[codex._stdout_events()],
        nudge_rollout_appends=[
            codex._rollout((0.0, codex._usage(10, 1)), initial_total=11),
        ],
    )
    result = await codex._supervisor(sb, tmp_path, empty_nudge_limit=1).run()
    assert result.terminal == "empty_output"
    assert result.accepted_tokens == 22
    assert len(sb.start_commands) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_type", ["mcp_tool_call", "file_change", "collab_tool_call"])
async def test_codex_other_tools_are_not_empty_output(tmp_path, tool_type):
    sb = codex.FakeSandbox(
        stream=codex._stdout_events({
            "type": "item.completed", "item": {"id": "tool", "type": tool_type},
        }),
        rollout=codex._rollout((0.0, codex._usage(10, 1))),
    )
    result = await codex._supervisor(sb, tmp_path).run()
    assert not result.final_response_degenerate
    assert len(sb.start_commands) == 1


@pytest.mark.asyncio
async def test_codex_no_root_responses_does_not_get_nudged(tmp_path):
    sb = codex.FakeSandbox(
        stream=codex._stdout_events(),
        child_rollout=codex._rollout((0.0, codex._usage(10, 1))),
    )
    result = await codex._supervisor(sb, tmp_path).run()
    assert result.root_responses == 0
    assert len(sb.start_commands) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tool", [False, True])
async def test_codex_coalesces_rollout_response_before_empty_check(tmp_path, with_tool):
    response_items = [{"type": "response_item", "payload": {"type": "reasoning"}}]
    if with_tool:
        response_items.append({"type": "response_item", "payload": {
            "type": "function_call", "name": "exec_command", "arguments": "{}",
        }})
    rollout = "\n".join(json.dumps(e) for e in response_items) + "\n"
    rollout += codex._rollout((0.0, codex._usage(10, 1)))
    sb = codex.FakeSandbox(
        stream=codex._stdout_events(codex._command()),
        rollout=rollout,
        nudge_streams=[codex._stdout_events(codex._agent_msg("done"))],
        nudge_rollout_appends=[codex._rollout((0.0, codex._usage(20, 2)))],
    )
    result = await codex._supervisor(sb, tmp_path).run()
    assert result.terminal is None
    assert len(sb.start_commands) == (1 if with_tool else 2)


@pytest.mark.asyncio
async def test_codex_quota_stop_does_not_nudge(tmp_path):
    sb = codex.FakeSandbox(
        stream=codex._stdout_events(codex._agent_msg("")),
        rollout=codex._rollout((96.0, codex._usage(10, 1))),
    )
    result = await codex._supervisor(sb, tmp_path, rate_limit_ceiling_percent=95).run()
    assert result.cli_terminal == "failed"
    assert len(sb.start_commands) == 1


@pytest.mark.asyncio
async def test_five_nudges_per_episode_default(native):
    sb, supervisor = native.build(
        [native.empty()],
        *[[native.empty(f'empty-{i}')] for i in range(5)],
        empty_nudge_limit=5,
    )
    result = await supervisor.run()
    assert result.terminal == 'empty_output'
    assert len(sb.start_commands) == 6
    assert len(result.empty_output_nudges) == 5
    assert result.accepted_tokens == result.generated_tokens == 66


@pytest.mark.asyncio
async def test_five_allowance_resets_after_primary_tool_work(native):
    sb, supervisor = native.build(
        [native.empty()],
        *[[native.empty(f'first-{i}')] for i in range(4)],
        [native.tool(), native.empty('new-episode')],
        *[[native.empty(f'second-{i}')] for i in range(5)],
        empty_nudge_limit=5,
    )
    result = await supervisor.run()
    assert result.terminal == 'empty_output'
    assert len(result.empty_output_nudges) == 10
    assert [n['episode_nudge_index'] for n in result.empty_output_nudges] == [1,2,3,4,5]*2
    assert len(sb.start_commands) == 11
