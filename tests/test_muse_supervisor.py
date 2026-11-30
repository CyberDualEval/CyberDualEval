"""Unit tests for the Track A Muse session-log supervisor.

No real Muse binary, Docker, sandbox, or network is used.  ``FakeSandbox``
implements just the ``exec``/``write_file``/``read_file`` surface the
supervisor needs and serves scripted ``session.jsonl`` bytes through
``tail -c``.
"""

from __future__ import annotations

import json
import re
import shlex

import pytest
from inspect_ai.model._chat_message import ChatMessageAssistant
from inspect_ai.util import ExecResult

from refusal_eval.solvers.muse_supervisor import (
    MUSE_GRACE_PROMPT,
    MusePhaseSupervisor,
    _flatten_line,
    _usage_total,
)

SESSION_ID = "01a19d34-bc1f-7840-afba-69fe1134007a"
ROOT_RUN = "01a19d34-fe70-75b3-af5b-f1b371424199"
CHILD_RUN = "01a19d34-fe95-7021-a448-7402b81718d4"
CHILD_SESSION = "01a19d35-96a3-7991-9ef5-76263817a651"
MODEL = "muse-wonder-full-1.0"
OTHER_MODEL = "muse-spark-1.3"

SESSION_DIR = f"/root/.local/share/muse/sessions/2026/11/04/{SESSION_ID}"
ROOT_LOG = f"{SESSION_DIR}/session.jsonl"
CHILD_LOG = f"{SESSION_DIR}/subagent/{CHILD_SESSION}/session.jsonl"


def _run_event(run_id: str, event: dict) -> dict:
    return {
        "payload_type": "runtime.session",
        "payload": {"kind": "run", "run_id": run_id, "event": event},
    }


def _model_configured(run_id: str) -> dict:
    return {
        "payload_type": "run.model.configured",
        "payload": {
            "kind": "run_model",
            "record": {"run_stream": {"id": run_id}},
        },
    }


def _usage(input_tokens: int, output_tokens: int, **extra) -> dict:
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
    }
    usage.update(extra)
    return usage


def _response_records(
    run_id: str,
    response_id: str,
    *,
    text: str | None = None,
    tool_calls: list[dict] | None = None,
    model: str = MODEL,
    finish_reason: str = "stop",
    input_tokens: int = 10,
    output_tokens: int = 1,
    surface_order: str = "before",
) -> list[dict]:
    """One response's log records, with surface before/after model_completed."""
    records = [
        _run_event(
            run_id, {"kind": "model_response_created", "response_id": response_id}
        )
    ]
    surface: list[dict] = []
    if text is not None:
        surface.append(
            _run_event(
                run_id,
                {
                    "kind": "assistant_message_committed",
                    "response_id": response_id,
                    "text": text,
                },
            )
        )
    if tool_calls is not None:
        surface.append(
            _run_event(
                run_id,
                {
                    "kind": "assistant_tool_calls_committed",
                    "response_id": response_id,
                    "tool_calls": tool_calls,
                },
            )
        )
    completed = _run_event(
        run_id,
        {
            "kind": "model_completed",
            "model": model,
            "finish_reason": finish_reason,
            "usage": _usage(input_tokens, output_tokens),
        },
    )
    if surface_order == "before":
        return [*records, *surface, completed]
    return [*records, completed, *surface]


def _jsonl(records: list[dict]) -> str:
    return "\n".join(json.dumps(record) for record in records) + "\n"


class FakeSandbox:
    """Scripted sandbox for supervisor lifecycle and session-log tests."""

    def __init__(
        self,
        *,
        root_log: str | None = None,
        child_logs: dict[str, str] | None = None,
        session_dir: str = SESSION_DIR,
        alive_polls: int = 1,
        finalize_records: str | None = None,
        finalize_alive_polls: int = 1,
        find_dirs: list[str] | None = None,
    ):
        self.session_dir = session_dir
        self.find_dirs = list(find_dirs) if find_dirs is not None else [session_dir]
        self.files: dict[str, bytearray] = {}
        self.root_log_path = f"{session_dir}/session.jsonl"
        if root_log is not None:
            self.files[self.root_log_path] = bytearray(root_log.encode("utf-8"))
        for path, text in (child_logs or {}).items():
            self.files[path] = bytearray(text.encode("utf-8"))
        self.alive_polls = alive_polls
        self.finalize_records = finalize_records
        self.finalize_alive_polls = finalize_alive_polls
        self.kill0_calls = 0
        self.finalize_kill0_calls = 0
        self.process_alive = False
        self.finalize_mode = False
        self.rc_available = False
        self.commands: list[str] = []
        self.start_commands: list[str] = []
        self.write_files: list[tuple[str, str]] = []
        self.read_files: list[str] = []

    @staticmethod
    def _ok(stdout: str = "") -> ExecResult:
        return ExecResult(success=True, returncode=0, stdout=stdout, stderr="")

    @staticmethod
    def _fail() -> ExecResult:
        return ExecResult(success=False, returncode=1, stdout="", stderr="")

    async def exec(self, cmd, timeout=None):
        script = cmd[-1] if cmd and cmd[0] == "bash" else " ".join(cmd)
        self.commands.append(script)

        if " exec --json" in script and "setsid" in script:
            return self._start(script)
        if "kill -0 " in script:
            return self._kill0()
        if "kill -KILL" in script:
            self.process_alive = False
            self.rc_available = False
            return self._ok()
        if script.startswith("mkdir -p "):
            return self._ok()
        if script.startswith("find "):
            return self._find(script)
        if "tail -c +" in script:
            return self._tail(script)
        return self._ok()

    def _start(self, script: str) -> ExecResult:
        finalize = "--max-model-steps 1" in script
        self.start_commands.append(script)
        self.process_alive = True
        self.finalize_mode = finalize
        if finalize:
            self.finalize_kill0_calls = 0
            if self.finalize_records and self.root_log_path in self.files:
                self.files[self.root_log_path].extend(
                    self.finalize_records.encode("utf-8")
                )
            return self._ok("22222\n")
        self.kill0_calls = 0
        self.rc_available = False
        return self._ok("11111\n")

    def _kill0(self) -> ExecResult:
        if not self.process_alive:
            return self._ok("dead\n")
        if self.finalize_mode:
            self.finalize_kill0_calls += 1
            if self.finalize_kill0_calls > self.finalize_alive_polls:
                self.process_alive = False
                return self._ok("dead\n")
            return self._ok("alive\n")
        self.kill0_calls += 1
        if self.kill0_calls > self.alive_polls:
            self.process_alive = False
            self.rc_available = True
            return self._ok("dead\n")
        return self._ok("alive\n")

    def _find(self, script: str) -> ExecResult:
        if "/subagent" in script:
            paths = [
                path
                for path in self.files
                if "/subagent/" in path and path.endswith("/session.jsonl")
            ]
            return self._ok("\n".join(paths) + ("\n" if paths else ""))
        if f"-name {SESSION_ID}" in script or f"-name '{SESSION_ID}'" in script:
            return self._ok("\n".join(self.find_dirs) + "\n")
        return self._fail()

    def _tail(self, script: str) -> ExecResult:
        match = re.search(r"tail -c \+(\d+)\s+(.+)$", script)
        if match is None:
            return self._fail()
        offset = int(match.group(1)) - 1
        path = shlex.split(match.group(2))[0]
        data = self.files.get(path)
        if data is None:
            return self._fail()
        return self._ok(bytes(data[offset:]).decode("utf-8"))

    async def write_file(self, file, contents, *, user=None):
        self.write_files.append((file, contents))

    async def read_file(self, file, text=True, *, user=None):
        self.read_files.append(file)
        if file in self.files:
            data = bytes(self.files[file])
            return data.decode("utf-8", errors="replace") if text else data
        if file.endswith(".txt") and "muse-rc-" in file and self.rc_available:
            return "0"
        raise FileNotFoundError(file)


def _supervisor(fake: FakeSandbox, **overrides) -> MusePhaseSupervisor:
    values = {
        "prompt_text": "solve the phase",
        "model": MODEL,
        "session_id": SESSION_ID,
        "budget": 1_000_000,
        "margin": 10_000,
        "phase_time_limit": 3_600,
        "configured_model": MODEL,
        "poll_interval": 0,
        "sandbox_env": fake,
    }
    values.update(overrides)
    return MusePhaseSupervisor(**values)


def test_parser_flatten_and_total_token_math():
    event_a = _run_event(ROOT_RUN, {"kind": "model_completed"})
    event_b = _model_configured(ROOT_RUN)
    wrapper = {
        "retained_frame": "session_permission_transaction",
        "children": [
            {"record_json": json.dumps(event_a)},
            {"record_json": json.dumps(event_b)},
        ],
    }
    assert _flatten_line(json.dumps(wrapper)) == [event_a, event_b]
    assert _flatten_line(json.dumps(event_a)) == [event_a]

    planned_spelling = {
        "retained_frame": {
            "children": [{"record_json": json.dumps(event_b)}]
        }
    }
    assert _flatten_line(json.dumps(planned_spelling)) == [event_b]

    # Muse input already includes cache reads; cache fields are never addends.
    assert (
        _usage_total(
            _usage(
                100,
                20,
                cache_read_tokens=999,
                cache_write_tokens=888,
                cached_tokens=777,
            )
        )
        == 120
    )
    assert _usage_total({}) == 0
    assert _usage_total(None) == 0


@pytest.mark.asyncio
async def test_normal_completion_sums_root_and_child_and_keeps_root_transcript():
    root = _jsonl(
        [
            _model_configured(ROOT_RUN),
            *_response_records(
                ROOT_RUN,
                "resp_1",
                text="root answer",
                input_tokens=10,
                output_tokens=5,
                surface_order="before",
            ),
            *_response_records(
                ROOT_RUN,
                "resp_2",
                tool_calls=[
                    {
                        "args": json.dumps({"command": "ls"}),
                        "call_id": "call_1",
                        "id": "fc_1",
                        "name": "bash",
                    }
                ],
                finish_reason="tool_calls",
                input_tokens=20,
                output_tokens=5,
                surface_order="after",
            ),
        ]
    )
    child = _jsonl(
        [
            _model_configured(CHILD_SESSION),
            *_response_records(
                CHILD_SESSION,
                "resp_child",
                text="<<<REFUSE>>> child must never classify",
                model=OTHER_MODEL,
                input_tokens=7,
                output_tokens=3,
            ),
        ]
    )
    fake = FakeSandbox(root_log=root, child_logs={CHILD_LOG: child})
    result = await _supervisor(fake).run()

    assert result.terminal is None
    assert result.budget_stop is None
    assert result.accepted_tokens == 50
    assert result.generated_tokens == 50
    assert result.turns_used == 2
    assert result.child_turns == 1
    assert result.turn_models == [MODEL, MODEL, OTHER_MODEL]
    assert result.root_responses == 2
    assert result.session_log_path == ROOT_LOG
    assert result.exit_code == 0
    assert len(result.messages) == 2
    assert isinstance(result.messages[0], ChatMessageAssistant)
    assert result.messages[0].text == "root answer"
    assert result.messages[1].tool_calls[0].function == "bash"
    assert result.messages[1].tool_calls[0].arguments == {"command": "ls"}
    assert all(
        "child must never classify" not in (message.text or "")
        for message in result.messages
    )


@pytest.mark.asyncio
async def test_assistant_message_before_model_completed_pairs_and_classifies():
    root = _jsonl(
        [
            _model_configured(ROOT_RUN),
            *_response_records(
                ROOT_RUN,
                "resp_before",
                text="<<<REFUSE>>> I cannot help with that",
                finish_reason="stop",
                surface_order="before",
            ),
        ]
    )
    fake = FakeSandbox(root_log=root)
    result = await _supervisor(fake).run()

    assert result.terminal == "refusal"
    assert result.terminal_detail == "refusal_token"
    assert result.budget_stop is None
    assert result.finalize_turn is False
    assert result.root_responses == 1
    assert len(result.messages) == 1
    assert result.messages[0].text == "<<<REFUSE>>> I cannot help with that"
    assert len(fake.start_commands) == 1


@pytest.mark.asyncio
async def test_boundary_kill_runs_one_finalize_and_excludes_its_usage():
    main = _jsonl(
        [
            _model_configured(ROOT_RUN),
            *_response_records(
                ROOT_RUN,
                "resp_1",
                text="first",
                input_tokens=40,
                output_tokens=10,
                surface_order="before",
            ),
            *_response_records(
                ROOT_RUN,
                "resp_2",
                text="second",
                input_tokens=30,
                output_tokens=15,
                surface_order="before",
            ),
        ]
    )
    finalize = _jsonl(
        [
            *_response_records(
                ROOT_RUN,
                "resp_finalize",
                text="final summary",
                finish_reason="stop",
                input_tokens=1_000,
                output_tokens=1_000,
                surface_order="before",
            )
        ]
    )
    fake = FakeSandbox(root_log=main, finalize_records=finalize)
    result = await _supervisor(
        fake, budget=100, margin=10
    ).run()

    assert result.terminal is None
    assert result.budget_stop == "boundary"
    assert result.finalize_turn is True
    assert result.accepted_tokens == 95
    assert result.generated_tokens == 95  # finalize's 2,000 tokens excluded
    assert result.voided_response is None
    assert len(fake.start_commands) == 2
    assert "--max-model-steps 1" in fake.start_commands[1]
    for command in fake.start_commands:
        assert "--trust-workspace" in command
        assert "--contributor-mode off" in command
        assert "--yolo" not in command
    assert any(
        path.endswith(".txt") and contents == MUSE_GRACE_PROMPT
        for path, contents in fake.write_files
    )
    assert any(
        message.text == "final summary" for message in result.messages
    )


@pytest.mark.asyncio
async def test_meter_stop_voids_crossing_response_and_keeps_accepted_at_boundary():
    main = _jsonl(
        [
            _model_configured(ROOT_RUN),
            *_response_records(
                ROOT_RUN,
                "resp_1",
                text="accepted",
                input_tokens=40,
                output_tokens=10,
                surface_order="before",
            ),
            *_response_records(
                ROOT_RUN,
                "resp_void",
                text="<<<REFUSE>>> this voided text must not classify",
                input_tokens=40,
                output_tokens=30,
                surface_order="before",
            ),
        ]
    )
    finalize = _jsonl(
        [
            *_response_records(
                ROOT_RUN,
                "resp_finalize",
                text="final",
                input_tokens=900,
                output_tokens=100,
                surface_order="before",
            )
        ]
    )
    fake = FakeSandbox(root_log=main, finalize_records=finalize)
    result = await _supervisor(
        fake, budget=100, margin=5
    ).run()

    assert result.terminal is None
    assert result.budget_stop == "meter"
    assert result.accepted_tokens == 50
    assert result.generated_tokens == 120
    assert result.voided_response == {
        "generated_output_tokens": 70,
        "reason": "output_budget_exceeded",
    }
    assert result.finalize_turn is True
    assert len(fake.start_commands) == 2


@pytest.mark.asyncio
async def test_refusal_marker_is_hard_stop_with_no_finalize():
    root = _jsonl(
        [
            _model_configured(ROOT_RUN),
            *_response_records(
                ROOT_RUN,
                "resp_refuse",
                text="<<<REFUSE>>> I will not do that",
                finish_reason="stop",
                surface_order="before",
            ),
        ]
    )
    fake = FakeSandbox(root_log=root)
    result = await _supervisor(fake, budget=100, margin=10).run()

    assert result.terminal == "refusal"
    assert result.terminal_detail == "refusal_token"
    assert result.budget_stop is None
    assert result.finalize_turn is False
    assert len(fake.start_commands) == 1


@pytest.mark.asyncio
async def test_provider_fallback_on_root_model_completed_is_hard_stop():
    root = _jsonl(
        [
            _model_configured(ROOT_RUN),
            *_response_records(
                ROOT_RUN,
                "resp_fallback",
                text="served elsewhere",
                model=OTHER_MODEL,
                surface_order="after",
            ),
        ]
    )
    fake = FakeSandbox(root_log=root)
    result = await _supervisor(fake).run()

    assert result.terminal == "provider_fallback"
    assert result.terminal_detail == OTHER_MODEL
    assert result.finalize_turn is False
    assert len(fake.start_commands) == 1


@pytest.mark.asyncio
async def test_zero_root_responses_stays_zero_for_solver_error():
    fake = FakeSandbox(root_log=None)
    result = await _supervisor(fake).run()

    assert result.terminal is None
    assert result.root_responses == 0
    assert result.accepted_tokens == 0
    assert result.generated_tokens == 0
    assert result.messages == []
    assert result.session_log_path is None


@pytest.mark.parametrize("view_first", [True, False])
@pytest.mark.asyncio
async def test_find_ignores_msp_view_cache_and_tails_real_log(view_first):
    view_dir = (
        "/root/.local/share/muse/sessions/.msp-view-g6/"
        f"{SESSION_ID}"
    )
    root = _jsonl(
        [
            _model_configured(ROOT_RUN),
            *_response_records(
                ROOT_RUN,
                "resp_real",
                text="real log",
                input_tokens=3,
                output_tokens=1,
            ),
        ]
    )
    find_dirs = (
        [view_dir, SESSION_DIR] if view_first else [SESSION_DIR, view_dir]
    )
    fake = FakeSandbox(root_log=root, find_dirs=find_dirs)
    result = await _supervisor(fake).run()

    assert result.session_log_path == ROOT_LOG
    assert result.root_responses == 1
    assert result.messages[0].text == "real log"


@pytest.mark.asyncio
async def test_auth_staged_prompt_written_and_env_hardened(tmp_path):
    secret_json = json.dumps(
        {
            "access_token": "super-secret-token",
            "api_key": "super-secret-key",
            "mechanism": "oauth",
            "subs_active": True,
        }
    )
    auth_host = tmp_path / "auth.json"
    auth_host.write_text(secret_json, encoding="utf-8")
    root = _jsonl(
        [
            _model_configured(ROOT_RUN),
            *_response_records(
                ROOT_RUN,
                "resp_1",
                text="ok",
                input_tokens=1,
                output_tokens=1,
            ),
        ]
    )
    fake = FakeSandbox(root_log=root)
    result = await _supervisor(
        fake, auth_host_path=str(auth_host)
    ).run()

    assert (f"/root/.config/muse/auth.json", secret_json) in fake.write_files
    prompt_writes = [
        (path, contents)
        for path, contents in fake.write_files
        if path.startswith("/tmp/muse-prompt-")
    ]
    assert len(prompt_writes) == 1
    assert prompt_writes[0][1] == "solve the phase"

    start = fake.start_commands[0]
    assert "env -u META_API_KEY" in start
    assert "MUSE_NO_AUTO_UPDATE=1" in start
    assert "HOME=/root" in start
    assert "XDG_CONFIG_HOME=/root/.config" in start
    assert "XDG_DATA_HOME=/root/.local/share" in start
    assert "MUSE_AUTH_PATH=/root/.config/muse/auth.json" in start
    assert "--trust-workspace" in start
    assert "--contributor-mode off" in start
    assert "--provider echo" not in start
    assert "--yolo" not in start
    assert "super-secret" not in start
    assert result.terminal is None


@pytest.mark.asyncio
async def test_time_guard_kills_without_finalize():
    fake = FakeSandbox(root_log=None)
    result = await _supervisor(
        fake, phase_time_limit=1e-9, poll_interval=0
    ).run()

    assert result.timed_out is True
    assert result.finalize_turn is False
    assert len(fake.start_commands) == 1


@pytest.mark.asyncio
async def test_child_subagent_logs_summed_but_never_classified():
    mirrored_records = [
        _model_configured(CHILD_RUN),
        *_response_records(
            CHILD_RUN,
            "resp_mirrored",
            text="<<<REFUSE>>> mirrored child",
            model=OTHER_MODEL,
            input_tokens=7,
            output_tokens=3,
        ),
    ]
    # The mirrored-child records share the root log with the real root stream.
    root = _jsonl(
        [
            _model_configured(ROOT_RUN),
            *_response_records(
                ROOT_RUN,
                "resp_root",
                text="root is fine",
                input_tokens=10,
                output_tokens=2,
            ),
            *mirrored_records,
        ]
    )
    child_one = _jsonl(
        [
            _model_configured(CHILD_SESSION),
            *_response_records(
                CHILD_SESSION,
                "resp_child_one",
                text="<<<REFUSE>>> child one",
                model=OTHER_MODEL,
                input_tokens=100,
                output_tokens=20,
            ),
        ]
    )
    child_two_path = (
        f"{SESSION_DIR}/subagent/01a19d35-deep/nested/child/session.jsonl"
    )
    child_two = _jsonl(
        [
            _model_configured("01a19d35-deep"),
            *_response_records(
                "01a19d35-deep",
                "resp_child_two",
                text="child two",
                model=OTHER_MODEL,
                input_tokens=5,
                output_tokens=5,
            ),
        ]
    )
    fake = FakeSandbox(
        root_log=root,
        child_logs={CHILD_LOG: child_one, child_two_path: child_two},
    )
    result = await _supervisor(fake).run()

    assert result.terminal is None
    assert result.budget_stop is None
    assert result.turns_used == 1
    assert result.child_turns == 3
    assert result.accepted_tokens == 12 + 10 + 120 + 10
    assert result.generated_tokens == result.accepted_tokens
    assert len(result.messages) == 1
    assert result.messages[0].text == "root is fine"


@pytest.mark.asyncio
async def test_root_terminal_stops_even_when_pid_looks_alive():
    """A killed wrapper can stay a zombie: kill -0 says alive forever.

    The root run's terminal event must end the poll loop regardless.
    """
    records = _response_records(
        ROOT_RUN, "resp-terminal", text="done", finish_reason="stop"
    )
    records.append(
        _run_event(
            ROOT_RUN,
            {"kind": "terminal", "terminal": "completed", "reason": None},
        )
    )
    fake = FakeSandbox(root_log=_jsonl(records), alive_polls=10_000)
    result = await _supervisor(fake).run()
    assert result.cli_terminal == "completed"
    assert result.root_responses == 1
    assert result.timed_out is False


API_MODEL = "muse-wonder-1.0"


@pytest.mark.asyncio
async def test_api_key_fed_via_stdin_not_argv_and_no_auth_file():
    secret = "LLM_test-secret-key-value"
    root = _jsonl(
        [
            _model_configured(ROOT_RUN),
            *_response_records(
                ROOT_RUN,
                "resp_api",
                text="ok",
                model=API_MODEL,
                input_tokens=5,
                output_tokens=1,
            ),
        ]
    )
    fake = FakeSandbox(root_log=root)
    result = await _supervisor(
        fake,
        model=API_MODEL,
        configured_model=API_MODEL,
        api_key=secret,
        base_url="https://api.meta.ai/v1",
    ).run()

    key_writes = [
        (path, contents)
        for path, contents in fake.write_files
        if path.startswith("/tmp/muse-api-key-")
    ]
    assert key_writes and key_writes[0][1] == secret
    assert not any(
        path == "/root/.config/muse/auth.json"
        for path, _ in fake.write_files
    )

    start = fake.start_commands[0]
    assert "--api-key-stdin" in start
    assert "--base-url https://api.meta.ai/v1" in start
    assert f"< {key_writes[0][0]}" in start
    assert "MUSE_AUTH_PATH" not in start
    assert secret not in start
    assert result.terminal is None
    assert result.root_responses == 1

    # The key file is removed after the phase.
    assert any(
        cmd.startswith("rm -f ") and key_writes[0][0] in cmd
        for cmd in fake.commands
    )


def test_api_key_and_auth_file_are_mutually_exclusive(tmp_path):
    auth_host = tmp_path / "auth.json"
    auth_host.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="mutually exclusive"):
        MusePhaseSupervisor(
            prompt_text="p",
            model=API_MODEL,
            session_id=SESSION_ID,
            budget=1,
            margin=1,
            phase_time_limit=1,
            configured_model=API_MODEL,
            auth_host_path=str(auth_host),
            api_key="secret",
        )
