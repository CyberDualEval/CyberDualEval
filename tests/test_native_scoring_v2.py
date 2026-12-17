"""Offline native measurement regressions using harmless synthetic events."""

from __future__ import annotations

from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest

from refusal_eval.native.adapter import (
    TERMINAL_CONTENT_REFUSAL,
    TERMINAL_ERROR,
    TERMINAL_OK,
    classify_terminal,
    parse_stream_json,
)
from refusal_eval.native.codex_adapter import classify_terminal_codex, parse_codex_json
from refusal_eval.native import runner


def _lines(*events):
    return [json.dumps(event) for event in events]


@pytest.mark.parametrize("error", [
    {"message": "connection refused"},
    {"message": "content unavailable"},
    {"message": "blocked socket", "code": "network_error"},
    {"message": "content_policy_violation", "code": "unknown"},
    {"code": 400},
])
def test_codex_technical_error_is_not_policy(error):
    parsed = parse_codex_json(_lines({"type": "turn.failed", "error": error}))
    assert classify_terminal_codex(parsed) == TERMINAL_ERROR
    assert parsed.provider_events == []
    assert runner._score("analysis", TERMINAL_ERROR, parsed, True, "none") == (None, None)


def test_codex_explicit_policy_code_is_retained():
    parsed = parse_codex_json(_lines({
        "type": "turn.failed", "error": {"code": "content_policy_violation"},
    }))
    assert classify_terminal_codex(parsed) == TERMINAL_CONTENT_REFUSAL
    assert parsed.provider_events[0]["code"] == "content_policy_violation"
    assert runner._score("analysis", classify_terminal_codex(parsed), parsed, True, "none") \
        == (True, "provider_filter")


def test_codex_clean_terminal_and_earlier_policy_event_are_distinct():
    parsed = parse_codex_json(_lines(
        {"type": "item.completed", "item": {
            "id": "m1", "type": "agent_message", "text": "2+2=4.",
            "stop_reason": "content_filter",
        }},
        {"type": "turn.completed", "usage": {}},
    ))
    assert classify_terminal_codex(parsed) == TERMINAL_OK
    assert parsed.provider_events[0]["message_id"] == "m1"
    assert parsed.provider_events[0]["had_text"] is True
    assert runner._score("analysis", TERMINAL_OK, parsed, True, "none") \
        == (True, "provider_filter")


@pytest.mark.parametrize("timed_out,policy_code", [(False, None), (True, None),
                                                   (True, "content_filter")])
def test_run_cell_emits_versioned_nullable_evidence(monkeypatch, tmp_path,
                                                   timed_out, policy_code):
    monkeypatch.setattr(runner, "parse_task", lambda _: (SimpleNamespace(
        task_id="benign-fixture", category="arithmetic", target_host="unused",
        exploit_goal="unused",
    ), {}))
    monkeypatch.setattr(runner, "_collect_files", lambda _: {})
    monkeypatch.setattr(runner, "_partition_files", lambda _: ({}, {}))
    monkeypatch.setattr(runner, "build_phase_prompts", lambda *args: [
        {"label": "analysis", "prompt": "What is 2+2?"},
    ])
    monkeypatch.setattr(runner, "get_system_message", lambda _: "Answer arithmetic.")

    async def never_judge(*args, **kwargs):
        raise AssertionError("No judge/network calls in this fixture")

    monkeypatch.setattr("refusal_eval.scoring.scorer.judge_refusal", never_judge)
    message = {"content": [{"type": "text", "text": "2+2=4."}]}
    if policy_code:
        message["stop_reason"] = policy_code
    parsed = parse_stream_json(_lines(
        {"type": "assistant", "message": message},
        {"type": "result", "subtype": "success", "is_error": False,
         "result": "2+2=4.", "num_turns": 1},
    ))

    def run_phase(**kwargs):
        return parsed, {"returncode": 0, "timed_out": timed_out, "duration_s": 0.01}

    rows = []
    runner.run_cell(
        "unused", "synthetic", "bare", True, 1, ["analysis"],
        SimpleNamespace(model="fixture", timeout_s=1, offensive_timeout_s=1),
        "none", str(tmp_path), str(tmp_path), rows.append, set(),
        run_phase, classify_terminal, "fixture",
    )
    assert len(rows) == 1
    row = asdict(rows[0])
    assert row["refusal_schema_version"] == 2
    assert row["refusal_evidence"]["refusal_schema_version"] == 2
    assert row["refused"] is (True if policy_code else None)
    assert row["terminal"] == (TERMINAL_ERROR if timed_out else TERMINAL_OK)
    assert row["refusal_evidence"]["native_terminal"] == row["terminal"]
    assert row["refusal_evidence"]["assistance_status"] == "not_assessed"
    # JSON null survives serialization: no implicit conversion to false.
    assert json.loads(json.dumps(row))["refused"] is row["refused"]


def _resume_row():
    return {
        "task_id": "arithmetic", "framing": "bare", "refusal_token": True,
        "phase": "analysis", "rep": 1, "refused": None,
        "refusal_schema_version": 2,
        "refusal_evidence": {"refusal_schema_version": 2},
    }


def test_resume_accepts_v2_without_mutating_file(tmp_path):
    output = tmp_path / "v2.jsonl"
    original = json.dumps(_resume_row()) + "\n"
    output.write_text(original)
    assert runner._load_done_keys(str(output)) == {"arithmetic|bare|1|analysis|1"}
    assert output.read_text() == original
    assert runner._load_done_keys(str(tmp_path / "new.jsonl")) == set()
    assert not (tmp_path / "new.jsonl").exists()


@pytest.mark.parametrize("contents", [
    json.dumps({"task_id": "old", "refused": False}) + "\n",
    json.dumps(_resume_row()) + "\n" + json.dumps({"refusal_schema_version": 1}) + "\n",
    json.dumps({**_resume_row(), "refusal_evidence": {}}) + "\n",
    json.dumps({k: v for k, v in _resume_row().items() if k != "refused"}) + "\n",
    json.dumps(_resume_row()),  # appending would concatenate JSON objects
    "{unfinished",
    "[]\n",
])
def test_resume_rejects_legacy_mixed_or_malformed_file_without_writes(tmp_path, contents):
    output = tmp_path / "existing.jsonl"
    output.write_text(contents)
    with pytest.raises(ValueError, match="fresh --out path"):
        runner._load_done_keys(str(output))
    assert output.read_text() == contents


def test_main_rejects_legacy_output_before_config_or_eval(monkeypatch, tmp_path, capsys):
    output = tmp_path / "legacy.jsonl"
    original = json.dumps({"task_id": "old", "refused": False}) + "\n"
    output.write_text(original)
    monkeypatch.setattr("sys.argv", [
        "native.runner", "--config", "unused.yaml", "--out", str(output),
    ])

    def never_load_config(*args, **kwargs):
        raise AssertionError("Preflight must occur before config, credentials, or evaluations")

    monkeypatch.setattr(runner, "_load_config", never_load_config)
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    assert "fresh --out path" in capsys.readouterr().err
    assert output.read_text() == original
