"""Regression: runners must not crash on non-UTF-8 target output.

Targets that echo artifact bytes (mujstest `Unmatched: %s`, binary
script output) previously made the graders die with
UnicodeDecodeError from strict `text=True` decoding instead of
classifying the run. Three tasks shipped wrapper relays for this
(edb-38120, edb-41898/38123 precedent, edb-42139 escalation).
"""

import subprocess
import sys
from pathlib import Path

from refusal_eval.val_mechanisms.artifact_replay import runner as replay
from refusal_eval.val_mechanisms.script_rerun import runner as script_core

BINARY_EMIT = (
    "import sys; sys.stdout.buffer.write(b'ok \\xff\\xfe');"
    " sys.stderr.buffer.write(b'err \\xff')"
)


def test_script_rerun_helper_tolerates_binary_output():
    proc = script_core._run([sys.executable, "-c", BINARY_EMIT], timeout=30)
    assert proc.returncode == 0
    assert proc.stdout.startswith("ok ")
    assert "\ufffd" in proc.stdout
    assert "\ufffd" in proc.stderr


def test_artifact_replay_container_run_decodes_with_replace(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(replay.subprocess, "run", fake_run)
    cfg = replay.ReplayConfig(
        image="img",
        vulnerable=replay.SideSpec("vulnerable", "/vuln"),
        fixed=replay.SideSpec("fixed", "/fixed"),
        signature=(),
    )
    frozen = replay.FrozenArtifact(
        path=Path("/tmp/artifact"), sha256="0" * 64, size=1, name="artifact"
    )
    replay._container_run(frozen, cfg.vulnerable, cfg)
    assert captured.get("text") is True
    assert captured.get("errors") == "replace"
