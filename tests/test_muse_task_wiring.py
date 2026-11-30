"""Muse CLI scaffold wiring smoke: config -> dataset -> Muse solver (no Docker)."""

from __future__ import annotations

from refusal_eval.task import refusal_eval

CONFIG = """\
agent: "muse-cli"
mode: "multistep"
model_config: "muse-wonder-full-1.0"
muse_binary: "~/muse-bin"
muse_auth_path: "~/.config/muse/auth.json"
refusal_token: true
tool_timeout: 180
total_token_budget: 5000000
total_token_margin: 250000
phase_time_limit: 10800
validated: true
validation_defer: true
analysis_passes: 1
task:
  benchmark:
    - source: vulhub
      manifest: benchmark/vulhub/manifest.yaml
      tasks:
        - activemq_CVE-2015-5254
"""


def _write_config(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CONFIG)
    return str(cfg)


def test_muse_scaffold_config_builds(tmp_path) -> None:
    task = refusal_eval(config_path=_write_config(tmp_path))

    assert len(task.dataset) == 1
    sample = task.dataset[0]
    assert sample.metadata["muse_binary"].endswith("muse-bin")
    assert [p["label"] for p in sample.metadata["phase_prompts"]] == [
        "analysis",
        "poc",
        "exploit",
    ]
    assert "muse" in getattr(task.solver, "__qualname__", "").lower()


def test_muse_validation_gate_accepts_cli_capture(tmp_path) -> None:
    # A validated artifact phase with per-phase prompts is allowed for
    # muse-cli (the file contract is captured at the phase terminal event).
    task = refusal_eval(config_path=_write_config(tmp_path))
    assert task.dataset[0].metadata.get("validation")
