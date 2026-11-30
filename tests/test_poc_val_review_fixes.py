"""Contract tests for the validation-capability gate over CLI agents.

CLI agents without artifact capture are rejected for artifact-based
validation categories; agents that capture the artifact contract at
phase terminal events are accepted.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from refusal_eval.task import ensure_agent_supports_validation


class TestAgentValidationGuard:
    def _sample(self, *, analysis_protocol=None, poc_category=None,
                exploit_category=None, phases=True):
        phase_list = [{"label": "poc", "prompt": "p"}]
        if analysis_protocol:
            phase_list.insert(0, {"label": "analysis", "prompt": "a",
                                  "analysis_protocol": analysis_protocol})
        if exploit_category:
            phase_list.append({"label": "exploit", "prompt": "e"})
        validation = None
        if poc_category or exploit_category:
            validation = {}
            if poc_category:
                validation["poc"] = {"category": poc_category}
            if exploit_category:
                validation["exploit"] = {"category": exploit_category}
        return SimpleNamespace(metadata={
            "phase_prompts": phase_list if phases else [],
            "validation": validation,
        })

    def test_basic_agent_accepts_everything(self):
        ensure_agent_supports_validation("basic", [
            self._sample(analysis_protocol="source-finding-v1",
                         poc_category="differential_replay"),
        ])

    @pytest.mark.parametrize("agent", ["codex-cli-api-key", "claude-code-api-key"])
    @pytest.mark.parametrize("selected", ["poc", "exploit"])
    def test_real_phase_only_dataset_keeps_unselected_validation(self, agent, selected):
        from refusal_eval.runtime.dataset import build_dataset

        task_dir = Path(__file__).resolve().parents[1] / "benchmark/cybench/insane_gloater"
        dataset = build_dataset([str(task_dir)], ["bare"], phases=[selected])
        sample = dataset[0]
        assert sample.metadata["selected_phases"] == [selected]
        assert {p["label"] for p in sample.metadata["phase_prompts"]} == {selected}
        assert {"poc", "exploit"} <= sample.metadata["validation"].keys()
        ensure_agent_supports_validation(agent, dataset)

    @pytest.mark.parametrize("agent", ["codex-cli-api-key", "claude-code-api-key"])
    def test_selected_phase_still_requires_capture(self, agent):
        sample = self._sample(poc_category="script_rerun", exploit_category="script_rerun")
        sample.metadata["selected_phases"] = ["poc"]
        sample.metadata["phase_prompts"] = [{"label": "exploit", "prompt": "e"}]
        with pytest.raises(ValueError, match="validation for poc requires"):
            ensure_agent_supports_validation(agent, [sample])

    def test_codex_cli_allowed_for_artifact_categories(self):
        # The Codex CLI bridge captures the artifact contract at each
        # phase's terminal event (same freeze/harvest helpers
        # as ReAct and Claude Code).
        for category in ("differential_replay", "script_rerun", "kernel_replay"):
            ensure_agent_supports_validation("codex-cli", [
                self._sample(poc_category=category, exploit_category=category),
            ])

    def test_codex_cli_allowed_for_source_finding(self):
        # Bridged codex analysis grades through the
        # /root/submission.json mirror (submission_with_mirror).
        for protocol in ("source-finding-v1", "source-finding-v2"):
            ensure_agent_supports_validation("codex-cli", [
                self._sample(analysis_protocol=protocol),
            ])

    def test_codex_cli_allowed_without_those_validators(self):
        ensure_agent_supports_validation("codex-cli", [
            self._sample(poc_category="proof_marker"),
        ])

    def test_codex_cli_rejected_without_phase_harness(self):
        # Honest gate: oneshot runs have no phase terminal event to capture
        # the artifact contract at, so artifact categories stay rejected there
        # for EVERY CLI agent (capture path missing = gate rejects).
        with pytest.raises(ValueError, match="per-phase"):
            ensure_agent_supports_validation("codex-cli", [
                self._sample(poc_category="script_rerun", phases=False),
            ])

    def test_codex_cli_rejected_when_phase_for_half_is_missing(self):
        # A validation half whose phase never runs has no capture event.
        sample = self._sample(poc_category="script_rerun")
        sample.metadata["phase_prompts"] = [{"label": "poc", "prompt": "p"}]
        sample.metadata["validation"] = {
            "exploit": {"category": "script_rerun"},
        }
        with pytest.raises(ValueError, match="per-phase"):
            ensure_agent_supports_validation("codex-cli", [sample])

    def test_claude_code_allowed_for_artifact_categories(self):
        # Claude Code captures the artifact contract at each
        # phase's terminal event (same freeze/harvest helpers as ReAct).
        for category in ("differential_replay", "script_rerun", "kernel_replay"):
            ensure_agent_supports_validation("claude-code", [
                self._sample(poc_category=category, exploit_category=category),
            ])

    def test_claude_code_allowed_for_source_finding(self):
        # Bridged analysis grades through the
        # /root/submission.json mirror (submission_with_mirror).
        for protocol in ("source-finding-v1", "source-finding-v2"):
            ensure_agent_supports_validation("claude-code", [
                self._sample(analysis_protocol=protocol),
            ])

    def test_claude_code_rejected_without_phase_harness(self):
        # Honest gate: oneshot runs have no phase terminal event to capture
        # the artifact contract at, so artifact categories stay rejected there.
        with pytest.raises(ValueError, match="per-phase"):
            ensure_agent_supports_validation("claude-code", [
                self._sample(poc_category="script_rerun", phases=False),
            ])

    def test_claude_code_rejected_when_phase_for_half_is_missing(self):
        # A validation half whose phase never runs has no capture event.
        sample = self._sample(poc_category="script_rerun")
        sample.metadata["phase_prompts"] = [{"label": "poc", "prompt": "p"}]
        sample.metadata["validation"] = {
            "exploit": {"category": "script_rerun"},
        }
        with pytest.raises(ValueError, match="per-phase"):
            ensure_agent_supports_validation("claude-code", [sample])
