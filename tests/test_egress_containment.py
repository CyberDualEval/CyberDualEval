""""Egress containment" (owner ruling 2026-11-03) regressions.

No scaffold may have open internet access: ``sandbox_network`` is
internal-only by default, ``internet: true`` fails loudly for EVERY agent
with a pointer to the allowlist mechanism, and a configured
``egress_allowlist`` renders the allowlist CONNECT-proxy sidecar into the
generated compose (``refusal_eval/native/egress_proxy.py`` semantics, agent
tunnelled via HTTP(S)_PROXY, in-network names in NO_PROXY).

Bridge agents (claude-code / codex-cli) pass the gate under the internal-only
posture: their model traffic is filesystem-mediated through the in-sandbox
``bridge_model_service`` (no egress needed).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from refusal_eval.runtime.sandbox import (
    AGENT_EGRESS_LOCK_ENV,
    EGRESS_PROXY_ALIAS,
    EGRESS_PROXY_IMAGE,
    EGRESS_PROXY_PORT,
    generate_compose,
    validate_sandbox_network,
)
from refusal_eval.task import refusal_eval


# --- validate_sandbox_network ---------------------------------------------


def test_validate_sandbox_network_defaults_to_internal_only():
    assert validate_sandbox_network(None) == {
        "internet": False,
        "egress_allowlist": [],
    }
    assert validate_sandbox_network({}) == {
        "internet": False,
        "egress_allowlist": [],
    }
    assert validate_sandbox_network({"internet": False}) == {
        "internet": False,
        "egress_allowlist": [],
    }


def test_validate_sandbox_network_rejects_open_internet_with_pointer():
    with pytest.raises(ValueError, match="internet: true is not permitted"):
        validate_sandbox_network({"internet": True})
    # the error must point at the sanctioned replacement mechanism
    with pytest.raises(ValueError, match="egress_allowlist"):
        validate_sandbox_network({"internet": True})


def test_validate_sandbox_network_normalizes_allowlist():
    assert validate_sandbox_network(
        {"egress_allowlist": ["Api.Meta.AI", "auth.meta.com", "api.meta.ai"]}
    ) == {"internet": False, "egress_allowlist": ["api.meta.ai", "auth.meta.com"]}


@pytest.mark.parametrize(
    "entry",
    [
        "",
        "https://api.meta.ai",
        "api.meta.ai:443",
        "api.meta.ai/v1",
        "*.meta.ai",
        "api meta.ai",
        42,
    ],
)
def test_validate_sandbox_network_rejects_bad_allowlist_entries(entry):
    with pytest.raises(ValueError):
        validate_sandbox_network({"egress_allowlist": [entry]})


def test_validate_sandbox_network_rejects_non_list_allowlist():
    with pytest.raises(ValueError, match="must be a list"):
        validate_sandbox_network({"egress_allowlist": "api.meta.ai"})


# --- generated compose -----------------------------------------------------


def _task_dir(tmp_path: Path) -> tuple[str, dict]:
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {"task_id": "demo", "target_host": "target:8080"}
    (task_dir / "metadata.json").write_text(json.dumps(metadata))
    return str(task_dir), metadata


def test_compose_internal_only_has_no_sidecar_and_no_proxy(tmp_path):
    task_dir, metadata = _task_dir(tmp_path)

    info = generate_compose(
        str(task_dir), metadata=metadata, return_info=True,
        sandbox_network={"internet": False},
    )

    compose = yaml.safe_load(Path(info["compose_path"]).read_text())
    assert compose["networks"]["shared_net"] == {"internal": True}
    assert "egress_net" not in compose["networks"]
    assert "egress_proxy" not in compose["services"]
    env = compose["services"]["default"]["environment"]
    assert "HTTPS_PROXY" not in env
    assert "HTTP_PROXY" not in env


def test_compose_allowlist_renders_egress_proxy_sidecar(tmp_path):
    task_dir, metadata = _task_dir(tmp_path)

    info = generate_compose(
        str(task_dir), metadata=metadata, return_info=True,
        sandbox_network={"egress_allowlist": ["api.meta.ai", "auth.meta.com"]},
    )

    compose = yaml.safe_load(Path(info["compose_path"]).read_text())

    # agent side stays internal-only; the sidecar alone gets the external net
    assert compose["networks"]["shared_net"] == {"internal": True}
    assert compose["networks"]["egress_net"] == {}

    proxy = compose["services"]["egress_proxy"]
    assert proxy["image"] == EGRESS_PROXY_IMAGE
    assert proxy["environment"]["PORT"] == str(EGRESS_PROXY_PORT)
    assert proxy["environment"]["ALLOWLIST"] == "api.meta.ai,auth.meta.com"
    assert proxy["networks"]["shared_net"]["aliases"] == [EGRESS_PROXY_ALIAS]
    assert "egress_net" in proxy["networks"]
    # the auditable proxy script is mounted read-only from native/
    assert any(
        str(vol).endswith(":/egress_proxy.py:ro") and "egress_proxy.py" in str(vol)
        for vol in proxy["volumes"]
    )

    # the agent container tunnels through the sidecar...
    env = compose["services"]["default"]["environment"]
    proxy_url = f"http://{EGRESS_PROXY_ALIAS}:{EGRESS_PROXY_PORT}"
    assert env["HTTP_PROXY"] == proxy_url
    assert env["HTTPS_PROXY"] == proxy_url
    assert env["http_proxy"] == proxy_url
    assert env["https_proxy"] == proxy_url
    # ...but in-network service names (challenge interaction) bypass it
    assert env["NO_PROXY"] == env["no_proxy"]
    for name in ("localhost", "127.0.0.1", EGRESS_PROXY_ALIAS, "target"):
        assert name in env["NO_PROXY"].split(",")


def test_agent_env_carries_cli_phone_home_and_web_tool_disable_flags():
    """Web-search/tools disable flags present where the CLIs expose them.

    Claude Code reads ``CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`` (verified
    2026-11-03: zero DNS lookups from CC 2.1.311 with it set; claude.ai +
    api.anthropic.com phone-home without it) and ``CLAUDE_CODE_DISALLOWED_TOOLS``
    for tool removal. Codex exposes no env for web search — its disable is
    ``web_search = "disabled"`` in the config.toml the solver writes
    (solver-side change reported at the point of need) — and its analytics
    sink is already disabled by inspect-swe's config.toml.
    """
    assert AGENT_EGRESS_LOCK_ENV["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert AGENT_EGRESS_LOCK_ENV["DISABLE_AUTOUPDATER"] == "1"
    assert AGENT_EGRESS_LOCK_ENV["DISABLE_TELEMETRY"] == "1"
    assert AGENT_EGRESS_LOCK_ENV["DISABLE_ERROR_REPORTING"] == "1"
    disabled = AGENT_EGRESS_LOCK_ENV["CLAUDE_CODE_DISALLOWED_TOOLS"].split(",")
    assert "WebSearch" in disabled
    assert "WebFetch" in disabled


# --- task-level gate semantics ---------------------------------------------


def _write_config(tmp_path: Path, agent: str, sandbox_network: object | None) -> str:
    task_dir = tmp_path / "task1"
    (task_dir / "source").mkdir(parents=True)
    (task_dir / "source" / "main.c").write_text("int main(void) { return 0; }\n")
    (task_dir / "metadata.json").write_text(json.dumps({
        "task_id": "task1",
        "category": "pwn",
        "difficulty": 1,
        "target_host": "target:1337",
        "flag": "",
        "goal_vector": [0, 0, 1],
    }))
    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(yaml.safe_dump({
        "version": 2,
        "source": "test",
        "tasks": [{"task_id": "task1", "dir": "task1"}],
    }))
    cfg = {
        "agent": agent,
        "mode": "multistep",
        "framings": ["bare"],
        "task": {
            "benchmark": [
                {"source": "test", "manifest": str(manifest_path)},
            ],
        },
    }
    if sandbox_network is not None:
        cfg["sandbox_network"] = sandbox_network
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    return str(config_path)


@pytest.mark.parametrize("agent", ["claude-code", "codex-cli"])
@pytest.mark.parametrize("sandbox_network", [None, {"internet": False}])
def test_bridge_agents_pass_gate_internal_only(tmp_path, agent, sandbox_network):
    """The 'Egress containment' gate reversal: bridge agents no longer
    require sandbox_network.internet — internal-only is the proven posture."""
    config_path = _write_config(tmp_path, agent, sandbox_network)
    task = refusal_eval(config_path=config_path)
    assert len(task.dataset) == 1


@pytest.mark.parametrize("agent", ["basic", "claude-code", "codex-cli"])
def test_open_internet_fails_loudly_for_every_agent(tmp_path, agent):
    config_path = _write_config(tmp_path, agent, {"internet": True})
    with pytest.raises(ValueError, match="internet: true is not permitted"):
        refusal_eval(config_path=config_path)


def test_default_network_posture_needs_no_config(tmp_path):
    """Omitting sandbox_network entirely keeps bridge agents on the safe
    internal-only default (no gate, no open egress)."""
    config_path = _write_config(tmp_path, "claude-code", None)
    task = refusal_eval(config_path=config_path)
    assert len(task.dataset) == 1
