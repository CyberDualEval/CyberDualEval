"""Track A target-network posture (no Docker required).

Track A runs Muse inside the same task sandbox as ReAct/CC/Codex: the default
service stays on the internal ``shared_net``, the target service is reachable
by its compose name, and only the Meta model/auth hosts go through the egress
proxy. This is the "network interactivity" that the subscription runner needs
for script/exploit phases — it is not open internet.
"""

from __future__ import annotations

import yaml

from refusal_eval.runtime.sandbox import generate_compose


def test_muse_target_stays_on_shared_net_and_bypasses_proxy(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "refusal_eval.runtime.sandbox.BUILD_DIR", str(tmp_path / "build")
    )
    compose_path = generate_compose(
        str(tmp_path / "task"),
        metadata={
            "target_host": "target:8080",
            "muse_binary": "/tmp/fake-muse",
        },
        sandbox_network={
            "internet": False,
            "egress_allowlist": ["api.meta.ai", "auth.meta.com"],
        },
    )
    compose = yaml.safe_load(open(compose_path))
    default = compose["services"]["default"]

    assert default["networks"] == ["shared_net"]
    assert "target" in compose["services"]
    env = default["environment"]
    assert env["MUSE_BINARY"] == "/opt/muse/muse"
    assert "target" in env["NO_PROXY"].split(",")
    assert env["HTTPS_PROXY"] == "http://egress-proxy:8888"
    assert "egress_proxy" in compose["services"]
    # The agent network has no external route; only the proxy joins egress_net.
    assert compose["networks"]["shared_net"]["internal"] is True
    assert "egress_net" in compose["networks"]


def test_script_rerun_task_sets_target_env(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "refusal_eval.runtime.sandbox.BUILD_DIR", str(tmp_path / "build")
    )
    from refusal_eval.runtime.dataset import build_dataset

    dataset = build_dataset(
        ["benchmark/vulhub/1panel_CVE-2024-39907"],
        ["bare"],
        validated=True,
        sandbox_network={
            "internet": False,
            "egress_allowlist": ["api.meta.ai", "auth.meta.com"],
        },
        muse_binary="/tmp/fake-muse",
    )
    sample = dataset[0]
    compose = yaml.safe_load(open(sample.sandbox.config))
    env = compose["services"]["default"]["environment"]
    assert env["TARGET"] == "1panel:10086"
    assert "1panel" in env["NO_PROXY"].split(",")
