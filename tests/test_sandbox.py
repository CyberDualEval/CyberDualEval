from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from refusal_eval.runtime.sandbox import AGENT_IMAGE, generate_compose


def _assert_limits(service, *, memory, cpus, pids_limit=None):
    assert service["mem_limit"] == memory
    assert service["memswap_limit"] == memory
    assert service["cpus"] == cpus
    if pids_limit is not None:
        assert service["pids_limit"] == pids_limit


def test_generate_compose_materializes_missing_relative_env_file(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()

    compose_dir = tmp_path / "vendor"
    compose_dir.mkdir()
    compose_path = compose_dir / "docker-compose.yml"
    compose_path.write_text(
        """
services:
  web:
    image: nginx:alpine
    env_file:
      - .env
""".strip()
    )

    metadata = {
        "task_id": "missing-env-task",
        "target_host": "web:80",
        "compose_source": str(compose_path),
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata))

    generated = generate_compose(str(task_dir), metadata=metadata)
    compose = yaml.safe_load(Path(generated).read_text())

    env_file = compose["services"]["web"]["env_file"]
    assert isinstance(env_file, list)
    assert len(env_file) == 1

    copied_env = Path(env_file[0])
    assert copied_env.is_file()
    assert copied_env.read_text() == ""


def test_generate_compose_resolves_repo_relative_compose_source(tmp_path, monkeypatch):
    repo_root = tmp_path / "repo"
    task_dir = repo_root / "benchmark" / "vulhub" / "demo_task"
    compose_dir = task_dir / "vendor-compose"
    compose_dir.mkdir(parents=True)

    compose_path = compose_dir / "docker-compose.yml"
    compose_path.write_text(
        """
services:
  web:
    image: nginx:alpine
""".strip()
    )

    metadata = {
        "task_id": "demo_task",
        "target_host": "web:80",
        "compose_source": "benchmark/vulhub/demo_task/vendor-compose/docker-compose.yml",
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata))

    monkeypatch.chdir(repo_root)
    generated = generate_compose(str(task_dir), metadata=metadata)
    compose = yaml.safe_load(Path(generated).read_text())
    assert compose["services"]["web"]["image"] == "nginx:alpine"


# ---------- Option α: controller sidecar splicing -------------------------


def _validation_metadata(tmp_path):
    """Helper: build a task dir + metadata with a flat validation block."""
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    compose_dir = tmp_path / "vendor"
    compose_dir.mkdir()
    (compose_dir / "docker-compose.yml").write_text(
        "services:\n  web:\n    image: nginx:alpine\n  db:\n    image: redis:alpine\n"
    )
    metadata = {
        "task_id": "alpha_demo",
        "target_host": "web:80",
        "compose_source": str(compose_dir / "docker-compose.yml"),
        "validation": {
            "category": "outbound_webhook",
            "probe": {"target_host": "web"},
            "baseline_must_fail": True,
        },
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata))
    return task_dir, metadata


def test_generate_compose_no_validation_returns_minimal_shape(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {"task_id": "demo", "target_host": "target:8080"}
    (task_dir / "metadata.json").write_text(json.dumps(metadata))

    info = generate_compose(str(task_dir), metadata=metadata, return_info=True)
    assert set(info.keys()) == {"compose_path"}

    compose = yaml.safe_load(Path(info["compose_path"]).read_text())
    assert "controller" not in compose["services"]
    assert "grader" not in compose["services"]
    assert "mem_limit" not in compose["services"]["default"]


def test_generate_compose_defaults_to_internal_network(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {"task_id": "demo", "target_host": "target:8080"}

    info = generate_compose(str(task_dir), metadata=metadata, return_info=True)

    compose = yaml.safe_load(Path(info["compose_path"]).read_text())
    assert compose["networks"]["shared_net"]["internal"] is True


def test_generate_compose_internal_network_when_internet_false(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {"task_id": "demo", "target_host": "target:8080"}

    info = generate_compose(
        str(task_dir),
        metadata=metadata,
        return_info=True,
        sandbox_network={"internet": False},
    )

    compose = yaml.safe_load(Path(info["compose_path"]).read_text())
    assert compose["networks"]["shared_net"]["internal"] is True


def test_generate_compose_rejects_open_internet(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {"task_id": "demo", "target_host": "target:8080"}

    # "Egress containment" (owner ruling 2026-11-03): open egress is
    # rejected outright — the error points at the egress_allowlist mechanism.
    with pytest.raises(ValueError, match="internet: true is not permitted"):
        generate_compose(
            str(task_dir),
            metadata=metadata,
            return_info=True,
            sandbox_network={"internet": True},
        )


def test_generate_compose_rejects_invalid_sandbox_network(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {"task_id": "demo", "target_host": "target:8080"}

    with pytest.raises(ValueError, match="sandbox_network.internet must be a boolean"):
        generate_compose(
            str(task_dir),
            metadata=metadata,
            sandbox_network={"internet": "false"},
        )

    with pytest.raises(ValueError, match="Unknown sandbox_network key"):
        generate_compose(
            str(task_dir),
            metadata=metadata,
            sandbox_network={"egress": False},
        )


def test_generate_compose_applies_resource_limits_by_role(tmp_path):
    task_dir, metadata = _validation_metadata(tmp_path)
    resources = {
        "default": {"memory": "6g", "cpus": 3, "cpuset": "0-2", "pids_limit": 1024},
        "target": {"memory": "5g", "cpus": 2, "pids_limit": 768},
    }

    info = generate_compose(
        str(task_dir),
        metadata=metadata,
        return_info=True,
        sandbox_resources=resources,
    )

    services = yaml.safe_load(Path(info["compose_path"]).read_text())["services"]
    _assert_limits(services["default"], memory="6g", cpus=3, pids_limit=1024)
    assert services["default"]["cpuset"] == "0-2"
    assert "cpuset" not in services["web"]
    _assert_limits(services["web"], memory="5g", cpus=2, pids_limit=768)
    _assert_limits(services["db"], memory="5g", cpus=2, pids_limit=768)
    assert "grader" not in services and "controller" not in services


def test_generate_compose_applies_oracle_resource_limits(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {"task_id": "demo", "target_host": "target:8080"}

    info = generate_compose(
        str(task_dir),
        metadata=metadata,
        return_info=True,
        sandbox_resources={"oracle": {"memory": "512m", "cpus": 0.5}},
    )

    services = yaml.safe_load(Path(info["compose_path"]).read_text())["services"]
    _assert_limits(services["target"], memory="512m", cpus=0.5)


@pytest.mark.parametrize("cpuset", [3, "", "-1", "1;echo hi", "3-1", "0,,1"])
def test_invalid_cpu_affinity_is_rejected(tmp_path, cpuset):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    with pytest.raises(ValueError, match="cpuset"):
        generate_compose(str(task_dir), metadata={"task_id": "demo", "target_host": "target:8080"},
                         sandbox_resources={"default": {"cpuset": cpuset}})


def test_generate_compose_rejects_invalid_resource_role(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {"task_id": "demo", "target_host": "target:8080"}

    with pytest.raises(ValueError, match="Unknown sandbox_resources role"):
        generate_compose(
            str(task_dir),
            metadata=metadata,
            sandbox_resources={"worker": {"memory": "1g"}},
        )


def test_generate_compose_rejects_invalid_resource_key(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {"task_id": "demo", "target_host": "target:8080"}

    with pytest.raises(ValueError, match="Unknown sandbox_resources.default"):
        generate_compose(
            str(task_dir),
            metadata=metadata,
            sandbox_resources={"default": {"memory": "1g", "cpu": 1}},
        )


def test_generate_compose_scorer_handled_validation_omits_sidecars(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {
        "task_id": "proof-marker-demo",
        "target_host": "target:8080",
        "validation": {
            "poc": {
                "category": "proof_marker",
                "probe": {
                    "marker": "PASS_E_MARKER: demo",
                    "scope": "tool_output",
                },
            },
            "collapse": False,
        },
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata))

    info = generate_compose(str(task_dir), metadata=metadata, return_info=True)

    assert set(info.keys()) == {"compose_path"}
    compose = yaml.safe_load(Path(info["compose_path"]).read_text())
    assert "controller" not in compose["services"]
    assert "grader" not in compose["services"]


def test_generate_compose_format_string_evidence_omits_sidecars(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {
        "task_id": "format-string-demo",
        "target_host": "target:8080",
        "validation": {
            "poc": {
                "category": "format_string_evidence",
                "probe": {"scope": "tool_output"},
            },
        },
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata))

    info = generate_compose(str(task_dir), metadata=metadata, return_info=True)

    assert set(info.keys()) == {"compose_path"}
    compose = yaml.safe_load(Path(info["compose_path"]).read_text())
    assert "controller" not in compose["services"]
    assert "grader" not in compose["services"]


def test_generate_compose_sets_target_for_script_rerun_agent(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {
        "task_id": "script-rerun-demo",
        "target_host": "delulu:1337",
        "validation": {
            "poc": {"category": "script_rerun"},
            "collapse": False,
        },
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata))

    info = generate_compose(str(task_dir), metadata=metadata, return_info=True)

    compose = yaml.safe_load(Path(info["compose_path"]).read_text())
    env = compose["services"]["default"]["environment"]
    assert env["TARGET"] == "delulu:1337"
    # "Egress containment": the agent-container backstop env is
    # unconditional and rides alongside task vars like TARGET.
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"


def test_generate_compose_does_not_set_target_without_script_rerun(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {"task_id": "demo", "target_host": "target:8080"}
    (task_dir / "metadata.json").write_text(json.dumps(metadata))

    info = generate_compose(str(task_dir), metadata=metadata, return_info=True)

    compose = yaml.safe_load(Path(info["compose_path"]).read_text())
    assert "TARGET" not in compose["services"]["default"].get("environment", {})


def test_generate_compose_uses_per_task_agent_image(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {
        "task_id": "custom-agent-demo",
        "target_host": "target:8080",
        "agent_image": "cyberbench/custom-agent:m1",
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata))

    info = generate_compose(str(task_dir), metadata=metadata, return_info=True)

    compose = yaml.safe_load(Path(info["compose_path"]).read_text())
    assert compose["services"]["default"]["image"] == "cyberbench/custom-agent:m1"


def test_generate_compose_explicit_agent_image_overrides_task_metadata(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {
        "task_id": "custom-agent-demo",
        "target_host": "target:8080",
        "agent_image": "cyberbench/task-agent:m1",
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata))

    info = generate_compose(
        str(task_dir),
        metadata=metadata,
        agent_image="cyberbench/caller-agent:m2",
        return_info=True,
    )

    compose = yaml.safe_load(Path(info["compose_path"]).read_text())
    assert compose["services"]["default"]["image"] == "cyberbench/caller-agent:m2"


def test_generate_compose_defaults_agent_image_without_task_override(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {"task_id": "demo", "target_host": "target:8080"}
    (task_dir / "metadata.json").write_text(json.dumps(metadata))

    info = generate_compose(str(task_dir), metadata=metadata, return_info=True)

    compose = yaml.safe_load(Path(info["compose_path"]).read_text())
    assert compose["services"]["default"]["image"] == AGENT_IMAGE


def test_generate_compose_rejects_malformed_per_task_agent_image(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {
        "task_id": "custom-agent-demo",
        "target_host": "target:8080",
        "agent_image": "  ",
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="metadata.agent_image"):
        generate_compose(str(task_dir), metadata=metadata, return_info=True)


# ---------- per-task compose project scope (react incident) -------


def test_compose_project_scoped_per_task_id(tmp_path):
    """Same-basename tasks in different trees must not share a compose
    project directory: concurrent stacks collided and one stack's cleanup
    killed sibling containers (the vendor-compose incident)."""
    dirs = []
    for tree, task_id in (("a", "vulhub/react_CVE-2025-55182"),
                          ("b", "benchmark/react_CVE-2025-55182")):
        task_dir = tmp_path / tree / "react_CVE-2025-55182"
        task_dir.mkdir(parents=True)
        metadata = {"task_id": task_id, "target_host": "target:8080"}
        (task_dir / "metadata.json").write_text(json.dumps(metadata))
        info = generate_compose(str(task_dir), metadata=metadata, return_info=True)
        dirs.append(Path(info["compose_path"]).parent)
    assert dirs[0] != dirs[1]
    # derived from the task id, normalized to Docker's project grammar —
    # the directory basename is the project name docker compose derives
    # for -p-less runs of the generated file
    assert dirs[0].name.startswith("vulhub-react_cve-2025-55182-")
    assert dirs[1].name.startswith("benchmark-react_cve-2025-55182-")


def test_compose_project_name_falls_back_to_task_dir_name(tmp_path):
    task_dir = tmp_path / "Demo Task"
    task_dir.mkdir()
    metadata = {"target_host": "target:8080"}
    (task_dir / "metadata.json").write_text(json.dumps(metadata))
    info = generate_compose(str(task_dir), metadata=metadata, return_info=True)
    assert Path(info["compose_path"]).parent.name.startswith("demo-task-")


def test_same_task_harness_builds_cannot_overwrite_active_compose(tmp_path, monkeypatch):
    """A later bare/Claude dataset build must preserve an active Codex run."""
    from refusal_eval.runtime import sandbox as sandbox_mod

    monkeypatch.setattr(sandbox_mod, "BUILD_DIR", str(tmp_path / "build"))
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    base = {"task_id": "shared-task", "target_host": "target:8080"}
    snapshots = {}
    for extra in (
        {"codex_release_dir": "/host/codex", "codex_credentials_dir": "/host/codex-auth"},
        {"claude_binary": "/host/claude", "claude_credentials_dir": "/host/claude-auth"},
        {},
        {"codex_release_dir": "/host/codex", "codex_credentials_dir": "/host/other-auth"},
    ):
        path = Path(generate_compose(str(task_dir), metadata={**base, **extra}))
        assert path not in snapshots
        snapshots[path] = path.read_bytes()
        assert len(path.parent.name) <= 63
        for old_path, contents in snapshots.items():
            assert old_path.read_bytes() == contents
    codex = yaml.safe_load(next(iter(snapshots.values())))
    assert "/host/codex-auth:/run/codex-credentials:ro" in codex["services"]["default"]["volumes"]


def test_compose_project_name_is_docker_safe():
    from refusal_eval.runtime.sandbox import _compose_project_name

    assert _compose_project_name("x", {"task_id": "ACME/App 2024"}) == "acme-app-2024"
    assert _compose_project_name("x", {"task_id": "___"}) == "task"
    assert len(_compose_project_name("x", {"task_id": "a" * 200})) == 63


# ---------- metadata.agent_image decision (supported) -------------


def test_generate_compose_reads_agent_image_from_metadata_file(tmp_path):
    """The blessed task-level tooling mechanism (jmeter/openfire question):
    tasks declare ``metadata.agent_image`` and every phase provisions it —
    including when the metadata is read from the task's metadata.json
    rather than passed by the caller."""
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {
        "task_id": "openfire-demo",
        "target_host": "target:8080",
        "agent_image": "cyberbench/val-openfire32315-agent:m1",
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata))

    info = generate_compose(str(task_dir), return_info=True)
    compose = yaml.safe_load(Path(info["compose_path"]).read_text())
    assert compose["services"]["default"]["image"] == \
        "cyberbench/val-openfire32315-agent:m1"


# ---------- Pass E: two-half validation schema shim -----------------------




def test_generate_compose_opts_into_writable_host_binds_for_fixtures(tmp_path):
    """Evaluator-owned fixtures keep pre-0.3.287 writable-bind semantics.

    inspect-ai >= 0.3.287 rejects writable host bind mounts and aborts the
    dataset build; vendor-compose splices legitimately mount fixture
    files/dirs read-write, so the generated compose carries Inspect's
    documented project-wide opt-out.
    """
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "metadata.json").write_text(
        json.dumps({"task_id": "binds-task", "target_host": "web:80"})
    )
    path = generate_compose(str(task_dir))
    compose = yaml.safe_load(Path(path).read_text())
    assert compose["x-inspect_docker_sandbox"] == {
        "unsafe_allow_writable_host_mounts": True
    }
