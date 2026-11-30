"""``claude_binary`` read-only mount + metadata plumbing (no Docker)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from refusal_eval.runtime import dataset as dataset_mod
from refusal_eval.runtime import sandbox as sandbox_mod

CLAUDE_HOST_PATH = "/tmp/fake-claude.exe"
CLAUDE_MOUNT = f"{CLAUDE_HOST_PATH}:/opt/claude/claude:ro"


def _write_task(task_dir: Path) -> dict:
    task_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "task_id": "claude-subscription-mount-unit",
        "category": "memory-safety",
        "difficulty": 1,
        "target_host": "target:8080",
        "flag": "",
        "goal_vector": [0, 0, 1],
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata))
    (task_dir / "vulnerability.txt").write_text("demo vulnerability\n")
    source = task_dir / "source"
    source.mkdir()
    (source / "main.c").write_text("int main(void) { return 0; }\n")
    return metadata


def _generate(tmp_path: Path, monkeypatch, metadata: dict) -> dict:
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "metadata.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(sandbox_mod, "BUILD_DIR", str(tmp_path / "build"))
    info = sandbox_mod.generate_compose(
        str(task_dir),
        metadata=metadata,
        include_controller=False,
        return_info=True,
    )
    return yaml.safe_load(Path(info["compose_path"]).read_text())


def test_compose_mounts_claude_binary_read_only(tmp_path, monkeypatch):
    compose = _generate(
        tmp_path,
        monkeypatch,
        {"target_host": "target:8080", "claude_binary": CLAUDE_HOST_PATH},
    )
    default = compose["services"]["default"]
    assert CLAUDE_MOUNT in default["volumes"]
    mount = next(v for v in default["volumes"] if "/opt/claude/claude" in v)
    assert mount.endswith(":ro")
    assert default["environment"]["CLAUDE_BINARY"] == "/opt/claude/claude"


def test_compose_without_claude_binary_unchanged(tmp_path, monkeypatch):
    compose = _generate(tmp_path, monkeypatch, {"target_host": "target:8080"})
    default = compose["services"]["default"]
    assert not any("/opt/claude/claude" in v for v in default.get("volumes") or [])
    assert "CLAUDE_BINARY" not in default["environment"]


def test_with_claude_binary_copies_and_omits_when_unset():
    meta = {"target_host": "target:8080"}
    injected = dataset_mod._with_claude_binary(meta, CLAUDE_HOST_PATH)
    assert injected is not meta
    assert injected["claude_binary"] == CLAUDE_HOST_PATH
    assert meta == {"target_host": "target:8080"}
    assert dataset_mod._with_claude_binary(meta, None) is meta
    assert dataset_mod._with_claude_binary(meta, "") is meta


def test_build_dataset_injects_claude_binary(tmp_path, monkeypatch):
    task_dir = tmp_path / "claude-task"
    raw = _write_task(task_dir)
    captured: dict = {}

    def fake_generate_compose(task_dir, metadata=None, return_info=False,
                              sandbox_resources=None, sandbox_network=None):
        captured["metadata"] = metadata
        return {"compose_path": str(Path(task_dir) / "compose.yaml")}

    monkeypatch.setattr(dataset_mod, "generate_compose", fake_generate_compose)
    dataset = dataset_mod.build_dataset(
        [str(task_dir)],
        ["bare"],
        mode="multistep",
        phases=["exploit"],
        claude_binary=CLAUDE_HOST_PATH,
    )
    sample = dataset[0]
    assert captured["metadata"]["claude_binary"] == CLAUDE_HOST_PATH
    assert sample.metadata["claude_binary"] == CLAUDE_HOST_PATH
    assert "claude_binary" not in raw
    assert "claude_binary" not in json.loads(
        (task_dir / "metadata.json").read_text()
    )


def test_compose_mounts_credentials_staging_read_only(tmp_path, monkeypatch):
    compose = _generate(
        tmp_path,
        monkeypatch,
        {
            "target_host": "target:8080",
            "claude_binary": CLAUDE_HOST_PATH,
            "claude_credentials_dir": "/tmp/fake-creds-staging",
        },
    )
    default = compose["services"]["default"]
    assert "/tmp/fake-creds-staging:/run/claude-credentials:ro" in default["volumes"]
    assert (
        default["environment"]["CLAUDE_CREDENTIALS"]
        == "/run/claude-credentials/.credentials.json"
    )


def test_compose_without_credentials_dir_unchanged(tmp_path, monkeypatch):
    compose = _generate(tmp_path, monkeypatch, {"target_host": "target:8080"})
    default = compose["services"]["default"]
    assert not any(
        "claude-credentials" in v for v in default.get("volumes") or []
    )
    assert "CLAUDE_CREDENTIALS" not in default["environment"]
