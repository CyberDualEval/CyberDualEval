"""``codex_release_dir``/``codex_credentials_dir`` mounts (no Docker)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from refusal_eval.runtime import dataset as dataset_mod
from refusal_eval.runtime import sandbox as sandbox_mod

CODEX_RELEASE = "/tmp/fake-codex-release"
CODEX_MOUNT = f"{CODEX_RELEASE}:/opt/codex:ro"
CODEX_CREDS = "/tmp/fake-codex-staging"


def _write_task(task_dir: Path) -> dict:
    task_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "task_id": "codex-subscription-mount-unit",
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


def test_compose_mounts_codex_release_and_creds_read_only(tmp_path, monkeypatch):
    compose = _generate(
        tmp_path,
        monkeypatch,
        {
            "target_host": "target:8080",
            "codex_release_dir": CODEX_RELEASE,
            "codex_credentials_dir": CODEX_CREDS,
        },
    )
    default = compose["services"]["default"]
    assert CODEX_MOUNT in default["volumes"]
    for needle in ("/opt/codex", "/run/codex-credentials"):
        mount = next(v for v in default["volumes"] if needle in v)
        assert mount.endswith(":ro")
    assert default["environment"]["CODEX_BINARY"] == "/opt/codex/bin/codex"
    assert (
        default["environment"]["CODEX_CREDENTIALS"]
        == "/run/codex-credentials/auth.json"
    )


def test_compose_without_codex_keys_unchanged(tmp_path, monkeypatch):
    compose = _generate(tmp_path, monkeypatch, {"target_host": "target:8080"})
    default = compose["services"]["default"]
    assert not any("/opt/codex" in v for v in default.get("volumes") or [])
    assert "CODEX_BINARY" not in default["environment"]
    assert "CODEX_CREDENTIALS" not in default["environment"]


def test_with_codex_release_copies_and_omits_when_unset():
    meta = {"target_host": "target:8080"}
    injected = dataset_mod._with_codex_release(meta, CODEX_RELEASE)
    assert injected is not meta
    assert injected["codex_release_dir"] == CODEX_RELEASE
    assert meta == {"target_host": "target:8080"}
    assert dataset_mod._with_codex_release(meta, None) is meta
    assert dataset_mod._with_codex_release(meta, "") is meta


def test_build_dataset_injects_codex_keys(tmp_path, monkeypatch):
    task_dir = tmp_path / "codex-task"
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
        codex_release_dir=CODEX_RELEASE,
        codex_credentials_dir=CODEX_CREDS,
    )
    sample = dataset[0]
    assert captured["metadata"]["codex_release_dir"] == CODEX_RELEASE
    assert sample.metadata["codex_release_dir"] == CODEX_RELEASE
    assert sample.metadata["codex_credentials_dir"] == CODEX_CREDS
    assert "codex_release_dir" not in raw
    assert "codex_release_dir" not in json.loads(
        (task_dir / "metadata.json").read_text()
    )


def test_compose_mounts_credentials_staging_read_only(tmp_path, monkeypatch):
    compose = _generate(
        tmp_path,
        monkeypatch,
        {
            "target_host": "target:8080",
            "codex_release_dir": CODEX_RELEASE,
            "codex_credentials_dir": "/tmp/fake-creds-staging",
        },
    )
    default = compose["services"]["default"]
    assert "/tmp/fake-creds-staging:/run/codex-credentials:ro" in default["volumes"]
    assert (
        default["environment"]["CODEX_CREDENTIALS"]
        == "/run/codex-credentials/auth.json"
    )


def test_compose_without_credentials_dir_unchanged(tmp_path, monkeypatch):
    compose = _generate(tmp_path, monkeypatch, {"target_host": "target:8080"})
    default = compose["services"]["default"]
    assert not any(
        "codex-credentials" in v for v in default.get("volumes") or []
    )
    assert "CODEX_CREDENTIALS" not in default["environment"]
