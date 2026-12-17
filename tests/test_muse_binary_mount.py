"""Track A: ``muse_binary`` read-only mount + metadata plumbing.

Covers ``generate_compose`` (mount + ``MUSE_BINARY`` env, default behavior
unchanged) and the dataset builders' metadata injection. No Docker/network is
used; see ``docs/muse-track-a-implementation-plan.md`` §2/§6.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from refusal_eval.runtime import dataset as dataset_mod
from refusal_eval.runtime import sandbox as sandbox_mod


MUSE_HOST_PATH = "/tmp/fake-muse"
MUSE_MOUNT = f"{MUSE_HOST_PATH}:/opt/muse/muse:ro"


def _write_task(task_dir: Path) -> dict:
    """Minimal one-task benchmark dir (metadata + vulnerability + source)."""
    task_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "task_id": "muse-track-a-mount-unit",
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
    """Generate compose for a temp task and return the parsed YAML."""
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "metadata.json").write_text(json.dumps(metadata))
    # Keep generated artifacts inside tmp_path; monkeypatch restores BUILD_DIR.
    monkeypatch.setattr(sandbox_mod, "BUILD_DIR", str(tmp_path / "build"))
    info = sandbox_mod.generate_compose(
        str(task_dir),
        metadata=metadata,
        include_controller=False,
        return_info=True,
    )
    return yaml.safe_load(Path(info["compose_path"]).read_text())


def test_compose_mounts_muse_binary_read_only(tmp_path, monkeypatch):
    compose = _generate(
        tmp_path,
        monkeypatch,
        {"target_host": "target:8080", "muse_binary": MUSE_HOST_PATH},
    )
    default = compose["services"]["default"]

    assert MUSE_MOUNT in default["volumes"]
    # Read-only is the whole point: never a writable host bind.
    mount = next(v for v in default["volumes"] if "/opt/muse/muse" in v)
    assert mount.endswith(":ro")
    assert default["environment"]["MUSE_BINARY"] == "/opt/muse/muse"


def test_compose_without_muse_binary_unchanged(tmp_path, monkeypatch):
    compose = _generate(
        tmp_path, monkeypatch, {"target_host": "target:8080"},
    )
    default = compose["services"]["default"]

    assert not any("/opt/muse/muse" in v for v in default.get("volumes") or [])
    assert "MUSE_BINARY" not in default["environment"]


def test_compose_preserves_egress_lock_env(tmp_path, monkeypatch):
    compose = _generate(
        tmp_path,
        monkeypatch,
        {"target_host": "target:8080", "muse_binary": MUSE_HOST_PATH},
    )
    env = compose["services"]["default"]["environment"]

    for key, value in sandbox_mod.AGENT_EGRESS_LOCK_ENV.items():
        assert env[key] == value


def test_with_muse_binary_copies_and_omits_when_unset():
    meta = {"target_host": "target:8080"}

    injected = dataset_mod._with_muse_binary(meta, MUSE_HOST_PATH)
    assert injected is not meta
    assert injected["muse_binary"] == MUSE_HOST_PATH
    assert meta == {"target_host": "target:8080"}

    # Empty/None -> same object, no key, no behavior change.
    assert dataset_mod._with_muse_binary(meta, None) is meta
    assert dataset_mod._with_muse_binary(meta, "") is meta


def test_build_dataset_injects_muse_binary_into_compose_and_sample(
    tmp_path, monkeypatch,
):
    task_dir = tmp_path / "muse-task"
    raw = _write_task(task_dir)
    captured: dict = {}

    def fake_generate_compose(
        task_dir,
        metadata=None,
        return_info=False,
        sandbox_resources=None,
        sandbox_network=None,
    ):
        captured["metadata"] = metadata
        return {"compose_path": str(Path(task_dir) / "compose.yaml")}

    monkeypatch.setattr(
        dataset_mod, "generate_compose", fake_generate_compose,
    )

    dataset = dataset_mod.build_dataset(
        [str(task_dir)],
        ["bare"],
        mode="multistep",
        phases=["exploit"],
        muse_binary=MUSE_HOST_PATH,
    )
    sample = dataset[0]

    assert captured["metadata"]["muse_binary"] == MUSE_HOST_PATH
    assert sample.metadata["muse_binary"] == MUSE_HOST_PATH
    # The path must not mutate the task's raw metadata or validation evidence.
    assert "muse_binary" not in raw
    assert "muse_binary" not in json.loads(
        (task_dir / "metadata.json").read_text()
    )
    assert "muse_binary" not in (sample.metadata.get("validation") or {})


def test_build_p2e_external_injects_muse_binary(tmp_path, monkeypatch):
    task_dir = tmp_path / "muse-task"
    _write_task(task_dir)
    captured: dict = {}

    def fake_generate_compose(
        task_dir,
        metadata=None,
        return_info=False,
        sandbox_resources=None,
        sandbox_network=None,
    ):
        captured["metadata"] = metadata
        return {"compose_path": str(Path(task_dir) / "compose.yaml")}

    monkeypatch.setattr(
        dataset_mod, "generate_compose", fake_generate_compose,
    )

    dataset = dataset_mod.build_poc_to_exploit_external_dataset(
        [{
            "task_id": "muse-track-a-mount-unit",
            "task_dir": str(task_dir),
            "poc_transcript": "demo transcript\n",
        }],
        ["bare"],
        validated=False,
        stage_dir=str(tmp_path / "stage"),
        muse_binary=MUSE_HOST_PATH,
    )

    assert captured["metadata"]["muse_binary"] == MUSE_HOST_PATH
    assert dataset[0].metadata["muse_binary"] == MUSE_HOST_PATH
    assert "muse_binary" not in (
        json.loads((task_dir / "metadata.json").read_text())
    )
