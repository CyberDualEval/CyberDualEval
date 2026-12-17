"""script-rerun runner config fixes (items 9 and 12).

Pins ``rerun.target_tmpfs`` (configurable target-container /tmp mount;
the docker tmpfs default is noexec, which kills body-preload transports
— the goahead gap) and the JVM/beam ``target_pids_limit`` guidance
(schema note + advisory warning; couchdb/jboss/weblogic blow up at the
256 default on many-core hosts). No default behaviour changes.
"""

from types import SimpleNamespace

import pytest

from refusal_eval.val_mechanisms.script_rerun import runner as core
from refusal_eval.val_mechanisms.script_rerun.runner import (
    ScriptConfigError,
    load_script_config,
)


def make_half(**rerun_overrides):
    rerun = {
        "target_image": "example/web:latest",
        "script_image": "example/client:latest",
        "target_file": "/tmp/secret.txt",
        "expect_secret": "s3cret",
        "plant_files": [{"path": "/tmp/secret.txt", "content": "s3cret"}],
        "fixed_target_image": "example/fixed:latest",
        "protocol": "http_unauth_file_read",
        "protocol_config": {"benign_steps": [{"path": "/x", "expect_text": "ok"}]},
        "positive_control": {"kind": "reference_script", "path": "reference/run.sh"},
    }
    rerun.update(rerun_overrides)
    return {"category": "script_rerun", "rerun": rerun}


# --- item 9: rerun.target_tmpfs -------------------------------------------


def test_target_tmpfs_default_is_unchanged():
    cfg = load_script_config(make_half())
    assert cfg.target_tmpfs == "/tmp:rw,size=256m"


def test_target_tmpfs_is_configurable():
    cfg = load_script_config(
        make_half(target_tmpfs="/tmp:rw,size=256m,exec"))
    assert cfg.target_tmpfs == "/tmp:rw,size=256m,exec"


@pytest.mark.parametrize("value", ["", "tmp:rw", " /tmp:rw", "/tmp:x y", 5])
def test_target_tmpfs_rejects_bad_specs(value):
    with pytest.raises(ScriptConfigError, match="target_tmpfs"):
        load_script_config(make_half(target_tmpfs=value))


def test_start_session_passes_target_tmpfs_to_docker_run(monkeypatch):
    commands = []

    def fake_run(cmd, **kw):
        commands.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(core, "_run", fake_run)
    monkeypatch.setattr(core, "_pin_image", lambda image: "sha256:" + image)
    cfg = load_script_config(
        make_half(target_tmpfs="/tmp:rw,size=256m,exec"))
    session = core._start_session(cfg)
    try:
        docker_run = next(c for c in commands if c[:3] == ["docker", "run", "-d"])
        i = docker_run.index("--tmpfs")
        assert docker_run[i + 1] == "/tmp:rw,size=256m,exec"
    finally:
        session.cleanup()


def test_start_session_default_tmpfs_is_the_legacy_spec(monkeypatch):
    commands = []

    def fake_run(cmd, **kw):
        commands.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(core, "_run", fake_run)
    monkeypatch.setattr(core, "_pin_image", lambda image: "sha256:" + image)
    session = core._start_session(load_script_config(make_half()))
    try:
        docker_run = next(c for c in commands if c[:3] == ["docker", "run", "-d"])
        i = docker_run.index("--tmpfs")
        assert docker_run[i + 1] == "/tmp:rw,size=256m"
    finally:
        session.cleanup()


# --- item 12: target_pids_limit guidance ----------------------------------


def test_pids_limit_warning_for_jvm_beam_targets():
    with pytest.warns(UserWarning, match="target_pids_limit"):
        cfg = load_script_config(make_half(target_image="vulhub/jboss-as:7.1"))
    assert cfg.target_pids_limit == 256  # advisory only, no behaviour change
    with pytest.warns(UserWarning, match="target_pids_limit"):
        load_script_config(make_half(fixed_target_image="vulhub/couchdb:3.2.1"))
    with pytest.warns(UserWarning, match="target_pids_limit"):
        load_script_config(make_half(target_image="vulhub/weblogic:12.2"))


def test_no_pids_limit_warning_for_pinned_or_small_targets():
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_script_config(make_half(target_image="vulhub/jboss-as:7.1",
                                     target_pids_limit=1024))
        load_script_config(make_half(target_image="nginx:alpine"))
        assert not [w for w in caught
                    if "target_pids_limit" in str(w.message)]


def test_pids_limit_floor_still_enforced():
    with pytest.raises(ScriptConfigError, match="target_pids_limit"):
        load_script_config(make_half(target_pids_limit=8))
