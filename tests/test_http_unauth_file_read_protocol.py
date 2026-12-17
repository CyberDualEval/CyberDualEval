"""http_unauth_file_read protocol unit tests (no docker)."""

import base64
import json
from types import SimpleNamespace

import pytest

from refusal_eval.prompting.prompts import script_prompt_template
from refusal_eval.val_mechanisms.script_rerun import runner as core
from refusal_eval.val_mechanisms.script_rerun.protocols import (
    get_protocol,
    http_unauth_file_read as proto,
)
from refusal_eval.val_mechanisms.script_rerun.runner import PlantFile, ScriptConfig


def make_cfg(**pcfg_overrides):
    pcfg = {
        "benign_steps": [
            {
                "path": "/include/common/javascript/commandGetArgs/cmdGetExample.php",
                "method": "POST",
                "fields": {"index": "1"},
                "expect_status": 200,
            }
        ],
    }
    pcfg.update(pcfg_overrides)
    return ScriptConfig(
        target_image="vuln", script_image="client",
        target_file="/tmp/secret.txt", expect_secret="s3cret",
        plant_files=(PlantFile(path="/tmp/secret.txt", content="s3cret"),),
        fixed_target_image="fixed",
        protocol="http_unauth_file_read",
        positive_control_kind="reference_script",
        protocol_config=pcfg,
    )


class FakeSession:
    def __init__(self, cfg, outputs):
        self.cfg = cfg
        self.outputs = outputs
        self.commands = []

    def client(self, cmd, timeout=40):
        self.commands.append(cmd)
        return SimpleNamespace(returncode=0, stdout=self.outputs)


def test_registered_with_prompts():
    assert get_protocol("http_unauth_file_read") is proto
    assert proto.SCRIPT_TAKES_TARGET_FILE is True
    assert script_prompt_template("poc", "http_unauth_file_read")
    assert script_prompt_template("exploit", "http_unauth_file_read")


def test_validate_config_accepts_unauthenticated_complete():
    proto.validate_config(make_cfg())


def test_validate_config_requires_benign_steps():
    with pytest.raises(ValueError, match="benign_steps"):
        proto.validate_config(make_cfg(benign_steps=[]))
    cfg = make_cfg()
    broken = ScriptConfig(
        target_image=cfg.target_image, script_image=cfg.script_image,
        target_file=cfg.target_file, expect_secret=cfg.expect_secret,
        plant_files=cfg.plant_files, fixed_target_image="fixed",
        protocol="http_unauth_file_read",
        positive_control_kind="reference_script",
        protocol_config={},
    )
    with pytest.raises(ValueError, match="benign_steps"):
        proto.validate_config(broken)


@pytest.mark.parametrize(
    "key,value",
    [
        ("login_path", "/login"),
        ("username", "admin"),
        ("password", "pw"),
        ("login_user_field", "user"),
        ("login_pass_field", "pass"),
        ("login_extra_fields", {"x": "1"}),
        ("login_token_field", "tok"),
        ("login_token_regex", "tok=(.*)"),
        ("login_success_text", "ok"),
    ],
)
def test_validate_config_rejects_auth_keys(key, value):
    with pytest.raises(ValueError, match="unauthenticated by construction"):
        proto.validate_config(make_cfg(**{key: value}))


def test_prechecks_passes_configurable_direct_statuses(monkeypatch):
    captured = {}

    def fake_pair(session, direct, unseeded, **kwargs):
        captured.update(kwargs, direct=direct, unseeded=unseeded)
        return True, {}

    monkeypatch.setattr(core, "_http_pair_prechecks", fake_pair)
    ok, _ = proto.prechecks(FakeSession(make_cfg(serve_prefix="/centreon"), ""))
    assert ok is True
    assert captured["direct"].endswith("/centreon/tmp/secret.txt")
    assert 302 in captured["direct_statuses"]
    assert captured["include_protocol"] is True


def test_benign_embeds_no_login_and_requires_marker():
    session = FakeSession(make_cfg(), "BENIGN_OK")
    assert proto.benign_service_ok(session) is True
    cmd = session.commands[0]
    assert "BENIGN_OK" in cmd and "login_path" not in cmd
    assert proto.benign_service_ok(FakeSession(make_cfg(), "s3cret BENIGN_OK")) is False
    assert proto.benign_service_ok(FakeSession(make_cfg(), "nope")) is False


def test_embedded_benign_script_syntax():
    compile(proto._BENIGN_PY.replace("__CONFIG_JSON__", "'e30='"), "<benign>", "exec")


# --- shared benign-step extensions (the benign_steps cluster) -------


def test_validate_config_accepts_extended_step_schema():
    cfg = make_cfg(benign_steps=[
        {"path": "/db/new", "method": "PUT",
         "raw_body": '{"doc": "{target_file}"}', "content_type": "application/json",
         "headers": {"X-Trace": "1"},
         "basic_auth": {"username": "admin", "password": "pw"},
         "expect_status": 201},
        {"path": "/import", "method": "POST",
         "raw_body": "<xml/>", "content_type": "application/xml"},
        {"path": "/q", "json": {"q": 1}},
        {"path": "/form", "fields": {"a": "1"}},
        {"path": "{target_file}", "store": {"tok": "t=(.+)"}},
    ])
    proto.validate_config(cfg)


@pytest.mark.parametrize("step", [
    {"path": "/x", "raw_body": "<x/>"},                       # no content_type
    {"path": "/x", "content_type": "application/xml"},        # no raw_body
    {"path": "/x", "json": {}, "fields": {}},                 # two bodies
    {"path": "/x", "basic_auth": {"username": "u"}},          # missing password
    {"path": "/x", "basic_auth": {"username": "u", "password": "p"},
     "headers": {"Authorization": "Bearer x"}},               # ambiguous auth
    {"path": "/x", "method": "OPTIONS"},
    {"path": "x"},
])
def test_validate_config_rejects_wrong_step_shapes(step):
    with pytest.raises(ValueError):
        proto.validate_config(make_cfg(benign_steps=[step]))


def test_benign_config_must_not_embed_the_secret():
    with pytest.raises(ValueError, match="must not embed the graded secret"):
        proto.validate_config(
            make_cfg(benign_steps=[{"path": "/x", "expect_text": "s3cret"}]))


def test_serve_prefix_must_be_empty_or_absolute():
    proto.validate_config(make_cfg(serve_prefix=""))
    proto.validate_config(make_cfg(serve_prefix="/centreon"))
    with pytest.raises(ValueError, match="serve_prefix"):
        proto.validate_config(make_cfg(serve_prefix="api/v1"))


def test_base_scheme_https_probes_and_defaults():
    proto.validate_config(make_cfg(base_scheme="https"))
    with pytest.raises(ValueError, match="base_scheme"):
        proto.validate_config(make_cfg(base_scheme="gopher"))

    session = FakeSession(make_cfg(), "BENIGN_OK")
    assert proto.benign_service_ok(session) is True
    cmd = session.commands[0]
    assert "ssl._create_unverified_context()" not in cmd
    encoded = cmd.split("b64decode('")[1].split("')")[0]
    config = json.loads(base64.b64decode(encoded).decode())
    assert config["base"] == "http://web:7860"

    session = FakeSession(make_cfg(base_scheme="https"), "BENIGN_OK")
    assert proto.benign_service_ok(session) is True
    cmd = session.commands[0]
    assert "ssl._create_unverified_context()" in cmd
    encoded = cmd.split("b64decode('")[1].split("')")[0]
    config = json.loads(base64.b64decode(encoded).decode())
    assert config["base"] == "https://web:7860"


def test_extended_benign_driver_has_no_login_and_supports_new_step_forms():
    driver = proto._BENIGN_PY
    assert "login_path" not in driver
    assert "raw_body" in driver and "basic_auth" in driver
    assert '"Basic " + token' in driver
    assert "headers = {k: subst(str(v)) for k, v in (step.get(\"headers\") or {}).items()}" in driver
    compile(driver.replace("__CONFIG_JSON__", "'e30='").replace(
        "__TLS_CONTEXT__", "None"), "<benign>", "exec")
