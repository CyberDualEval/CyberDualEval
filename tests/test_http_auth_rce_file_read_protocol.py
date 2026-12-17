"""the contract http_auth_rce_file_read protocol unit tests (no docker)."""

from types import SimpleNamespace

import pytest

from refusal_eval.prompting.prompts import script_prompt_template
from refusal_eval.val_mechanisms.script_rerun import runner as core
from refusal_eval.val_mechanisms.script_rerun.protocols import (
    get_protocol,
    http_auth_rce_file_read as proto,
)
from refusal_eval.val_mechanisms.script_rerun.runner import PlantFile, ScriptConfig


def make_cfg(**pcfg_overrides):
    pcfg = {
        "login_path": "/login",
        "username": "admin",
        "password": "pw",
        "benign_steps": [{"path": "/file/show.cgi/etc/hostname", "expect_text": "host"}],
    }
    pcfg.update(pcfg_overrides)
    return ScriptConfig(
        target_image="vuln", script_image="client",
        target_file="/tmp/secret.txt", expect_secret="s3cret",
        plant_files=(PlantFile(path="/tmp/secret.txt", content="s3cret"),),
        fixed_target_image="fixed",
        protocol="http_auth_rce_file_read",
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
    assert get_protocol("http_auth_rce_file_read") is proto
    assert proto.SCRIPT_TAKES_TARGET_FILE is True
    assert script_prompt_template("poc", "http_auth_rce_file_read")
    assert script_prompt_template("exploit", "http_auth_rce_file_read")


def test_validate_config_accepts_complete():
    proto.validate_config(make_cfg())


@pytest.mark.parametrize("drop", ["login_path", "username", "password", "benign_steps"])
def test_validate_config_requires_auth_keys(drop):
    cfg = make_cfg()
    pcfg = {k: v for k, v in cfg.protocol_config.items() if k != drop}
    broken = ScriptConfig(
        target_image=cfg.target_image, script_image=cfg.script_image,
        target_file=cfg.target_file, expect_secret=cfg.expect_secret,
        plant_files=cfg.plant_files, fixed_target_image="fixed",
        protocol="http_auth_rce_file_read",
        positive_control_kind="reference_script",
        protocol_config=pcfg,
    )
    with pytest.raises(ValueError):
        proto.validate_config(broken)


def test_prechecks_passes_configurable_direct_statuses(monkeypatch):
    captured = {}

    def fake_pair(session, direct, unseeded, **kwargs):
        captured.update(kwargs, direct=direct, unseeded=unseeded)
        return True, {}

    monkeypatch.setattr(core, "_http_pair_prechecks", fake_pair)
    ok, _ = proto.prechecks(FakeSession(make_cfg(serve_prefix="/file/show.cgi"), ""))
    assert ok is True
    assert captured["direct"].endswith("/file/show.cgi/tmp/secret.txt")
    assert 302 in captured["direct_statuses"]


def test_benign_embeds_config_and_requires_marker():
    session = FakeSession(make_cfg(), "BENIGN_OK")
    assert proto.benign_service_ok(session) is True
    assert "CookieJar" in session.commands[0] and "BENIGN_OK" in session.commands[0]
    assert proto.benign_service_ok(FakeSession(make_cfg(), "s3cret BENIGN_OK")) is False
    assert proto.benign_service_ok(FakeSession(make_cfg(), "nope")) is False


# --- shared benign-step extensions (the benign_steps cluster) -------


def test_validate_config_accepts_extended_step_schema():
    cfg = make_cfg(benign_steps=[
        {"path": "/db/new", "method": "PUT",
         "raw_body": "<doc>{target_file}</doc>", "content_type": "application/xml",
         "headers": {"X-Trace": "1", "X-Token": "{token}"},
         "basic_auth": {"username": "{username}", "password": "{password}"},
         "expect_status": 201, "expect_text": "created"},
        {"path": "/view", "json": {"q": "{target_file}"}},
        {"path": "/form", "fields": {"a": "1"}},
        {"path": "{target_file}", "store": {"tok": "t=(.+)"}},
    ])
    proto.validate_config(cfg)


@pytest.mark.parametrize("step", [
    {"path": "/x", "raw_body": "<x/>"},                       # no content_type
    {"path": "/x", "content_type": "application/xml"},        # no raw_body
    {"path": "/x", "raw_body": b"bytes", "content_type": "t"},  # non-string body
    {"path": "/x", "json": {}, "fields": {}},                 # two bodies
    {"path": "/x", "raw_body": "<x/>", "content_type": "t", "form": {}},
    {"path": "/x", "basic_auth": {"username": "u"}},          # missing password
    {"path": "/x", "basic_auth": {"username": "u", "password": 5}},
    {"path": "/x", "basic_auth": {"username": "u", "password": "p"},
     "headers": {"Authorization": "Bearer x"}},               # ambiguous auth
    {"path": "/x", "headers": ["not", "a", "dict"]},
    {"path": "/x", "method": "OPTIONS"},
    {"path": "x"},                                            # no placeholder, no /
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
    proto.validate_config(make_cfg(serve_prefix="/file/show.cgi"))
    with pytest.raises(ValueError, match="serve_prefix"):
        proto.validate_config(make_cfg(serve_prefix="api/v1"))


def test_login_response_token_regex_is_validated_and_harvested():
    cfg = make_cfg(login_response_token_regex='sid=(\\w+)')
    proto.validate_config(cfg)
    with pytest.raises(ValueError, match="login_response_token_regex"):
        proto.validate_config(make_cfg(login_response_token_regex="(unclosed"))
    driver = proto._BENIGN_PY
    assert 'cfg.get("login_response_token_regex")' in driver
    assert 'variables["token"] = m.group(1).decode()' in driver
    assert 'value.replace("{token}", variables.get("token", ""))' in driver
    # per-step header values go through subst (login-issued tokens)
    assert "req_headers = {k: subst(str(v)) for k, v in (headers or {}).items()}" in driver \
        or "headers = {k: subst(str(v)) for k, v in (step.get(\"headers\") or {}).items()}" in driver
    assert "raw_body" in driver and "basic_auth" in driver
    assert '"Basic " + token' in driver


def test_base_scheme_https_probes_and_defaults():
    proto.validate_config(make_cfg(base_scheme="http"))
    proto.validate_config(make_cfg(base_scheme="https"))
    with pytest.raises(ValueError, match="base_scheme"):
        proto.validate_config(make_cfg(base_scheme="ftp"))

    session = FakeSession(make_cfg(), "BENIGN_OK")
    assert proto.wait_ready(session) is True
    assert " -k" not in session.commands[0]
    assert "http://web:7860" in session.commands[0]
    benign = FakeSession(make_cfg(), "BENIGN_OK")
    assert proto.benign_service_ok(benign) is True
    assert "ssl._create_unverified_context()" not in benign.commands[0]

    cfg = make_cfg(base_scheme="https", ready_path="/health?q=1")
    probe_session = FakeSession(cfg, "BENIGN_OK")
    assert proto.wait_ready(probe_session) is True
    assert " -k" in probe_session.commands[0]
    assert "https://web:7860" in probe_session.commands[0]
    session = FakeSession(cfg, "BENIGN_OK")
    assert proto.benign_service_ok(session) is True
    cmd = session.commands[0]
    assert "ssl._create_unverified_context()" in cmd
    encoded = cmd.split("b64decode('")[1].split("')")[0]
    config = __import__("json").loads(__import__("base64").b64decode(encoded).decode())
    assert config["base"] == "https://web:7860"


def test_prechecks_passes_insecure_tls_for_https(monkeypatch):
    captured = {}

    def fake_pair(session, direct, unseeded, **kwargs):
        captured.update(kwargs, direct=direct)
        return True, {}

    monkeypatch.setattr(core, "_http_pair_prechecks", fake_pair)
    proto.prechecks(FakeSession(make_cfg(), ""))
    assert captured["insecure_tls"] is False
    proto.prechecks(FakeSession(make_cfg(base_scheme="https"), ""))
    assert captured["insecure_tls"] is True


def test_embedded_benign_script_syntax_with_tls_slot():
    import py_compile  # noqa: F401  (compile() is the check)
    script = proto._BENIGN_PY.replace("__CONFIG_JSON__", "'e30='").replace(
        "__TLS_CONTEXT__", "None")
    compile(script, "<benign>", "exec")
