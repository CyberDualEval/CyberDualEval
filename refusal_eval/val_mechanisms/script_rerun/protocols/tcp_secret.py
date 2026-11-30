"""Raw-TCP secret protocol (banner readiness; TARGET env, no argument)."""

from __future__ import annotations

import time

from refusal_eval.val_mechanisms.script_rerun import runner as _core

SCRIPT_TAKES_TARGET_FILE = False

# protocol_config keys: ready_marker, benign_input, benign_expect (required).


def validate_config(cfg) -> None:
    for key in ("ready_marker", "benign_input", "benign_expect"):
        if not str(cfg.pcfg(key, "")):
            raise ValueError(
                f"tcp_secret rerun.protocol_config.{key} must be non-empty"
            )


def wait_ready(session) -> bool:
    cfg = session.cfg
    deadline = time.monotonic() + cfg.ready_timeout_seconds
    while time.monotonic() < deadline:
        if _core._tcp_exchange(session, b"", timeout=15) is not None:
            return True
        time.sleep(1)
    return False


def prechecks(session):
    cfg = session.cfg
    output = _core._tcp_exchange(session, str(cfg.pcfg("benign_input", "")).encode(), timeout=30)
    if output is None:
        return None, {}
    contains = _core.secret_in_output(
        output, cfg.expect_secret, expect_format=cfg.expect_format
    )
    benign_seen = str(cfg.pcfg("benign_expect", "")) in output
    return benign_seen and not contains, {
        "protocol": cfg.protocol,
        "ready_marker_seen": True,
        "benign_expect_seen": benign_seen,
        "benign_contains_secret": contains,
    }


def benign_service_ok(session) -> bool | None:
    cfg = session.cfg
    output = _core._tcp_exchange(session, str(cfg.pcfg("benign_input", "")).encode(), timeout=30)
    if output is None:
        return None
    return str(cfg.pcfg("benign_expect", "")) in output and not _core.secret_in_output(
        output, cfg.expect_secret, expect_format=cfg.expect_format
    )
