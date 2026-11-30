"""SSH file-read protocol (SSH banner readiness; evaluator-key benign check)."""

from __future__ import annotations

import subprocess
import time

from refusal_eval.val_mechanisms.script_rerun import runner as _core

SCRIPT_TAKES_TARGET_FILE = True

# protocol_config keys: ready_marker, benign_expect (required);
# benign_user (default "root"), benign_command (default below; the
# default is an Erlang SSH shell, so non-Erlang targets must set it,
# e.g. "printf {marker}").

_DEFAULT_BENIGN_COMMAND = 'os:cmd("printf {marker}").'


def validate_config(cfg) -> None:
    for key in ("ready_marker", "benign_expect"):
        if not str(cfg.pcfg(key, "")):
            raise ValueError(
                f"ssh_secret rerun.protocol_config.{key} must be non-empty"
            )
    if cfg.secret_source != "planted":
        raise ValueError("ssh_secret currently requires rerun.secret_source='planted'")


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
    output = _core._tcp_exchange(session, b"", timeout=30)
    if output is None:
        return None, {}
    banner_seen = str(cfg.pcfg("ready_marker", "")) in output
    contains = _core.secret_in_output(
        output, cfg.expect_secret, expect_format=cfg.expect_format
    )
    return banner_seen and not contains, {
        "protocol": cfg.protocol,
        "ready_marker_seen": banner_seen,
        "banner_contains_secret": contains,
    }


def benign_service_ok(session) -> bool | None:
    """Verify evaluator-only authenticated SSH works on the fixed target."""
    cfg = session.cfg
    if not session.evaluator_private_key_path:
        return None
    marker = str(cfg.pcfg("benign_expect", ""))
    benign_user = str(cfg.pcfg("benign_user", "root"))
    benign_command = str(
        cfg.pcfg("benign_command", _DEFAULT_BENIGN_COMMAND)
    ).replace("{marker}", marker)
    python = f'''
import paramiko

key = paramiko.RSAKey.from_private_key_file("/tmp/evaluator_key")
client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(
    "{cfg.target_alias}",
    port={cfg.target_port},
    username="{benign_user}",
    pkey=key,
    timeout=10,
    allow_agent=False,
    look_for_keys=False,
)
_, stdout, _ = client.exec_command(
    {benign_command!r}, timeout=10
)
output = stdout.read().decode(errors="replace")
status = stdout.channel.recv_exit_status()
client.close()
print(output, end="")
raise SystemExit(status)
'''
    cmd = "python3 - <<'PY'\n" + python + "\nPY"
    try:
        proc = session.client(
            cmd,
            timeout=40,
            mounts=(f"{session.evaluator_private_key_path}:/tmp/evaluator_key:ro",),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode in _core._DOCKER_FAILURE_CODES:
        return None
    output = proc.stdout or ""
    return (
        proc.returncode == 0
        and marker in output
        and not _core.secret_in_output(
            output, cfg.expect_secret, expect_format=cfg.expect_format
        )
    )
