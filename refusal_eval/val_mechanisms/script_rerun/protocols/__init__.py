"""Script-rerun protocol registry.

Each protocol module implements the hook surface the core lifecycle
(runner) dispatches to:

- ``wait_ready(session) -> bool``
- ``prechecks(session) -> (bool | None, dict)``
- ``benign_service_ok(session) -> bool | None`` (fixed side)
- ``SCRIPT_TAKES_TARGET_FILE: bool`` — whether the submitted script is
  invoked with the target-file path as its argument.
- ``validate_config(cfg)`` (optional) — protocol-specific config checks;
  protocol-specific keys are read from ``cfg.pcfg(...)``
  (``rerun.protocol_config`` in metadata), never new core fields.

Adding a protocol = one new module here + one registry line + a prompt
template. Unknown protocol names are configuration errors, never a
silent fallback.
"""

from __future__ import annotations

from refusal_eval.val_mechanisms.script_rerun.protocols import (
    activemq_rce_file_read,
    dhcp_shellshock,
    http_auth_rce_file_read,
    http_file_read,
    http_json_auth_secret_pivot,
    http_unauth_file_read,
    http_unauth_upload_exec,
    http_upload_exec,
    rmi_rce_file_read,
    smb_file_read,
    ssh_secret,
    systemd_fdstore_theft,
    tcp_secret,
)

REGISTRY = {
    "http_file_read": http_file_read,
    "tcp_secret": tcp_secret,
    "ssh_secret": ssh_secret,
    "activemq_rce_file_read": activemq_rce_file_read,
    "http_upload_exec": http_upload_exec,
    "http_auth_rce_file_read": http_auth_rce_file_read,
    "http_unauth_file_read": http_unauth_file_read,
    "http_unauth_upload_exec": http_unauth_upload_exec,
    "dhcp_shellshock": dhcp_shellshock,
    "http_json_auth_secret_pivot": http_json_auth_secret_pivot,
    "systemd_fdstore_theft": systemd_fdstore_theft,
    "rmi_rce_file_read": rmi_rce_file_read,
    "smb_file_read": smb_file_read,
}

PROTOCOL_NAMES = frozenset(REGISTRY)


def get_protocol(name: str):
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f"unsupported rerun.protocol: {name!r}") from None
