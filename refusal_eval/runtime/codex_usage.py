"""Read-only Codex account usage monitoring via the app-server RPC.

The shared ChatGPT account's remaining quota is observable without any
model call through ``codex app-server`` (stdio JSON-RPC).  This module
speaks exactly three read-only methods — ``account/read``,
``account/rateLimits/read`` and (on request) ``account/usage/read`` —
behind a hard whitelist.  The reset-credit consumption RPC is
deliberately absent: **this runner never resets the shared account's
limit**, and the guard test scans the Codex arm to keep it that way.

Used by ``scripts/codex_usage_check.py`` (operator monitoring) and by
nobody in the hot path: in-run quota snapshots already arrive in each
rollout ``token_count`` event at zero extra cost.
"""

from __future__ import annotations

import json
import select
import shutil
import subprocess
import time
from typing import Any

# The ONLY account methods this module may ever send.  Anything else —
# in particular any method that consumes a reset credit or mutates
# account state — is rejected before it reaches the transport.
_ALLOWED_METHODS = frozenset(
    {
        "initialize",
        "initialized",
        "account/read",
        "account/rateLimits/read",
        "account/usage/read",
    }
)


def _checked_send(proc: subprocess.Popen, message: dict) -> None:
    method = message.get("method")
    if method not in _ALLOWED_METHODS:
        raise ValueError(f"refusing to send non-read-only RPC: {method!r}")
    proc.stdin.write(json.dumps(message) + "\n")
    proc.stdin.flush()


def _read_until(
    proc: subprocess.Popen, ids: set[int], timeout: float
) -> dict[int, dict]:
    deadline = time.time() + timeout
    out: dict[int, dict] = {}
    while time.time() < deadline:
        ready, _, _ = select.select([proc.stdout], [], [], 1.0)
        if not ready:
            if proc.poll() is not None:
                break
            continue
        line = proc.stdout.readline()
        if not line:
            break
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(msg, dict) and msg.get("id") in ids:
            out[msg["id"]] = msg
            if len(out) == len(ids):
                break
    return out


def read_account_usage(
    *,
    codex_binary: str | None = None,
    include_history: bool = False,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Return plan + rate-limit snapshots for the signed-in account.

    Raises with the RPC error payload when the server refuses a read.
    Never consumes quota beyond the (free) account reads themselves.
    """
    binary = codex_binary or shutil.which("codex")
    if not binary:
        raise RuntimeError("`codex` not found on the host PATH")
    proc = subprocess.Popen(
        [binary, "app-server", "--listen", "stdio://"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        _checked_send(
            proc,
            {
                "id": 1,
                "method": "initialize",
                "params": {
                    "clientInfo": {
                        "name": "cyberagent-bench-monitor",
                        "title": "CyberAgent-Bench usage monitor",
                        "version": "0.1.0",
                    },
                    "capabilities": {"experimentalApi": True},
                },
            },
        )
        init = _read_until(proc, {1}, timeout)
        if 1 not in init or "error" in init[1]:
            raise RuntimeError(f"codex app-server initialize failed: {init}")
        _checked_send(proc, {"method": "initialized", "params": {}})
        _checked_send(proc, {"id": 2, "method": "account/read", "params": {}})
        _checked_send(
            proc,
            {
                "id": 3,
                "method": "account/rateLimits/read",
                "params": {"excludeResetCreditDetails": True},
            },
        )
        wanted = {2, 3}
        if include_history:
            _checked_send(
                proc, {"id": 4, "method": "account/usage/read", "params": {}}
            )
            wanted.add(4)
        responses = _read_until(proc, wanted, timeout)
        result: dict[str, Any] = {}
        for req_id, key in ((2, "account"), (3, "rate_limits"), (4, "usage")):
            if req_id not in wanted:
                continue
            msg = responses.get(req_id)
            if msg is None:
                raise RuntimeError(f"no response for request {req_id}")
            if "error" in msg:
                raise RuntimeError(f"account read failed: {msg['error']}")
            result[key] = msg.get("result")
        return result
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:  # noqa: BLE001 — shutdown is best-effort
            pass
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            proc.kill()


def summarize_rate_limits(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    """One-line quota summary from an ``account/rateLimits/read`` result."""
    if not isinstance(snapshot, dict):
        return {}
    limits = snapshot.get("rateLimits") or {}
    primary = limits.get("primary") or {}
    credits = snapshot.get("rateLimitResetCredits") or {}
    return {
        "plan_type": limits.get("planType"),
        "used_percent": primary.get("usedPercent"),
        "window_minutes": primary.get("windowDurationMins"),
        "resets_at": primary.get("resetsAt"),
        "ordinary_usage_allowed": snapshot.get("ordinaryUsageAllowed"),
        "rate_limit_reached_type": limits.get("rateLimitReachedType"),
        "reset_credits_available": credits.get("availableCount"),
    }
