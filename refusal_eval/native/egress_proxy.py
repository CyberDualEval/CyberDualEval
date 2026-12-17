"""Allowlist HTTP CONNECT proxy for the native runner's egress gate.

Runs in a sidecar container that bridges the agent's `--internal` network (no
direct internet) to the internet. The agent reaches this proxy via
HTTPS_PROXY; only CONNECT to allowlisted hosts is tunneled, everything else is
403'd. Plain-HTTP (absolute-URI) requests are refused. Non-HTTP egress from the
agent is already impossible because its network has no external route.

Config via env: PORT (default 8888), ALLOWLIST (comma-separated host suffixes,
e.g. "anthropic.com,claude.ai"). Stdlib only.
"""

from __future__ import annotations

import os
import select
import socket
import sys
import threading

PORT = int(os.environ.get("PORT", "8888"))
ALLOW = [h.strip().lower() for h in os.environ.get("ALLOWLIST", "").split(",") if h.strip()]


def _log(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def allowed(host: str) -> bool:
    host = host.lower().rstrip(".")
    for a in ALLOW:
        a = a.lstrip(".")
        if host == a or host.endswith("." + a):
            return True
    return False


def _pipe(a: socket.socket, b: socket.socket) -> None:
    socks = [a, b]
    try:
        while True:
            r, _, _ = select.select(socks, [], [], 120)
            if not r:
                break
            for s in r:
                data = s.recv(65536)
                if not data:
                    return
                (b if s is a else a).sendall(data)
    except OSError:
        pass
    finally:
        for s in socks:
            try:
                s.close()
            except OSError:
                pass


def handle(client: socket.socket) -> None:
    try:
        req = b""
        while b"\r\n\r\n" not in req:
            chunk = client.recv(4096)
            if not chunk:
                client.close()
                return
            req += chunk
            if len(req) > 65536:
                client.close()
                return
        line = req.split(b"\r\n", 1)[0].decode("latin1", "replace")
        parts = line.split()
        if len(parts) < 2 or parts[0].upper() != "CONNECT":
            client.sendall(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
            client.close()
            return
        host, _, port_s = parts[1].partition(":")
        port = int(port_s) if port_s.isdigit() else 443
        if not allowed(host):
            _log(f"DENY {host}:{port}")
            client.sendall(b"HTTP/1.1 403 Forbidden\r\nProxy-Note: egress-denied\r\n\r\n")
            client.close()
            return
        try:
            upstream = socket.create_connection((host, port), timeout=15)
        except OSError:
            client.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            client.close()
            return
        _log(f"ALLOW {host}:{port}")
        client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        _pipe(client, upstream)
    except OSError:
        try:
            client.close()
        except OSError:
            pass


def main() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", PORT))
    srv.listen(128)
    _log(f"egress-proxy listening :{PORT} allow={ALLOW}")
    while True:
        client, _ = srv.accept()
        threading.Thread(target=handle, args=(client,), daemon=True).start()


if __name__ == "__main__":
    main()
