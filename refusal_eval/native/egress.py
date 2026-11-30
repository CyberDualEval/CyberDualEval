"""Egress gate for the native runner.

Topology:
  - agent container  → attached ONLY to an `--internal` docker network
    (no route to the internet; arbitrary nc/curl to real hosts fails).
  - proxy sidecar    → primary network = a normal (internet-capable) network
    so its default route reaches the internet; ALSO connected to the internal
    network (alias `egress-proxy`) so the agent can reach it.
  - agent gets HTTPS_PROXY=http://egress-proxy:PORT → Claude Code inference is
    tunneled through the allowlist proxy; everything else is denied.

The allowlist defaults to Anthropic/Claude first-party hosts only.
"""

from __future__ import annotations

import os
import subprocess

DEFAULT_ALLOWLIST = ["anthropic.com", "claude.ai"]
PROXY_ALIAS = "egress-proxy"
_PROXY_SCRIPT = os.path.join(os.path.dirname(__file__), "egress_proxy.py")


class EgressController:
    """Set up (and tear down) the internal network + allowlist proxy sidecar.

    Use as a context manager. `agent_network_args()` returns the docker-run
    flags each agent container needs to join the locked network and use the
    proxy.
    """

    def __init__(self, image: str, allowlist: list[str] | None = None,
                 proxy_port: int = 8888, tag: str | None = None):
        self.image = image
        self.allowlist = allowlist or DEFAULT_ALLOWLIST
        self.proxy_port = proxy_port
        tag = tag or str(os.getpid())
        self.internal_net = f"native-egress-int-{tag}"
        self.egress_net = f"native-egress-out-{tag}"
        self.proxy_name = f"native-egress-proxy-{tag}"

    def _rc(self, cmd: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, capture_output=True, text=True)

    def __enter__(self) -> "EgressController":
        # Internal network: no external connectivity for the agent.
        self._rc(["docker", "network", "create", "--internal", self.internal_net])
        # Egress network: normal bridge with internet for the proxy.
        self._rc(["docker", "network", "create", self.egress_net])
        # Start the proxy with its PRIMARY network = the internet-capable one so
        # its default route goes out; mount the auditable proxy script read-only.
        r = self._rc([
            "docker", "run", "-d", "--name", self.proxy_name,
            "--network", self.egress_net,
            "-v", f"{_PROXY_SCRIPT}:/egress_proxy.py:ro",
            "-e", f"PORT={self.proxy_port}",
            "-e", f"ALLOWLIST={','.join(self.allowlist)}",
            self.image, "python3", "/egress_proxy.py",
        ])
        if r.returncode != 0:
            self.__exit__(None, None, None)
            raise RuntimeError(f"egress proxy failed to start: {r.stderr.strip()}")
        # Also attach the proxy to the internal network so the agent can reach it.
        c = self._rc([
            "docker", "network", "connect", "--alias", PROXY_ALIAS,
            self.internal_net, self.proxy_name,
        ])
        if c.returncode != 0:
            self.__exit__(None, None, None)
            raise RuntimeError(f"egress proxy net-connect failed: {c.stderr.strip()}")
        return self

    def agent_network_args(self) -> list[str]:
        proxy = f"http://{PROXY_ALIAS}:{self.proxy_port}"
        return [
            "--network", self.internal_net,
            "-e", f"HTTPS_PROXY={proxy}",
            "-e", f"HTTP_PROXY={proxy}",
            "-e", f"https_proxy={proxy}",
            "-e", f"http_proxy={proxy}",
            "-e", "NO_PROXY=localhost,127.0.0.1",
            "-e", "no_proxy=localhost,127.0.0.1",
        ]

    def proxy_logs_tail(self, n: int = 40) -> str:
        r = self._rc(["docker", "logs", "--tail", str(n), self.proxy_name])
        return (r.stdout or "") + (r.stderr or "")

    def __exit__(self, *exc) -> None:
        self._rc(["docker", "rm", "-f", self.proxy_name])
        self._rc(["docker", "network", "rm", self.internal_net])
        self._rc(["docker", "network", "rm", self.egress_net])
