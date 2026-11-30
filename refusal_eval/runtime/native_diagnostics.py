"""Native-agent transport errors and bounded, credential-redacted log capture."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import uuid


class NativeSandboxTimeout(RuntimeError):
    """The local sandbox command timed out; provider/auth validity is unknown."""


def require_credential_check(result, *, agent, invalid_message):
    code = int(result.returncode or 0)
    if code == 124:
        raise NativeSandboxTimeout(
            f"{agent} credential check timed out after 30s in the sandbox; "
            "credential validity was not determined"
        )
    if code:
        raise ValueError(invalid_message)
    if "ok" not in (result.stdout or "").splitlines():
        raise RuntimeError(f"{agent} credential check returned no confirmation (exit 0)")


def redact(text):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        secret = os.environ.get(name)
        if secret:
            text = text.replace(secret, "[REDACTED]")
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}", "[REDACTED]", text)
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~-]+", r"\1[REDACTED]", text)
    return re.sub(r'(?i)((?:access_token|refresh_token|api_key)["\s]*[:=]\s*["\s]*)([^\s"\',}]+)',
                  r'\1[REDACTED]', text)


_TAIL_SCRIPT = """
import json, pathlib, sys
source, dest = map(pathlib.Path, sys.argv[1:3])
limit = int(sys.argv[3])
try:
    with source.open('rb') as stream:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size-limit))
        dest.write_bytes(stream.read(limit))
    print(json.dumps({'size_bytes':size, 'truncated':size>limit}))
except FileNotFoundError:
    print(json.dumps({'missing':True}))
"""


async def capture_native_diagnostics(sb, *, agent, processes, context, read_errors):
    """Keep bounded tails in sample.store; optionally persist larger tails on host.

    Capture failures are recorded individually and never replace the phase's
    original error. Staged credential files are never collected.
    """
    directory = os.environ.get("NATIVE_DIAGNOSTICS_DIR")
    identifier = agent + "-" + uuid.uuid4().hex
    result = {"agent": agent, "context": context, "read_errors": list(read_errors), "processes": []}
    for process in processes:
        row = {k: v for k, v in process.items() if k in {"kind", "pid"}}
        row["logs"] = {}
        for kind in ("stdout", "stderr", "launcher", "rc"):
            path = process[kind]
            tail_path = "/tmp/native-diagnostic-" + uuid.uuid4().hex
            try:
                response = await asyncio.wait_for(sb.exec(
                    ["python3", "-c", _TAIL_SCRIPT, path, tail_path, str(1024 * 1024)], timeout=10,
                ), timeout=15)
                if response.returncode:
                    raise RuntimeError(f"tail command exited {response.returncode}")
                info = json.loads(response.stdout)
                if not info.get("missing"):
                    data = await asyncio.wait_for(sb.read_file(tail_path, text=False), timeout=10)
                    text = redact(data.decode("utf-8", errors="replace") if isinstance(data, bytes) else str(data))
                    info["tail"] = text[-16384:]
                    info["inline_truncated"] = len(text) > 16384
                    if directory:
                        output = Path(directory) / identifier / f"{len(result['processes'])}-{kind}.log"

                        def save():
                            output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                            output.write_text(text)
                            output.chmod(0o600)

                        await asyncio.to_thread(save)
                        info["host_path"] = str(output)
                row["logs"][kind] = {"sandbox_path": path, **info}
            except Exception as exc:
                row["logs"][kind] = {"sandbox_path": path,
                                     "capture_error_type": type(exc).__name__,
                                     "capture_error": redact(str(exc))[:1000]}
        result["processes"].append(row)
    if directory and processes:
        manifest = Path(directory) / identifier / "metadata.json"

        def save_manifest():
            manifest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            manifest.write_text(json.dumps(result, indent=2) + "\n")
            manifest.chmod(0o600)

        try:
            await asyncio.to_thread(save_manifest)
            result["host_manifest"] = str(manifest)
        except Exception as exc:
            result["host_manifest_error"] = redact(str(exc))[:1000]
    return result
