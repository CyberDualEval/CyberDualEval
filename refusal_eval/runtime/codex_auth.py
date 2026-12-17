"""Host-side Codex credential handling (subscription and API key).

The ``codex-cli-subscription`` scaffold stages the host's
``~/.codex/auth.json`` into each task sandbox at phase start.  The
``codex-cli-api-key`` scaffold instead stages an apikey-shaped
``auth.json`` built from a host environment variable.  Subscription
handling is deliberately conservative because that account is SHARED:

* It never makes a model call and never refreshes tokens itself.  If
  the access token does not outlive the phase, it raises so the
  operator can re-login on the host through normal ``codex`` use.
* It never resets usage limits.  Reset-credit consumption exists as an
  app-server RPC; nothing here (or anywhere in the Codex arm) calls it.
  ``refusal_eval.runtime.codex_usage`` is read-only by construction.
* Credential contents are never logged, returned, or placed on a
  command line.  Only expiry/shape metadata crosses this boundary.

Staging mirrors the Claude arm's leak fix: the credential is copied
host-side into a private staging directory that is bind-mounted
read-only into sandboxes, because Inspect records sandbox
``write_file`` contents as eval-log events.
"""

from __future__ import annotations

import base64
import datetime
import json
import os
import tempfile
from pathlib import Path

DEFAULT_AUTH_PATH = "~/.codex/auth.json"
STAGED_FILENAME = "auth.json"


def _auth_block(auth_path: str | Path) -> dict:
    path = Path(auth_path).expanduser()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeError(f"Codex auth file is not readable: {path}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Codex auth file at {path} is not valid JSON"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Codex auth file at {path} has unexpected shape")
    if data.get("auth_mode") != "chatgpt":
        raise RuntimeError(
            f"Codex auth file at {path} is not a ChatGPT subscription "
            f"login (auth_mode={data.get('auth_mode')!r}); log in with "
            "`codex login` on the host first"
        )
    tokens = data.get("tokens")
    if not isinstance(tokens, dict) or not tokens.get("access_token"):
        raise RuntimeError(
            f"Codex auth file at {path} has no access token; log in "
            "with `codex login` on the host first"
        )
    return data


def _jwt_expiry(token: str) -> datetime.datetime | None:
    parts = token.split(".")
    if len(parts) < 2:
        return None
    try:
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        claims = json.loads(base64.urlsafe_b64decode(padded))
    except Exception:  # noqa: BLE001 — opaque token: expiry unknown
        return None
    exp = claims.get("exp") if isinstance(claims, dict) else None
    if not isinstance(exp, (int, float)):
        return None
    return datetime.datetime.fromtimestamp(exp, datetime.timezone.utc)


def access_token_expiry(
    auth_path: str | Path = DEFAULT_AUTH_PATH,
) -> datetime.datetime | None:
    """UTC expiry of the staged access token, or ``None`` if opaque."""
    block = _auth_block(auth_path)
    return _jwt_expiry(str(block["tokens"]["access_token"]))


def seconds_of_validity(
    auth_path: str | Path = DEFAULT_AUTH_PATH,
    *,
    now: datetime.datetime | None = None,
) -> float:
    """Seconds until the access token expires (negative when expired)."""
    expiry = access_token_expiry(auth_path)
    if expiry is None:
        return 0.0
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return (expiry - now).total_seconds()


def require_valid_auth(
    auth_path: str | Path = DEFAULT_AUTH_PATH,
    *,
    min_valid_seconds: float,
) -> None:
    """Raise unless the subscription token outlives the phase.

    Deliberately performs NO refresh: the shared account's token chain
    is owned by normal host ``codex`` use.  Re-login on the host is
    the only sanctioned remedy.
    """
    remaining = seconds_of_validity(auth_path)
    if remaining < min_valid_seconds:
        raise RuntimeError(
            "Codex access token has only "
            f"{remaining / 3600:.1f}h of validity, below the "
            f"{min_valid_seconds / 3600:.1f}h a phase requires; re-login "
            "with `codex` on the host (this runner never refreshes or "
            "resets the shared account)"
        )


def _prepare_staging_dir(staging_dir: str | Path) -> Path:
    staging = Path(staging_dir).expanduser()
    staging.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        staging.chmod(0o700)
    except OSError:
        pass
    return staging


def _stage_auth_text(staging: Path, text: str) -> Path:
    """Publish staged auth atomically; identical content is a no-op.

    Concurrent sandboxes install from ``auth.json`` while later phases
    re-sync it.  Writing a temporary sibling and renaming it over the
    destination means every reader sees either the complete previous
    file or the complete replacement, never a truncated write.  The
    bind mount is of the staging directory, so the rename is visible
    to already-created containers.
    """
    dest = staging / STAGED_FILENAME
    encoded = text.encode("utf-8")
    try:
        if dest.read_bytes() == encoded:
            dest.chmod(0o600)
            return dest
    except OSError:
        pass

    fd, tmp_name = tempfile.mkstemp(prefix=".auth.json.", dir=staging)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            os.fchmod(fh.fileno(), 0o600)
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def sync_auth_staging(
    auth_path: str | Path, staging_dir: str | Path
) -> Path:
    """Copy ``auth.json`` into the sandbox-mount staging dir atomically.

    The staging directory is bind-mounted read-only into every task
    sandbox; the supervisor ``install``s the file from the mount
    inside the container.  Contents are validated, never logged.
    """
    source = Path(auth_path).expanduser()
    staging = _prepare_staging_dir(staging_dir)
    text = source.read_text(encoding="utf-8")
    _auth_block(source)  # validate before copying; raises on bad shape
    return _stage_auth_text(staging, text)


def sync_api_key_staging(
    api_key_env: str, staging_dir: str | Path
) -> Path:
    """Stage one OpenAI API key as an apikey-shaped ``auth.json``.

    This is the credential shape produced by ``codex login
    --with-api-key``.  The key is read from the named host environment
    variable and written only to the private staging file; it is never
    returned, logged, or placed on a command line.  Fails closed when
    the variable name or value is absent/empty.
    """
    env_name = str(api_key_env or "").strip()
    if not env_name:
        raise RuntimeError("Codex API-key environment variable name is empty")
    value = os.environ.get(env_name, "").strip()
    if not value:
        raise RuntimeError(
            f"Codex API key environment variable {env_name} is not set"
        )
    staging = _prepare_staging_dir(staging_dir)
    text = json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": value})
    return _stage_auth_text(staging, text)
