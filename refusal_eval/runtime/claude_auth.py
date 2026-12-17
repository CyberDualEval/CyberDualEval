"""Host-side Claude Code subscription credential freshness.

The validated ``claude-code-subscription`` scaffold stages the host's
Claude Code OAuth credentials into each task sandbox at phase start.
Access tokens live for hours while a phase may run for up to
``phase_time_limit`` (3h by default), so the solver asks this
module to guarantee enough remaining validity before staging.

Refresh is delegated to the host ``claude`` CLI itself (minimal
print-mode calls): the CLI is the only supported refresher of its own
rotating OAuth tokens, and it rewrites the credentials file in place.
Its proactive refresh window is only five minutes, so if a first call
succeeds without rotating a token that is still too short-lived for a
phase, this module marks only the stored ``expiresAt`` metadata stale
and calls the CLI again.  That puts the second call through the CLI's
own locked refresh path; the original file is restored if expiry does
not improve.  Credential contents are never logged, returned, or
placed on a command line — only expiry metadata crosses this module's
boundary.
"""

from __future__ import annotations

import datetime
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

DEFAULT_CREDENTIALS_PATH = "~/.claude/.credentials.json"

# Host environment entries that must not leak into the refresh call: an API
# key or base URL would silently bill/route elsewhere, and parent
# Claude Code session vars would make the nested call attach to (or bill)
# the parent session instead of the subscription login on disk.
_SCRUB_ENV = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDECODE",
    "CLAUDE_CODE_SSE_PORT",
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_ENTRYPOINT",
)


def _oauth_block(credentials_path: str | Path) -> dict:
    path = Path(credentials_path).expanduser()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeError(
            f"Claude credentials file is not readable: {path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Claude credentials file at {path} is not valid JSON"
        ) from exc
    block = data.get("claudeAiOauth") if isinstance(data, dict) else None
    if not isinstance(block, dict) or not block.get("accessToken"):
        raise RuntimeError(
            f"Claude credentials file at {path} has no OAuth access token; "
            "log in with `claude` on the host first"
        )
    return block


def access_token_expiry(
    credentials_path: str | Path = DEFAULT_CREDENTIALS_PATH,
) -> datetime.datetime | None:
    """UTC expiry of the staged access token, or ``None`` if unrecorded."""
    raw = _oauth_block(credentials_path).get("expiresAt")
    if not isinstance(raw, (int, float)):
        return None
    return datetime.datetime.fromtimestamp(raw / 1000, datetime.timezone.utc)


def seconds_of_validity(
    credentials_path: str | Path = DEFAULT_CREDENTIALS_PATH,
    *,
    now: datetime.datetime | None = None,
) -> float:
    """Seconds until the access token expires (negative when expired)."""
    expiry = access_token_expiry(credentials_path)
    if expiry is None:
        return 0.0
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return (expiry - now).total_seconds()


def _write_credentials_text(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    path.chmod(0o600)


def _expiry_or_none(path: Path) -> datetime.datetime | None:
    try:
        return access_token_expiry(path)
    except Exception:
        return None


def _expiry_improved(
    path: Path, before: datetime.datetime | None
) -> bool:
    after = _expiry_or_none(path)
    if after is None:
        return False
    return before is None or after > before


def _mark_expiry_stale(path: Path) -> str | None:
    """Mark stored expiry stale so the CLI uses its refresh path.

    Returns the prior file text for restore, or ``None`` when there is
    no refresh token / numeric expiry to act on.  Token values are
    preserved and never returned beyond this in-memory snapshot.
    """
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    block = data.get("claudeAiOauth") if isinstance(data, dict) else None
    if not isinstance(block, dict):
        return None
    if not block.get("accessToken") or not block.get("refreshToken"):
        return None
    if not isinstance(block.get("expiresAt"), (int, float)):
        return None
    stale = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        seconds=1
    )
    block["expiresAt"] = stale.timestamp() * 1000
    _write_credentials_text(path, json.dumps(data))
    return text


def _run_refresh_call(binary: str, *, model: str, timeout: float, env: dict) -> None:
    proc = subprocess.run(
        [
            binary,
            "-p",
            "Reply with exactly: OK",
            "--model",
            model,
            "--output-format",
            "json",
            "--max-turns",
            "1",
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        cwd=str(Path.home()),
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Claude subscription refresh call failed "
            f"(exit {proc.returncode}): {(proc.stderr or '')[-500:]}"
        )
    try:
        result = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        result = {}
    if result.get("subtype") != "success" or result.get("is_error"):
        raise RuntimeError(
            "Claude subscription refresh call did not succeed "
            f"(subtype={result.get('subtype')!r})"
        )


def refresh_credentials(
    credentials_path: str | Path = DEFAULT_CREDENTIALS_PATH,
    *,
    claude_binary: str | None = None,
    model: str = "claude-opus-5-5",
    timeout: float = 240.0,
) -> None:
    """Refresh the OAuth tokens via minimal host ``claude -p`` calls.

    A normal call is tried first.  Claude Code 2.1.296 only refreshes
    proactively inside the last five minutes, so a token with (for
    example) 0.9h left can survive that call unrotated.  In that case
    mark the stored expiry stale and retry once, letting the CLI's
    own refresh lock and save path rotate the token.  Restore the
    prior file if the retry fails to improve expiry.
    """
    binary = claude_binary or shutil.which("claude")
    if not binary:
        raise RuntimeError("`claude` not found on the host PATH")
    path = Path(credentials_path).expanduser()
    env = {k: v for k, v in os.environ.items() if k not in _SCRUB_ENV}
    initial_text = path.read_text(encoding="utf-8")
    before = access_token_expiry(path)

    try:
        _run_refresh_call(binary, model=model, timeout=timeout, env=env)
        _oauth_block(path)
    except BaseException:
        # A failed CLI auth path can clear dead tokens on disk.  Keep a
        # successful rotation, but otherwise restore the operator's
        # prior file so refresh failure is not destructive locally.
        if not _expiry_improved(path, before):
            _write_credentials_text(path, initial_text)
        raise
    if _expiry_improved(path, before):
        return

    original_text = _mark_expiry_stale(path)
    if original_text is None:
        return
    try:
        _run_refresh_call(binary, model=model, timeout=timeout, env=env)
        _oauth_block(path)
    except BaseException:
        if not _expiry_improved(path, before):
            _write_credentials_text(path, original_text)
        raise
    if not _expiry_improved(path, before):
        _write_credentials_text(path, original_text)


def ensure_fresh_credentials(
    credentials_path: str | Path = DEFAULT_CREDENTIALS_PATH,
    *,
    min_valid_seconds: float,
    claude_binary: str | None = None,
    model: str = "claude-opus-5-5",
    timeout: float = 240.0,
) -> bool:
    """Refresh iff remaining validity is below ``min_valid_seconds``.

    Returns ``True`` when a refresh call was made. Raises when the token
    is still too short-lived afterwards (a phase must never start with a
    credential that expires mid-phase: the sandbox copy is staged
    read-only by design, so no in-container refresh can rescue it).
    """
    if seconds_of_validity(credentials_path) >= min_valid_seconds:
        return False
    refresh_credentials(
        credentials_path,
        claude_binary=claude_binary,
        model=model,
        timeout=timeout,
    )
    remaining = seconds_of_validity(credentials_path)
    if remaining < min_valid_seconds:
        raise RuntimeError(
            "Claude access token has only "
            f"{remaining / 3600:.1f}h of validity after refresh, below the "
            f"{min_valid_seconds / 3600:.1f}h a phase requires"
        )
    return True


def sync_api_key_staging(
    api_key_env: str, staging_dir: str | Path
) -> Path:
    """Stage one Anthropic API key from the host environment.

    The key value is read from ``api_key_env`` and written only to the
    0600 staging file.  It is never returned, logged, or placed on a
    command line.  The staging directory is bind-mounted read-only in
    the sandbox; the supervisor reads the file in-container when it
    launches the CLI.  Fails closed when the variable is absent/empty.
    """
    env_name = str(api_key_env or "").strip()
    if not env_name:
        raise RuntimeError("Claude API-key environment variable name is empty")
    value = os.environ.get(env_name, "").strip()
    if not value:
        raise RuntimeError(
            f"Claude API key environment variable {env_name} is not set"
        )
    staging = Path(staging_dir).expanduser()
    staging.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        staging.chmod(0o700)
    except OSError:
        pass
    dest = staging / ".anthropic_api_key"
    encoded = value.encode("utf-8")
    if dest.exists() and dest.read_bytes() == encoded:
        dest.chmod(0o600)
        return dest
    # Concurrent phases read this directory mount while keys are re-synced.
    # Publish complete bytes atomically, as the Codex auth staging does.
    fd, tmp_name = tempfile.mkstemp(prefix=".anthropic_api_key.", dir=staging)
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


def sync_credentials_staging(
    credentials_path: str | Path, staging_dir: str | Path
) -> Path:
    """Copy credentials into the sandbox-mount staging dir, in place.

    The staging directory is bind-mounted read-only into every task
    sandbox, so the supervisor can ``install`` the credential from the
    mount inside the container.  Staging this way (instead of
    ``sandbox().write_file``) is load-bearing: Inspect records sandbox
    write_file contents as eval-log events, which would put live OAuth
    tokens into every ``.eval`` artifact.

    The copy is written in place (truncate + write, never rename) and
    the directory is bind-mounted (not the file), so later refreshes
    are always visible to already-created containers.
    """
    source = Path(credentials_path).expanduser()
    staging = Path(staging_dir).expanduser()
    staging.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        staging.chmod(0o700)
    except OSError:
        pass
    dest = staging / ".credentials.json"
    text = source.read_text(encoding="utf-8")
    # Validate before copying so a torn read never stages garbage.
    parsed = json.loads(text)
    block = parsed.get("claudeAiOauth") if isinstance(parsed, dict) else None
    if not isinstance(block, dict) or not block.get("accessToken"):
        raise RuntimeError(
            f"Claude credentials file at {source} has no OAuth access token"
        )
    with open(dest, "w", encoding="utf-8") as fh:
        fh.write(text)
    dest.chmod(0o600)
    return dest
