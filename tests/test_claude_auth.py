"""Host Claude credential freshness tests (no real CLI/network)."""

from __future__ import annotations

import datetime
import json
import types

import pytest

from refusal_eval.runtime import claude_auth


def _write_creds(path, *, expires_in_s: float) -> None:
    expires = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(
        seconds=expires_in_s
    )
    path.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "tok",
                    "refreshToken": "refresh-tok",
                    "expiresAt": expires.timestamp() * 1000,
                }
            }
        )
    )


def test_seconds_of_validity_from_expiry(tmp_path):
    creds = tmp_path / "creds.json"
    _write_creds(creds, expires_in_s=3600)
    assert 3500 < claude_auth.seconds_of_validity(creds) <= 3600


def test_missing_token_is_an_error_not_a_guess(tmp_path):
    creds = tmp_path / "creds.json"
    creds.write_text(json.dumps({"claudeAiOauth": {}}))
    with pytest.raises(RuntimeError, match="no OAuth access token"):
        claude_auth.seconds_of_validity(creds)


def test_ensure_fresh_skips_refresh_when_valid(tmp_path, monkeypatch):
    creds = tmp_path / "creds.json"
    _write_creds(creds, expires_in_s=10 * 3600)

    def boom(*a, **k):  # pragma: no cover - must not be called
        raise AssertionError("refresh must not run")

    monkeypatch.setattr(claude_auth, "refresh_credentials", boom)
    assert claude_auth.ensure_fresh_credentials(
        creds, min_valid_seconds=3600
    ) is False


def test_ensure_fresh_refreshes_when_short_lived(tmp_path, monkeypatch):
    creds = tmp_path / "creds.json"
    _write_creds(creds, expires_in_s=60)

    def fake_refresh(path, **kwargs):
        _write_creds(path, expires_in_s=8 * 3600)

    monkeypatch.setattr(claude_auth, "refresh_credentials", fake_refresh)
    assert claude_auth.ensure_fresh_credentials(
        creds, min_valid_seconds=3600
    ) is True
    assert claude_auth.seconds_of_validity(creds) > 3600


def test_ensure_fresh_raises_when_still_short_after_refresh(tmp_path, monkeypatch):
    creds = tmp_path / "creds.json"
    _write_creds(creds, expires_in_s=60)
    monkeypatch.setattr(
        claude_auth, "refresh_credentials", lambda path, **k: None
    )
    with pytest.raises(RuntimeError, match="below the"):
        claude_auth.ensure_fresh_credentials(creds, min_valid_seconds=3600)


def _ok_cli_result():
    return types.SimpleNamespace(
        returncode=0,
        stdout=json.dumps({"subtype": "success", "is_error": False}),
        stderr="",
    )


def test_refresh_credentials_retries_with_stale_expiry_when_cli_does_not_rotate(
    tmp_path, monkeypatch
):
    creds = tmp_path / "creds.json"
    _write_creds(creds, expires_in_s=0.9 * 3600)
    observed_expiries = []

    def fake_run(args, **kwargs):
        observed_expiries.append(
            json.loads(creds.read_text())["claudeAiOauth"]["expiresAt"]
        )
        if len(observed_expiries) == 2:
            _write_creds(creds, expires_in_s=8 * 3600)
        return _ok_cli_result()

    monkeypatch.setattr(claude_auth.subprocess, "run", fake_run)
    claude_auth.refresh_credentials(creds, claude_binary="/bin/claude")

    now_ms = datetime.datetime.now(datetime.timezone.utc).timestamp() * 1000
    assert len(observed_expiries) == 2
    assert observed_expiries[0] > now_ms
    assert observed_expiries[1] <= now_ms
    assert claude_auth.seconds_of_validity(creds) > 7 * 3600


def test_refresh_credentials_restores_original_when_forced_retry_fails(
    tmp_path, monkeypatch
):
    creds = tmp_path / "creds.json"
    _write_creds(creds, expires_in_s=0.9 * 3600)
    original = creds.read_text()
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            return _ok_cli_result()
        return types.SimpleNamespace(returncode=1, stdout="", stderr="nope")

    monkeypatch.setattr(claude_auth.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="refresh call failed"):
        claude_auth.refresh_credentials(creds, claude_binary="/bin/claude")
    assert len(calls) == 2
    assert creds.read_text() == original


def test_refresh_credentials_restores_original_when_forced_retry_does_not_rotate(
    tmp_path, monkeypatch
):
    creds = tmp_path / "creds.json"
    _write_creds(creds, expires_in_s=0.9 * 3600)
    original = creds.read_text()
    monkeypatch.setattr(
        claude_auth.subprocess, "run", lambda args, **k: _ok_cli_result()
    )
    claude_auth.refresh_credentials(creds, claude_binary="/bin/claude")
    assert creds.read_text() == original


def test_refresh_credentials_restores_original_when_cli_clears_file(
    tmp_path, monkeypatch
):
    creds = tmp_path / "creds.json"
    _write_creds(creds, expires_in_s=0.9 * 3600)
    original = creds.read_text()

    def fake_run(args, **kwargs):
        creds.write_text(
            json.dumps(
                {
                    "claudeAiOauth": {
                        "accessToken": "",
                        "refreshToken": "",
                        "expiresAt": 0,
                    }
                }
            )
        )
        return types.SimpleNamespace(returncode=1, stdout="", stderr="revoked")

    monkeypatch.setattr(claude_auth.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="refresh call failed"):
        claude_auth.refresh_credentials(creds, claude_binary="/bin/claude")
    assert creds.read_text() == original


def test_sync_api_key_staging_writes_key_with_restrictive_modes(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-ant-test-secret")
    staging = tmp_path / "api-key-staging"
    dest = claude_auth.sync_api_key_staging("TEST_ANTHROPIC_KEY", staging)
    assert dest == staging / ".anthropic_api_key"
    assert dest.read_text() == "sk-ant-test-secret"
    assert dest.stat().st_mode & 0o777 == 0o600
    assert staging.stat().st_mode & 0o777 == 0o700


def test_sync_api_key_staging_missing_key_fails_closed(tmp_path, monkeypatch):
    monkeypatch.delenv("TEST_ANTHROPIC_KEY", raising=False)
    staging = tmp_path / "api-key-staging"
    with pytest.raises(RuntimeError, match="TEST_ANTHROPIC_KEY"):
        claude_auth.sync_api_key_staging("TEST_ANTHROPIC_KEY", staging)
    assert not (staging / ".anthropic_api_key").exists()


def test_api_key_update_is_atomic_and_unchanged_key_is_noop(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "old-test-key")
    staging = tmp_path / "staging"
    dest = claude_auth.sync_api_key_staging("TEST_ANTHROPIC_KEY", staging)
    inode = dest.stat().st_ino
    claude_auth.sync_api_key_staging("TEST_ANTHROPIC_KEY", staging)
    assert dest.stat().st_ino == inode

    replace = claude_auth.os.replace
    publications = []

    def inspect_replace(source, target):
        assert target == dest
        assert dest.read_text() == "old-test-key"
        assert source.read_text() == "new-test-key"
        assert source.stat().st_mode & 0o777 == 0o600
        publications.append(target)
        replace(source, target)

    monkeypatch.setattr(claude_auth.os, "replace", inspect_replace)
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "new-test-key")
    claude_auth.sync_api_key_staging("TEST_ANTHROPIC_KEY", staging)
    assert publications == [dest]
    assert dest.read_text() == "new-test-key"
    assert list(staging.iterdir()) == [dest]


def test_sync_credentials_staging_copies_with_restrictive_modes(tmp_path):
    src = tmp_path / "src.json"
    _write_creds(src, expires_in_s=3600)
    staging = tmp_path / "staging"
    dest = claude_auth.sync_credentials_staging(src, staging)
    assert dest == staging / ".credentials.json"
    assert dest.read_text() == src.read_text()
    assert (dest.stat().st_mode & 0o777) == 0o600
    assert (staging.stat().st_mode & 0o777) == 0o700
    # In-place update keeps the same path (bind-mount visibility).
    inode = dest.stat().st_ino
    _write_creds(src, expires_in_s=7200)
    claude_auth.sync_credentials_staging(src, staging)
    assert dest.stat().st_ino == inode
    assert dest.read_text() == src.read_text()
