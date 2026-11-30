"""Codex auth staging + read-only usage-monitor tests (no network)."""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path

import pytest

from refusal_eval.runtime import codex_auth, codex_usage

REPO_ROOT = Path(__file__).resolve().parent.parent


def _jwt(exp: int) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"none"}').rstrip(b"=").decode()
    payload = (
        base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode())
        .rstrip(b"=")
        .decode()
    )
    return f"{header}.{payload}.sig"


def _write_auth(path, *, exp_offset_s: float, mode: str = "chatgpt") -> None:
    import time

    exp = int(time.time() + exp_offset_s)
    path.write_text(
        json.dumps(
            {
                "auth_mode": mode,
                "tokens": {"access_token": _jwt(exp), "refresh_token": "r"},
                "last_refresh": "2026-11-06T03:13:07Z",
            }
        )
    )


def test_require_valid_auth_accepts_long_lived_token(tmp_path):
    auth = tmp_path / "auth.json"
    _write_auth(auth, exp_offset_s=10 * 86400)
    codex_auth.require_valid_auth(auth, min_valid_seconds=3600)
    assert codex_auth.seconds_of_validity(auth) > 9 * 86400


def test_require_valid_auth_rejects_short_lived_without_refresh(tmp_path):
    auth = tmp_path / "auth.json"
    _write_auth(auth, exp_offset_s=60)
    before = auth.read_bytes()
    with pytest.raises(RuntimeError, match="never refreshes"):
        codex_auth.require_valid_auth(auth, min_valid_seconds=3600)
    assert auth.read_bytes() == before  # untouched: no refresh attempt


def test_require_valid_auth_rejects_api_key_mode(tmp_path):
    auth = tmp_path / "auth.json"
    _write_auth(auth, exp_offset_s=86400, mode="apikey")
    with pytest.raises(RuntimeError, match="not a ChatGPT subscription"):
        codex_auth.require_valid_auth(auth, min_valid_seconds=60)


def test_sync_auth_staging_copies_with_private_modes(tmp_path):
    auth = tmp_path / "auth.json"
    _write_auth(auth, exp_offset_s=86400)
    staging = tmp_path / "staging"
    dest = codex_auth.sync_auth_staging(auth, staging)
    assert dest == staging / "auth.json"
    assert dest.read_text() == auth.read_text()
    assert (dest.stat().st_mode & 0o777) == 0o600
    assert (staging.stat().st_mode & 0o777) == 0o700


def test_sync_api_key_staging_writes_apikey_auth_with_private_modes(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TEST_OPENAI_KEY", "[REDACTED]")
    staging = tmp_path / "api-key-staging"
    dest = codex_auth.sync_api_key_staging("TEST_OPENAI_KEY", staging)
    assert dest == staging / "auth.json"
    assert json.loads(dest.read_text()) == {
        "auth_mode": "apikey",
        "OPENAI_API_KEY": "[REDACTED]",
    }
    assert dest.stat().st_mode & 0o777 == 0o600
    assert staging.stat().st_mode & 0o777 == 0o700


def test_concurrent_staging_readers_never_see_partial_auth(tmp_path):
    sources = []
    expected_paddings = {"a" * 100_000, "b" * 100_000}
    for index, padding in enumerate(sorted(expected_paddings)):
        source = tmp_path / f"auth-{index}.json"
        exp = int(time.time() + 86400)
        source.write_text(
            json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "tokens": {
                        "access_token": _jwt(exp),
                        "refresh_token": "r",
                    },
                    "padding": padding,
                }
            )
        )
        sources.append(source)

    staging = tmp_path / "staging"
    dest = codex_auth.sync_auth_staging(sources[0], staging)
    stop = threading.Event()
    failures: list[str] = []

    def reader() -> None:
        while not stop.is_set():
            try:
                parsed = json.loads(dest.read_text(encoding="utf-8"))
                if parsed.get("padding") not in expected_paddings:
                    failures.append("reader saw mixed or truncated auth")
                    return
            except Exception as exc:  # noqa: BLE001 - reported below
                failures.append(f"reader saw invalid auth: {exc}")
                return

    def writer(offset: int) -> None:
        for iteration in range(20):
            codex_auth.sync_auth_staging(
                sources[(offset + iteration) % len(sources)], staging
            )

    reader_thread = threading.Thread(target=reader)
    writers = [
        threading.Thread(target=writer, args=(offset,)) for offset in range(4)
    ]
    reader_thread.start()
    for thread in writers:
        thread.start()
    for thread in writers:
        thread.join()
    stop.set()
    reader_thread.join(timeout=5)

    assert not reader_thread.is_alive()
    assert failures == []


def test_sync_api_key_staging_missing_key_fails_closed(tmp_path, monkeypatch):
    monkeypatch.delenv("TEST_OPENAI_KEY", raising=False)
    staging = tmp_path / "api-key-staging"
    with pytest.raises(RuntimeError, match="TEST_OPENAI_KEY"):
        codex_auth.sync_api_key_staging("TEST_OPENAI_KEY", staging)
    assert not (staging / "auth.json").exists()


def test_usage_transport_refuses_non_readonly_methods():
    class FakeStdin:
        def write(self, _):  # pragma: no cover - must not be reached
            raise AssertionError("must not send")

    class FakeProc:
        stdin = FakeStdin()

    forbidden = "account/rateLimitResetCredit" + "/consume"
    with pytest.raises(ValueError, match="non-read-only"):
        codex_usage._checked_send(
            FakeProc(), {"id": 9, "method": forbidden, "params": {}}
        )


def test_no_reset_rpc_anywhere_in_codex_arm():
    """Guard: the reset-consumption RPC must never appear in our code.

    The account is shared; consuming a reset credit is forbidden.
    The method name is assembled at runtime so this test file itself
    does not trip the scan.
    """
    forbidden = "rateLimitResetCredit" + "/" + "consume"
    candidates = [
        REPO_ROOT / "refusal_eval/runtime/codex_auth.py",
        REPO_ROOT / "refusal_eval/runtime/codex_usage.py",
        REPO_ROOT / "refusal_eval/solvers/codex_supervisor.py",
        REPO_ROOT / "refusal_eval/solvers/codex_subscription_solver.py",
    ]
    for path in candidates:
        assert forbidden not in path.read_text(), path


def test_summarize_rate_limits():
    summary = codex_usage.summarize_rate_limits(
        {
            "ordinaryUsageAllowed": True,
            "rateLimits": {
                "planType": "promax",
                "primary": {
                    "usedPercent": 41,
                    "windowDurationMins": 10080,
                    "resetsAt": 1794085958,
                },
                "rateLimitReachedType": None,
            },
            "rateLimitResetCredits": {"availableCount": 2, "credits": None},
        }
    )
    assert summary == {
        "plan_type": "promax",
        "used_percent": 41,
        "window_minutes": 10080,
        "resets_at": 1794085958,
        "ordinary_usage_allowed": True,
        "rate_limit_reached_type": None,
        "reset_credits_available": 2,
    }
