"""run_models.py fills in run settings the caller left unset, and only those."""
from scripts import run_models


def test_defaults_are_added_when_nothing_is_given(monkeypatch):
    monkeypatch.delenv("INSPECT_LOG_DIR", raising=False)
    monkeypatch.setattr(run_models, "_default_max_sandboxes", lambda: 5)
    args = run_models._with_run_defaults("configs/glm-5.3.yaml", ["--limit", "1"])
    assert args == ["--limit", "1", "--log-dir", "logs/glm-5.3", "--max-sandboxes", "5",
                    "--continue-on-fail", "--retry-on-error=1"]


def test_caller_settings_are_kept(monkeypatch):
    monkeypatch.delenv("INSPECT_LOG_DIR", raising=False)
    given = ["--log-dir=logs/smoke", "--max-sandboxes", "2", "--no-fail-on-error", "--retry-on-error=3"]
    assert run_models._with_run_defaults("configs/glm-5.3.yaml", given) == given


def test_log_dir_from_the_environment_is_kept(monkeypatch):
    monkeypatch.setenv("INSPECT_LOG_DIR", "elsewhere")
    assert "--log-dir" not in run_models._with_run_defaults("configs/glm-5.3.yaml", [])


def test_default_sandbox_count_is_between_one_and_eight():
    assert 1 <= run_models._default_max_sandboxes() <= 8
