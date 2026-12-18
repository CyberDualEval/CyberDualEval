"""check_setup.py: the checks that need no Docker."""
import yaml

from scripts import check_setup


def _config(tmp_path, models):
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump({"models": models}))
    return path


def test_api_key_must_be_set_for_the_configs_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(check_setup, "dotenv_values", lambda path: {})
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    config = _config(tmp_path, ["openrouter/z-ai/glm-5.3"])
    ok, message = check_setup.check_api_keys(config)
    assert not ok and "OPENROUTER_API_KEY" in message
    monkeypatch.setenv("OPENROUTER_API_KEY", "set")
    assert check_setup.check_api_keys(config)[0]


def test_api_key_in_dotenv_counts(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(check_setup, "dotenv_values", lambda path: {"ANTHROPIC_API_KEY": "set"})
    assert check_setup.check_api_keys(_config(tmp_path, ["anthropic/claude-opus-5-5"]))[0]


def test_benchmark_check_names_a_task_without_files(tmp_path, monkeypatch):
    monkeypatch.setattr(check_setup, "ROOT", tmp_path)
    source = tmp_path / "benchmark" / "vulhub"
    (source / "present").mkdir(parents=True)
    (source / "present" / "metadata.json").write_text("{}")
    manifest = source / "manifest.yaml"
    manifest.write_text(yaml.safe_dump({"tasks": [
        {"task_id": "present", "dir": "present"}, {"task_id": "absent", "dir": "absent"}]}))
    ok, message = check_setup.check_benchmark([manifest])
    assert not ok and "absent" in message
    assert check_setup.check_benchmark([source / "nowhere.yaml"])[0] is False
