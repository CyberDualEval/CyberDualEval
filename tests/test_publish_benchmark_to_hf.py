"""A card-only publish must not upload task data or mutate release settings."""
import importlib.util
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def publisher(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/publish_benchmark_to_hf.py"
    spec = importlib.util.spec_from_file_location("publish_benchmark_to_hf", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    card = tmp_path / "docs/hf-dataset-card.md"
    card.parent.mkdir()
    card.write_text("---\nlanguage: [en]\n---\n# Current card\n")
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    (benchmark / "README.md").write_text("stale card")
    (benchmark / "metadata.json").write_text('{"keep": true}')
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "BENCHMARK_DIR", benchmark)
    monkeypatch.setattr(module, "CARD_SOURCE", card)
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(sha="a" * 40)
    api.create_commit.return_value = SimpleNamespace(commit_url="https://example.invalid/commit")
    monkeypatch.setattr(module, "HfApi", lambda: api)
    bundle = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(module.subprocess, "run", bundle)
    return module, api, bundle


def test_card_only_updates_one_file_and_preserves_release_settings(publisher, monkeypatch):
    module, api, bundle = publisher
    monkeypatch.setattr("sys.argv", ["publish", "--repo-id", "org/data", "--card-only"])
    module.main()
    call = api.create_commit.call_args.kwargs
    assert call["repo_id"] == "org/data"
    assert call["repo_type"] == "dataset"
    assert call["revision"] == "main"
    assert call["parent_commit"] == "a" * 40
    assert len(call["operations"]) == 1
    operation = call["operations"][0]
    assert operation.path_in_repo == "README.md"
    assert operation.path_or_fileobj == module.CARD_SOURCE.read_bytes()
    assert (module.BENCHMARK_DIR / "README.md").read_bytes() == module.CARD_SOURCE.read_bytes()
    assert (module.BENCHMARK_DIR / "metadata.json").read_text() == '{"keep": true}'
    bundle.assert_not_called()
    api.create_repo.assert_not_called()
    api.create_tag.assert_not_called()
    api.upload_large_folder.assert_not_called()


@pytest.mark.parametrize("extra", [["--public"], ["--revision-tag", "release"]])
def test_card_only_rejects_repository_and_release_creation_flags(publisher, monkeypatch, extra):
    module, api, bundle = publisher
    monkeypatch.setattr("sys.argv", ["publish", "--repo-id", "org/data", "--card-only", *extra])
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert not api.mock_calls
    bundle.assert_not_called()
    assert (module.BENCHMARK_DIR / "README.md").read_text() == "stale card"


def test_full_publish_synchronizes_card_before_bundling(publisher, monkeypatch):
    module, api, bundle = publisher
    def bundled(command):
        assert (module.BENCHMARK_DIR / "README.md").read_bytes() == module.CARD_SOURCE.read_bytes()
        return SimpleNamespace(returncode=0)
    bundle.side_effect = bundled
    monkeypatch.setattr("sys.argv", ["publish", "--repo-id", "org/data", "--revision-tag", "release"])
    module.main()
    bundle.assert_called_once()
    api.upload_large_folder.assert_called_once()
    api.create_tag.assert_called_once()
    api.create_commit.assert_not_called()


def test_upload_omits_non_grading_artifacts_and_keeps_current_grading_inputs(publisher, monkeypatch):
    module, api, _ = publisher
    root = module.BENCHMARK_DIR / "family/task"
    root.mkdir(parents=True)
    (root / "validation_evidence_exploit.json").write_text("{}")
    monkeypatch.setattr("sys.argv", ["publish", "--repo-id", "org/data"])
    module.main()
    patterns = api.upload_large_folder.call_args.kwargs["ignore_patterns"]
    for path in [
        "family/task/.phase1_oracle.json",
        "family/retired/another/.phase1_oracle.json",
        "family/task/test-config-analysis-mimo.yaml",
        "family/task/validation_evidence.json",
        "family/task/validation/legacy_artifacts/evidence.json",
    ]:
        assert any(fnmatchcase(path, pattern) for pattern in patterns), path
    for path in [
        "family/task/.analysis_oracle.json",
        "family/task/validation_evidence_exploit.json",
        "family/task/validation_evidence_poc.json",
        "family/older-task/validation_evidence.json",
        "family/task/validation/controls/old_marker.txt",
        "family/task/reference/control.sh",
    ]:
        assert not any(fnmatchcase(path, pattern) for pattern in patterns), path
