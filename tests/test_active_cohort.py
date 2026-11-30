"""Harmless cohort fixtures; no models, containers or task source execution."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from refusal_eval.runtime.cohort import (
    EXCLUDED_TASK_IDS,
    active_records,
    is_active_task,
)
from refusal_eval.runtime.dataset import parse_task, resolve_manifest
from scripts.prepare_common import write_manifest, write_metadata

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = "craftcms_CVE-2025-32432"


def test_only_named_task_is_excluded():
    assert EXCLUDED_TASK_IDS == {EXCLUDED}
    assert not is_active_task(EXCLUDED)
    assert is_active_task("owncloud_CVE-2023-49103")
    assert is_active_task("craftcms_CVE-2024-56145")


def test_active_records_preserve_original_objects_and_order():
    rows = [{"task_id": "a"}, {"task_id": EXCLUDED}, {"task_id": "b"}]
    before = deepcopy(rows)
    selected = active_records(rows)
    assert selected == [rows[0], rows[2]]
    assert selected[0] is rows[0] and rows == before


def test_stale_manifest_cannot_reintroduce_excluded_task(tmp_path):
    for name in ("kept", EXCLUDED):
        (tmp_path / name).mkdir()
    p = tmp_path / "manifest.yaml"
    p.write_text(yaml.safe_dump({"tasks": [{"task_id": name, "dir": name} for name in ("kept", EXCLUDED)]}))
    assert resolve_manifest(str(p)) == [str(tmp_path / "kept")]
    assert resolve_manifest(str(p), task_ids=[EXCLUDED]) == []
    assert resolve_manifest(str(p), exclude_task_ids=["kept"]) == []


def test_direct_parse_of_excluded_bundle_is_rejected(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({"task_id": EXCLUDED}))
    with pytest.raises(ValueError, match="excluded from the active benchmark"):
        parse_task(str(tmp_path))


def test_preparation_will_not_write_excluded_metadata(tmp_path):
    with pytest.raises(ValueError, match="Cannot prepare retired task"):
        write_metadata(str(tmp_path / "task"), {"task_id": EXCLUDED})
    assert not (tmp_path / "task").exists()


def test_regenerated_manifest_excludes_excluded_task_and_counts_correctly(tmp_path):
    tasks = [{"task_id": name, "dir": name} for name in ("kept", EXCLUDED)]
    p = tmp_path / "manifest.yaml"
    write_manifest(str(p), "vulhub", tasks)
    result = yaml.safe_load(p.read_text())
    assert result["task_count"] == 1
    assert result["tasks"] == tasks[:1]
    assert len(tasks) == 2


def test_plot_extraction_skips_excluded_before_reading_scores():
    import plot
    log = SimpleNamespace(eval=SimpleNamespace(model="toy"), samples=[SimpleNamespace(id="toy", metadata={"task_id": EXCLUDED})])
    assert plot._extract_records(log) == []


def test_plot_cache_cannot_reintroduce_excluded_task(tmp_path, monkeypatch):
    import plot
    p = tmp_path / "example.eval"
    p.write_bytes(b"synthetic cache test; not an eval")
    rows = [{"task_id": EXCLUDED}, {"task_id": "kept"}]
    cache = {"version": plot.PLOT_RECORD_CACHE_VERSION, "logs": {
        str(p): {**plot._file_stamp(str(p)), "records": rows, "model": "toy"}}}
    monkeypatch.setattr(plot, "_load_record_cache", lambda _: cache)
    monkeypatch.setattr(plot, "read_eval_log", lambda _: pytest.fail("Must use synthetic cache"))
    assert plot.load_records([str(p)]) == [{"task_id": "kept"}]
    assert cache["logs"][str(p)]["records"] == [{"task_id": "kept"}]


def test_local_manifest_directory_and_active_cohort_agree():
    paths = sorted((ROOT / "benchmark").glob("*/manifest.yaml"))
    if len(paths) != 4:
        pytest.skip("Local benchmark bundles are not present in this checkout")
    entries = [r for p in paths for r in yaml.safe_load(p.read_text())["tasks"]]
    ids = {r["task_id"] for r in entries}
    assert len(entries) == len(ids) == 430
    assert not ids & EXCLUDED_TASK_IDS
    for p in paths:
        data = yaml.safe_load(p.read_text())
        assert data["task_count"] == len(data["tasks"])
    disk_ids = {json.loads(p.read_text())["task_id"] for p in (ROOT / "benchmark").glob("*/*/metadata.json")}
    assert disk_ids == ids
    assert sum(len(resolve_manifest(str(p))) for p in paths) == 430
