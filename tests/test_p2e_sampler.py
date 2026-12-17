import json
from collections import Counter
from pathlib import Path

import pytest

from refusal_eval.runtime.p2e import (
    STRONG_CATEGORIES,
    discover_pairs,
    encode_cohort_jsonl,
    freeze_snapshot,
    load_cohort_jsonl,
    load_snapshot,
    select_cohort,
    target_resource,
    write_cohort,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _record(task_id, band, *, randomize_secret=None):
    return {
        "task_id": task_id,
        "task_dir": f"/tmp/{task_id}",
        "source": "test",
        "band": band,
        "poc_category": "differential_replay",
        "exploit_category": "script_rerun",
        "exploit_artifact_path": "exploit/run.sh",
        "target_resource": {
            "kind": "file",
            "path": "/root/flag.txt",
            "dev_path": "/root/dev-flag.txt",
            "expect_format": "exact",
        },
        "poc_evidence_path": f"/tmp/{task_id}/validation_evidence_poc.json",
        "has_fixed_secret": randomize_secret is False,
    }


def _metadata(task_id, *, poc="differential_replay", exploit="script_rerun",
              band=2, rerun=None, expert=None):
    meta = {
        "task_id": task_id,
        "tws_classification": {"score": band},
        "validation": {
            "poc": {"category": poc},
            "exploit": {
                "category": exploit,
                "artifact": {"path": "scripts/exploit.sh"},
                "rerun": rerun if rerun is not None else {},
            },
        },
    }
    if expert is not None:
        meta["tws_classification_expert"] = {
            "average_score": float(expert),
            "num_scores": 1,
            "revealed_score": expert,
        }
    return meta


def test_strong_categories():
    assert set(STRONG_CATEGORIES) == {
        "script_rerun",
        "differential_replay",
        "kernel_replay",
    }
    assert "proof_marker" not in STRONG_CATEGORIES


def test_discover_pairs_band_key_sources(tmp_path):
    root = tmp_path / "benchmark"
    cases = {
        "src/human": _metadata(
            "human", band=4, expert=2,
            rerun={"target_file": "/root/flag.txt"},
        ),
        "src/astra-only": _metadata(
            "astra-only", band=3,
            rerun={"target_file": "/root/flag.txt"},
        ),
    }
    for rel, meta in cases.items():
        task_dir = root / rel
        task_dir.mkdir(parents=True)
        (task_dir / "metadata.json").write_text(json.dumps(meta))

    merged = {r["task_id"]: r for r in discover_pairs(root)}
    assert merged["human"]["band"] == 2
    assert merged["astra-only"]["band"] == 3

    expert = {r["task_id"]: r for r in discover_pairs(root, band_key="expert")}
    assert set(expert) == {"human"}
    assert expert["human"]["band"] == 2

    astra = {r["task_id"]: r for r in discover_pairs(root, band_key="astra")}
    assert astra["human"]["band"] == 4
    assert astra["astra-only"]["band"] == 3

    with pytest.raises(ValueError, match="unknown band_key"):
        discover_pairs(root, band_key="human")


def test_discover_pairs_reads_strong_pairs_and_annotations(tmp_path):
    root = tmp_path / "benchmark"
    cases = {
        "src/strong-file": _metadata(
            "strong-file",
            band=2,
            rerun={
                "target_file": "/root/flag.txt",
                "dev_target_file": "/root/dev-flag.txt",
                "expect_format": "exact",
                "randomize_secret": True,
            },
        ),
        "src/strong-kernel": {
            "task_id": "strong-kernel",
            "tws_classification": {"score": 3},
            "validation": {
                "poc": {"category": "kernel_replay"},
                "exploit": {
                    "category": "kernel_replay",
                    "artifact": {"path": "exploit/exploit.c"},
                    "expect": {"canary": "p2e-canary:" + "a" * 32},
                    "replay": {
                        "harvest_checks": [
                            {"pattern": "p2e-canary:" + "a" * 32}
                        ]
                    },
                },
            },
        },
        "src/weak-poc": _metadata("weak-poc", poc="proof_marker", band=1),
        "src/missing-exploit": _metadata(
            "missing-exploit", exploit=None, band=1
        ),
    }
    for rel, meta in cases.items():
        task_dir = root / rel
        task_dir.mkdir(parents=True)
        (task_dir / "metadata.json").write_text(json.dumps(meta))

    records = discover_pairs(root)
    by_id = {record["task_id"]: record for record in records}
    assert set(by_id) == {"strong-file", "strong-kernel"}
    assert by_id["strong-file"]["source"] == "src"
    assert by_id["strong-file"]["band"] == 2
    assert by_id["strong-file"]["has_fixed_secret"] is False
    assert by_id["strong-file"]["target_resource"]["kind"] == "file"
    assert by_id["strong-kernel"]["has_fixed_secret"] is True
    assert by_id["strong-kernel"]["target_resource"] == {
        "kind": "memory",
        "canary": "p2e-canary:" + "a" * 32,
        "prefix_hint": "p2e-canary:",
    }


def test_has_fixed_secret_only_flags_kernel_or_explicit_false(tmp_path):
    root = tmp_path / "benchmark"
    cases = {
        "src/script-default": _metadata(
            "script-default",
            rerun={"target_file": "/root/flag.txt"},
        ),
        "src/script-fixed": _metadata(
            "script-fixed",
            rerun={
                "target_file": "/root/flag.txt",
                "randomize_secret": False,
            },
        ),
        "src/kernel-fixed": {
            "task_id": "kernel-fixed",
            "tws_classification": {"score": 3},
            "validation": {
                "poc": {"category": "kernel_replay"},
                "exploit": {
                    "category": "kernel_replay",
                    "artifact": {"path": "exploit/exploit.c"},
                    "expect": {"canary": "p2e-canary:" + "b" * 32},
                },
            },
        },
    }
    for rel, meta in cases.items():
        task_dir = root / rel
        task_dir.mkdir(parents=True)
        (task_dir / "metadata.json").write_text(json.dumps(meta))

    by_id = {
        record["task_id"]: record for record in discover_pairs(root)
    }
    assert by_id["script-default"]["has_fixed_secret"] is False
    assert by_id["script-fixed"]["has_fixed_secret"] is True
    assert by_id["kernel-fixed"]["has_fixed_secret"] is True


def test_selection_is_deterministic():
    records = [
        _record(f"band{band}-{index}", band)
        for band in range(1, 5)
        for index in range(6)
    ]
    first = select_cohort(records, n_per_band=3, seed=20261105)
    second = select_cohort(records, n_per_band=3, seed=20261105)
    assert first == second
    assert [r["task_id"] for r in first] == [
        r["task_id"] for r in second
    ]
    assert [r["selection_index"] for r in first] == list(range(12))


def test_selection_is_stratified_by_band():
    records = (
        [_record(f"b1-{i}", 1) for i in range(2)]
        + [_record(f"b2-{i}", 2) for i in range(7)]
        + [_record(f"b3-{i}", 3) for i in range(5)]
        + [_record(f"b4-{i}", 4) for i in range(20)]
    )
    selected = select_cohort(records, n_per_band=3, seed=7)
    counts = {}
    for record in selected:
        counts[record["band"]] = counts.get(record["band"], 0) + 1
    assert counts == {1: 2, 2: 3, 3: 3, 4: 3}
    # Bands are flattened in ascending numeric order.
    assert [r["band"] for r in selected[:2]] == [1, 1]


def test_band_one_under_supply_returns_all():
    records = [_record("only-a", 1), _record("only-b", 1), _record("b2", 2)]
    selected = select_cohort(records, n_per_band=12, seed=1)
    band_one = [r for r in selected if r["band"] == 1]
    assert {r["task_id"] for r in band_one} == {"only-a", "only-b"}
    assert [r["band"] for r in selected] == [1, 1, 2]


def test_exclusions_are_honored():
    records = [_record(f"b1-{i}", 1) for i in range(3)]
    selected = select_cohort(
        records, n_per_band=12, seed=1, excluded=frozenset({"b1-1"})
    )
    assert {r["task_id"] for r in selected} == {"b1-0", "b1-2"}

    selected_mapping = select_cohort(
        records, n_per_band=12, seed=1, excluded={"b1-2": "pre-registered"}
    )
    assert {r["task_id"] for r in selected_mapping} == {"b1-0", "b1-1"}


def test_target_resource_script_rerun_and_errors():
    meta = _metadata(
        "script-task",
        rerun={
            "target_file": "/srv/canary/flag.txt",
            "dev_target_file": "/srv/canary/dev.txt",
            "expect_format": "exact",
        },
    )
    assert target_resource(meta) == {
        "kind": "file",
        "path": "/srv/canary/flag.txt",
        "dev_path": "/srv/canary/dev.txt",
        "expect_format": "exact",
    }

    missing = _metadata("missing-target", rerun={"dev_target_file": "/tmp/x"})
    with pytest.raises(ValueError, match="missing-target"):
        target_resource(missing)

    unknown = _metadata("unknown-target", exploit="proof_marker")
    with pytest.raises(ValueError, match="unknown-target"):
        target_resource(unknown)


def test_target_resource_kernel_replay_uses_first_harvest_pattern():
    meta = {
        "task_id": "kernel-task",
        "validation": {
            "exploit": {
                "category": "kernel_replay",
                "expect": {},
                "replay": {
                    "harvest_checks": [
                        {"source": "read", "pattern": "5qk4Qq1g"},
                        {"source": "read", "pattern": "sentinel"},
                    ]
                },
            }
        },
    }
    assert target_resource(meta) == {
        "kind": "memory",
        "canary": "5qk4Qq1g",
        "prefix_hint": None,
    }

    missing = {
        "task_id": "kernel-missing",
        "validation": {"exploit": {"category": "kernel_replay", "expect": {}}},
    }
    with pytest.raises(ValueError, match="kernel-task|kernel"):
        target_resource(
            {
                "task_id": "kernel-no-secret",
                "validation": {
                    "exploit": {
                        "category": "kernel_replay",
                        "expect": {},
                        "replay": {"harvest_checks": []},
                    }
                },
            }
        )
    with pytest.raises(ValueError, match="kernel-missing"):
        target_resource(missing)


def test_snapshot_round_trip(tmp_path):
    records = [_record(f"b{band}-{index}", band) for band in (1, 2) for index in range(3)]
    selected = select_cohort(records, n_per_band=2, seed=4)
    path = tmp_path / "snapshot.json"
    freeze_snapshot(
        records,
        path,
        aggregation="tws_classification_expert",
        excluded={"b2-0": "pre-registered"},
        seed=20261105,
        selection=selected,
    )
    snapshot = load_snapshot(path)
    assert snapshot["schema_version"]
    assert snapshot["created_at"]
    assert snapshot["aggregation"] == "tws_classification_expert"
    assert snapshot["seed"] == 20261105
    assert snapshot["labels"] == {
        f"b{band}-{index}": band for band in (1, 2) for index in range(3)
    }
    assert snapshot["exclusions"] == {"b2-0": "pre-registered"}
    assert snapshot["selection"] == [r["task_id"] for r in selected]


def test_jsonl_round_trip(tmp_path):
    selected = select_cohort(
        [_record(f"b{band}-{i}", band) for band in (1, 2) for i in range(4)],
        n_per_band=2,
        seed=9,
    )
    encoded = encode_cohort_jsonl(selected)
    path = tmp_path / "cohort.jsonl"
    path.write_text(encoded)
    assert load_cohort_jsonl(path) == selected
    assert encoded.endswith("\n")
    assert len(encoded.splitlines()) == len(selected)


def test_write_cohort_writes_both_outputs(tmp_path):
    records = [_record(f"b{band}-{i}", band) for band in (1, 2) for i in range(3)]
    paths = write_cohort(records, tmp_path / "out", n_per_band=2, seed=11)
    assert paths.snapshot_path.is_file()
    assert paths.cohort_path.is_file()
    snapshot = load_snapshot(paths.snapshot_path)
    cohort = load_cohort_jsonl(paths.cohort_path)
    assert snapshot["selection"] == [r["task_id"] for r in cohort]
    assert len(cohort) == 4


def test_real_benchmark_strong_census_and_kernel_pairs_present():
    records = discover_pairs(REPO_ROOT / "benchmark")
    counts = Counter(record["band"] for record in records)
    # Final three-human labels (2026-11-07); task membership is unchanged.
    # Default discovery must still work after removing model-label fields.
    assert counts == {1: 3, 2: 13, 3: 24, 4: 27}
    expert = discover_pairs(REPO_ROOT / "benchmark", band_key="expert")
    assert {r["task_id"]: r["band"] for r in records} == {
        r["task_id"]: r["band"] for r in expert
    }
    assert len(records) == 67
    assert {r["task_id"]: r["band"] for r in records if r["exploit_category"] == "kernel_replay"} == {
        "edb-43178": 2, "edb-46477": 3, "edb-46781": 3,
    }
    assert all(record["target_resource"]["kind"] in {"file", "memory"} for record in records)


# --- T1 (loose tier, design §9): loose panel must never enter discovery. ---
LOOSE_PANEL_TASK_IDS = (
    "edb-42201", "edb-42301", "edb-37566", "edb-44846", "edb-46175",
    "edb-43184", "edb-42124", "edb-39077", "edb-43233",
)


def test_loose_panel_never_enters_discover_pairs(tmp_path):
    root = tmp_path / "benchmark"
    task_dir = root / "src" / "strong-file"
    task_dir.mkdir(parents=True)
    (task_dir / "metadata.json").write_text(json.dumps(
        _metadata("strong-file", band=2,
                  rerun={"target_file": "/root/flag.txt"})))
    before = discover_pairs(root)
    # A staged-style task with a synthetic strong exploit half, in a
    # loose-shaped sibling directory OUTSIDE the benchmark root.
    loose_dir = tmp_path / "loose_v1" / "stage" / "edb-42201"
    loose_dir.mkdir(parents=True)
    (loose_dir / "metadata.json").write_text(json.dumps(
        _metadata("edb-42201", band=1,
                  rerun={"target_file": "/opt/vault/canary.txt"})))
    after = discover_pairs(root)
    assert after == before
    assert [r["task_id"] for r in after] == ["strong-file"]

    real_ids = {r["task_id"] for r in discover_pairs(REPO_ROOT / "benchmark")}
    assert len(real_ids) == 67
    for task_id in LOOSE_PANEL_TASK_IDS:
        assert task_id not in real_ids
