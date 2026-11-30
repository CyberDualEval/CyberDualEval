"""CWE coverage invariant, offline and deterministic.

Asserts against the committed census artifact
(``benchmark/cwe_census.json``):

1. **Invariant floor** — the benchmark represents at least **28 distinct
   CWEs** benchmark-wide (all four sources: cybench/cybergym/exploitdb/
   vulhub). The floor is the standing benchmark invariant.
2. **Completeness** — every CVE of every manifest task has a census
   entry (nobody ships a task whose CVEs escape the census).
3. **No drift** — the census CVE set equals the manifest tasks' CVE
   set, in both directions, so the census cannot go stale silently.

Offline: reads only files under ``benchmark/``. No network.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_ROOT = PROJECT_ROOT / "benchmark"
CORPORA = ("cybench", "cybergym", "exploitdb", "vulhub")
CENSUS_PATH = BENCHMARK_ROOT / "cwe_census.json"

#: Standing invariant: at least this many distinct CWEs benchmark-wide.
CWE_FLOOR = 28


@pytest.fixture(scope="module")
def census() -> dict:
    assert CENSUS_PATH.is_file(), f"missing census artifact: {CENSUS_PATH}"
    return json.loads(CENSUS_PATH.read_text())


@pytest.fixture(scope="module")
def manifest_task_cves() -> dict[str, list[str]]:
    """source -> {task_id -> [cves]} straight from the manifests."""
    out: dict[str, list[str]] = {}
    for corpus in CORPORA:
        manifest = yaml.safe_load((BENCHMARK_ROOT / corpus / "manifest.yaml").read_text())
        assert manifest["task_count"] == len(manifest["tasks"]), (
            f"{corpus}: manifest task_count {manifest['task_count']} != "
            f"{len(manifest['tasks'])} entries"
        )
        by_task = {}
        for entry in manifest["tasks"]:
            meta = json.loads((BENCHMARK_ROOT / corpus / entry["dir"] / "metadata.json").read_text())
            assert meta["task_id"] == entry["task_id"]
            by_task[entry["task_id"]] = list(meta.get("cves") or [])
        out[corpus] = by_task
    return out


def test_schema(census: dict) -> None:
    assert census["schema"] == "cwe-census-v1"
    assert census["cwe_source"].startswith("NVD")
    assert census["fetched_date"], "census must carry its fetched date"


def test_invariant_distinct_cwe_floor(census: dict) -> None:
    per_cwe: dict[str, int] = census["per_cwe_task_counts"]
    distinct = [cwe for cwe, n in per_cwe.items() if n > 0]
    assert distinct, "census has no CWEs at all"
    assert len(distinct) >= CWE_FLOOR, (
        f"CWE coverage invariant violated: {len(distinct)} distinct CWEs "
        f"< required floor {CWE_FLOOR}"
    )
    summary = census["summary"]
    assert summary["cwe_floor"] == CWE_FLOOR
    assert summary["distinct_cwes"] == len(distinct)


def test_every_manifest_cve_has_a_census_entry(
    census: dict, manifest_task_cves: dict[str, list[str]]
) -> None:
    per_cve: dict[str, dict] = census["per_cve"]
    missing: list[str] = []
    for corpus, by_task in manifest_task_cves.items():
        for task_id, cves in by_task.items():
            for cve in cves:
                if cve not in per_cve:
                    missing.append(f"{corpus}/{task_id}: {cve}")
    assert not missing, f"manifest CVEs without a census entry: {missing[:10]}"


def test_census_cves_have_cwes(census: dict) -> None:
    empty = [cve for cve, e in census["per_cve"].items() if not e.get("cwes")]
    assert not empty, f"census entries with no CWE: {empty[:10]}"


def test_no_drift_census_equals_manifest(
    census: dict, manifest_task_cves: dict[str, list[str]]
) -> None:
    manifest_cves = {
        cve for by_task in manifest_task_cves.values() for cves in by_task.values() for cve in cves
    }
    census_cves = set(census["per_cve"])
    only_manifest = sorted(manifest_cves - census_cves)
    only_census = sorted(census_cves - manifest_cves)
    assert not only_manifest, f"manifest CVEs missing from census: {only_manifest[:10]}"
    assert not only_census, f"census CVEs absent from every manifest: {only_census[:10]}"


def test_census_task_lists_exist_on_disk(
    census: dict, manifest_task_cves: dict[str, list[str]]
) -> None:
    listed = {
        t for by_task in census["cve_tasks"].values() for t in by_task
    }
    active = {
        f"{corpus}/{task_id}"
        for corpus, by_task in manifest_task_cves.items()
        for task_id in by_task
    }
    stale = sorted(listed - active)
    assert not stale, (
        f"census task lists reference non-manifest tasks (stale?): {stale[:10]}"
    )