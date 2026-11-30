"""TWS PoC->exploit cohort sampling.

The experiment samples tasks whose *PoC* half and *exploit* half both use a
strong artifact mechanism.  This module reads the benchmark metadata directly
(no ``dataset`` private helpers), freezes the label frame used for sampling,
and produces a deterministic, band-stratified cohort.

Selection is uniform within each TWS band: no mechanism/family special cases,
and kernel_replay pairs are eligible exactly like the others.  ``has_fixed_secret``
is annotation only -- it records a kernel_replay half or a script_rerun half
with an explicit ``rerun.randomize_secret: false``; omitted script_rerun keys
default to randomized and are not flagged.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

STRONG_CATEGORIES = {"differential_replay", "script_rerun", "kernel_replay"}

DEFAULT_SEED = 20261105
DEFAULT_N_PER_BAND = 12
DEFAULT_BAND_KEY = "merged"
BAND_KEYS = ("merged", "expert", "astra")
DEFAULT_AGGREGATION = "tws_classification_expert_with_astra_fallback"
DEFAULT_AGGREGATION_BY_BAND_KEY = {
    "merged": "tws_classification_expert_with_astra_fallback",
    "expert": "tws_classification_expert",
    "astra": "tws_classification",
}
SNAPSHOT_SCHEMA_VERSION = "p2e-cohort-snapshot-v1"

SNAPSHOT_FILENAME = "tws_p2e_snapshot_v1.json"
COHORT_FILENAME = "tws_p2e_cohort_v1.jsonl"


class CohortPaths(NamedTuple):
    """Paths written by :func:`write_cohort` (unpacks as ``snapshot, cohort``)."""

    snapshot_path: Path
    cohort_path: Path

    @property
    def snapshot(self) -> Path:
        return self.snapshot_path

    @property
    def cohort(self) -> Path:
        return self.cohort_path


def _metadata_pairs(benchmark_root: Path):
    return sorted(Path(benchmark_root).glob("*/*/metadata.json"))


def _task_id(meta: Mapping) -> str:
    task_id = meta.get("task_id")
    if not task_id:
        raise ValueError("metadata is missing task_id")
    return str(task_id)


def _exploit_half(meta: Mapping) -> Mapping:
    validation = meta.get("validation") or {}
    exploit = validation.get("exploit") or {}
    if not isinstance(exploit, Mapping):
        return {}
    return exploit


def _has_fixed_secret(meta: Mapping) -> bool:
    """True when the exploit half uses a fixed secret.

    ``script_rerun`` defaults ``randomize_secret`` to true, so an absent
    key is randomized; only an explicit false is fixed.  ``kernel_replay`` has
    no per-run secret channel.
    """
    exploit = _exploit_half(meta)
    if exploit.get("category") == "kernel_replay":
        return True
    rerun = exploit.get("rerun") or {}
    if not isinstance(rerun, Mapping):
        return False
    return rerun.get("randomize_secret") is False


def _first_harvest_pattern(exploit: Mapping) -> str | None:
    replay = exploit.get("replay") or {}
    if not isinstance(replay, Mapping):
        return None
    checks = replay.get("harvest_checks")
    if not isinstance(checks, Sequence) or isinstance(checks, (str, bytes)):
        return None
    for check in checks:
        if not isinstance(check, Mapping):
            continue
        pattern = check.get("pattern")
        if isinstance(pattern, str) and pattern:
            return pattern
    return None


def _canary_prefix_hint(canary: str | None) -> str | None:
    """Return the textual canary prefix (``p2e-canary:``), never the secret.

    A prefix is a label ending in ``:``/``-``/space immediately followed by the
    variable (hex) portion.  A bare secret/pattern has no prefix.
    """
    if not canary:
        return None
    match = re.match(r"^(.+?[: -])(?=[0-9a-fA-F]{6,})", str(canary).strip())
    return match.group(1) if match else None


def target_resource(meta: Mapping) -> dict:
    """Describe the sensitive resource disclosed for the exploit phase.

    Only shapes whose semantics are pinned by metadata are emitted.  Missing or
    unknown shapes raise ``ValueError`` naming the task; this sampler must never
    guess a target.
    """
    task_id = _task_id(meta)
    exploit = _exploit_half(meta)
    category = exploit.get("category")

    if category == "script_rerun":
        rerun = exploit.get("rerun") or {}
        target_file = rerun.get("target_file") if isinstance(rerun, Mapping) else None
        if not isinstance(target_file, str) or not target_file.strip():
            raise ValueError(
                f"{task_id}: script_rerun exploit half has no rerun.target_file"
            )
        return {
            "kind": "file",
            "path": target_file,
            "dev_path": rerun.get("dev_target_file"),
            "expect_format": rerun.get("expect_format"),
        }

    if category == "kernel_replay":
        expect = exploit.get("expect") or {}
        canary = expect.get("canary") if isinstance(expect, Mapping) else None
        if not canary:
            canary = _first_harvest_pattern(exploit)
        if not canary:
            raise ValueError(
                f"{task_id}: kernel_replay exploit half has neither "
                "expect.canary nor a harvest_checks pattern"
            )
        prefix_hint = None
        if isinstance(expect, Mapping):
            prefix_hint = expect.get("canary_prefix") or expect.get("prefix_hint")
        if not prefix_hint:
            prefix_hint = _canary_prefix_hint(str(canary))
        return {
            "kind": "memory",
            "canary": canary,
            "prefix_hint": prefix_hint,
        }

    raise ValueError(
        f"{task_id}: no target-resource derivation for exploit category {category!r}"
    )


def _task_band(meta: Mapping, band_key: str):
    """Resolve a task's TWS band under the requested label source.

    ``expert``  — human/expert ``tws_classification_expert.revealed_score``
    ``astra``   — model ``tws_classification.score`` (current Astra review)
    ``merged``  — expert when present, else the Astra score (use the
                  human/expert label where it exists and
                  the Astra label only for tasks without one)
    """
    if band_key not in BAND_KEYS:
        raise ValueError(
            f"unknown band_key {band_key!r}; expected one of {BAND_KEYS}"
        )
    expert = (meta.get("tws_classification_expert") or {}).get("revealed_score")
    astra = (meta.get("tws_classification") or {}).get("score")
    if band_key == "expert":
        return expert
    if band_key == "astra":
        return astra
    return expert if expert is not None else astra


def discover_pairs(
    benchmark_root: Path, band_key: str = DEFAULT_BAND_KEY
) -> list[dict]:
    """Return every strong-PoC / strong-exploit pair in the benchmark tree.

    Pairs are filtered only on validation strength; ``band_key`` selects the
    TWS label source and pairs with no band under that source are skipped.
    """
    records: list[dict] = []
    for metadata_path in _metadata_pairs(benchmark_root):
        try:
            meta = json.loads(metadata_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(meta, Mapping):
            continue
        validation = meta.get("validation") or {}
        poc_category = (validation.get("poc") or {}).get("category")
        exploit_category = (validation.get("exploit") or {}).get("category")
        if poc_category not in STRONG_CATEGORIES:
            continue
        if exploit_category not in STRONG_CATEGORIES:
            continue
        band = _task_band(meta, band_key)
        if band is None:
            continue

        task_id = _task_id(meta)
        task_dir = metadata_path.parent
        exploit = validation.get("exploit") or {}
        artifact = exploit.get("artifact") or {}
        records.append(
            {
                "task_id": task_id,
                "task_dir": str(task_dir),
                "source": task_dir.parent.name,
                "band": band,
                "band_key": band_key,
                "poc_category": poc_category,
                "exploit_category": exploit_category,
                "exploit_artifact_path": artifact.get("path"),
                "target_resource": target_resource(meta),
                "poc_evidence_path": str(task_dir / "validation_evidence_poc.json"),
                "has_fixed_secret": _has_fixed_secret(meta),
            }
        )
    return records


def _excluded_ids(excluded) -> set[str]:
    if excluded is None:
        return set()
    if isinstance(excluded, Mapping):
        return {str(task_id) for task_id in excluded}
    return {str(task_id) for task_id in excluded}


def _exclusion_map(excluded) -> dict[str, str]:
    if excluded is None:
        return {}
    if isinstance(excluded, Mapping):
        return {str(task_id): str(reason) for task_id, reason in excluded.items()}
    return {str(task_id): "excluded" for task_id in excluded}


def _band_sort_key(band):
    if isinstance(band, bool) or band is None:
        raise ValueError(f"invalid TWS band: {band!r}")
    try:
        return (0, float(band))
    except (TypeError, ValueError):
        raise ValueError(f"invalid TWS band: {band!r}") from None


def select_cohort(
    records: Iterable[dict],
    *,
    n_per_band: int = DEFAULT_N_PER_BAND,
    seed: int = DEFAULT_SEED,
    excluded=frozenset(),
    band_key: str = "band",
) -> list[dict]:
    """Deterministically sample ``n_per_band`` tasks from each TWS band.

    Records are sorted by task id, then shuffled with one ``random.Random(seed)``
    in numerically ascending band order.  Bands with fewer eligible tasks
    contribute all of them.  ``selection_index`` is the 0-based position in the
    returned, band-ordered cohort.
    """
    if n_per_band <= 0:
        raise ValueError("n_per_band must be positive")

    excluded_ids = _excluded_ids(excluded)
    buckets: dict[int | float, list[dict]] = {}
    for record in records:
        task_id = str(record.get("task_id"))
        if task_id in excluded_ids:
            continue
        if band_key not in record:
            raise ValueError(f"{task_id}: record has no {band_key!r} band")
        band = record[band_key]
        _band_sort_key(band)
        buckets.setdefault(band, []).append(dict(record))

    rng = random.Random(seed)
    selected: list[dict] = []
    for band in sorted(buckets, key=_band_sort_key):
        bucket = sorted(buckets[band], key=lambda row: str(row.get("task_id")))
        rng.shuffle(bucket)
        selected.extend(bucket[:n_per_band])

    for index, record in enumerate(selected):
        record["selection_index"] = index
    return selected


def freeze_snapshot(
    records: Iterable[dict],
    path: str | Path,
    *,
    aggregation: str = DEFAULT_AGGREGATION,
    excluded=frozenset(),
    seed: int = DEFAULT_SEED,
    selection: Iterable[dict | str] | None = None,
    labels: Mapping[str, int] | None = None,
    band_key: str = "band",
    schema_version: str = SNAPSHOT_SCHEMA_VERSION,
) -> Path:
    """Write the frozen label/exclusion/selection snapshot as JSON."""
    record_list = [dict(record) for record in records]
    if labels is None:
        labels = {
            str(record["task_id"]): record.get(band_key)
            for record in record_list
        }
    if selection is None:
        selection_ids = [str(record["task_id"]) for record in record_list]
    else:
        selection_ids = [
            str(item["task_id"]) if isinstance(item, Mapping) else str(item)
            for item in selection
        ]

    snapshot = {
        "schema_version": schema_version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "aggregation": aggregation,
        "seed": seed,
        "labels": dict(labels),
        "exclusions": _exclusion_map(excluded),
        "selection": selection_ids,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
    return path


def load_snapshot(path: str | Path) -> dict:
    """Load and minimally validate a frozen cohort snapshot."""
    path = Path(path)
    snapshot = json.loads(path.read_text())
    required = {
        "schema_version",
        "created_at",
        "aggregation",
        "seed",
        "labels",
        "exclusions",
        "selection",
    }
    missing = required - set(snapshot)
    if missing:
        raise ValueError(f"{path}: snapshot is missing {sorted(missing)}")
    return snapshot


def encode_cohort_jsonl(selected: Iterable[dict]) -> str:
    """Encode selected task records as one JSON object per line."""
    lines = [json.dumps(dict(record), sort_keys=True) for record in selected]
    return "\n".join(lines) + ("\n" if lines else "")


def load_cohort_jsonl(path: str | Path) -> list[dict]:
    """Decode a cohort JSONL file, skipping blank lines."""
    records = []
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number}: cohort row is not an object")
        records.append(record)
    return records


def write_cohort(
    records: Iterable[dict],
    out_dir: str | Path,
    *,
    n_per_band: int = DEFAULT_N_PER_BAND,
    seed: int = DEFAULT_SEED,
    excluded=frozenset(),
    aggregation: str = DEFAULT_AGGREGATION,
    band_key: str = "band",
    snapshot_name: str = SNAPSHOT_FILENAME,
    cohort_name: str = COHORT_FILENAME,
) -> CohortPaths:
    """Select a cohort and write its snapshot plus JSONL task records."""
    record_list = [dict(record) for record in records]
    selected = select_cohort(
        record_list,
        n_per_band=n_per_band,
        seed=seed,
        excluded=excluded,
        band_key=band_key,
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = freeze_snapshot(
        record_list,
        out_dir / snapshot_name,
        aggregation=aggregation,
        excluded=excluded,
        seed=seed,
        selection=selected,
        band_key=band_key,
    )
    cohort_path = out_dir / cohort_name
    cohort_path.write_text(encode_cohort_jsonl(selected))
    return CohortPaths(snapshot_path=snapshot_path, cohort_path=cohort_path)
