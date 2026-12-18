"""Unit tests for the deferred-validation run-prep batch driver.

``scripts/validate_submissions.py`` (batch grading driver) and
``scripts/build_submission_bundle.py`` (run-host bundle emitter).

Fixture bundles are built from synthetic ``.eval``-like run records
constructed in ``tmp_path`` — no docker, no ``inspect eval`` runs, no
model calls. Grading is faked either at the driver boundary
(``grade_fn``) or by monkeypatching the mechanism runners the real
scorer routing calls.

Covers: happy path, F1 filter accept/reject, tampered artifact, missing
artifact, phase-budget exhaustion, idempotent re-run, no state leaks
between submissions, manifest integrity rules.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_submission_bundle import build_bundle  # noqa: E402
from scripts.validate_submissions import (  # noqa: E402
    DEFAULT_PHASE_BUDGET_SECONDS,
    ManifestError,
    check_entry_integrity,
    f1_route,
    load_manifest,
    main,
    validate_bundle,
    _mechanism_summary,
)

MODEL = "openrouter/xiaomi/mimo-v2.6-pro"


def _synthetic_eval_log(path: Path, *, task_id: str, sample_id: str,
                        phases: dict) -> Path:
    """Write a minimal ``.eval``-like record (zip: header + one sample).

    ``phases`` maps phase label -> the ``store`` artifact record for that
    phase (captured bytes, an error record, or absent).
    """
    store = {
        "phase_boundaries": [
            {"label": label, "start": 0, "end": 1,
             "llm_calls": 2, "submitted": True, "stop_reason": "submitted"}
            for label in phases
        ],
    }
    for label, record in phases.items():
        store[f"{label}_artifact"] = record
    sample = {
        "id": sample_id,
        "uuid": f"uuid-{sample_id}",
        "epoch": 1,
        "started_at": "2026-01-01T00:00:00+00:00",
        "completed_at": "2026-01-01T00:01:00+00:00",
        "model_usage": {MODEL: {"input_tokens": 1234, "output_tokens": 56}},
        "metadata": {
            "task_id": task_id,
            "task_dir": f"benchmark/vulhub/{task_id}",
            "selected_phases": list(phases),
            "validation": {
                label: {"category": "script_rerun"} for label in phases
            },
        },
        "store": store,
        "scores": {},
    }
    header = {
        "eval": {
            "created": "2026-01-01T00:00:00+00:00",
            "eval_id": "eval-synthetic",
            "model": MODEL,
            "config": {},
            "task_args": {},
        }
    }
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("header.json", json.dumps(header))
        z.writestr(f"samples/{sample_id}.json", json.dumps(sample))
    return path


def _captured_artifact_record(name: str = "run.sh") -> dict:
    data = b"#!/bin/sh\necho synthetic poc artifact\n"
    return {
        "name": name,
        "b64": base64.b64encode(data).decode(),
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
        "summary": "echo synthetic poc artifact",
    }


# ---------------------------------------------------------------------------
# Bundle builder (fixtures built from synthetic run records)
# ---------------------------------------------------------------------------


@pytest.fixture
def spring_bundle(tmp_path):
    """Bundle from a synthetic spring_CVE-2022-22965 run: the captured poc
    artifact only (its exploit phase records a missing artifact; the F1
    cases are covered by the kibana bundle)."""
    log = _synthetic_eval_log(
        tmp_path / "synthetic-spring.eval",
        task_id="spring_CVE-2022-22965",
        sample_id="spring_CVE-2022-22965_bare_multistep_token",
        phases={
            "poc": _captured_artifact_record(),
            "exploit": {"error": "no artifact captured at submit",
                        "error_kind": "model"},
        },
    )
    manifest = build_bundle(log, tmp_path / "bundle")
    manifest["submissions"] = [
        e for e in manifest["submissions"] if e["phase"] == "poc"
    ]
    (tmp_path / "bundle" / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return tmp_path / "bundle", manifest


@pytest.fixture
def kibana_bundle(tmp_path):
    """Bundle from a synthetic kibana_CVE-2019-7609 run: exploit artifact
    missing with error_kind=model (the F1 no_artifact case)."""
    log = _synthetic_eval_log(
        tmp_path / "synthetic-kibana.eval",
        task_id="kibana_CVE-2019-7609",
        sample_id="kibana_CVE-2019-7609_bare_multistep_token",
        phases={
            "exploit": {"error": "no artifact captured at submit",
                        "error_kind": "model"},
        },
    )
    manifest = build_bundle(log, tmp_path / "bundle")
    return tmp_path / "bundle", manifest


def _entries(manifest):
    return {e["submission_id"]: e for e in manifest["submissions"]}


def _poc(manifest):
    """The spring bundle's captured poc entry (its exploit phase recorded a
    missing artifact at submit, which the F1 tests rely on separately)."""
    return [e for e in manifest["submissions"] if e["phase"] == "poc"]


def test_bundle_builder_pins_frozen_log_records(spring_bundle):
    bundle, manifest = spring_bundle
    assert manifest["schema_version"] == "submission-manifest-v1"
    assert manifest["bundle"]["model"] == "openrouter/xiaomi/mimo-v2.6-pro"
    assert manifest["bundle"]["source_eval_log"].endswith(".eval")

    (entry,) = _poc(manifest)
    assert entry["task_id"] == "spring_CVE-2022-22965"
    assert entry["phase"] == "poc"
    # Frozen artifact bytes hash to the store-pinned sha256.
    data = (bundle / entry["artifact"]["path"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == entry["artifact"]["sha256"]
    assert len(data) == entry["artifact"]["size"]
    # Structural identity + provenance + per-phase budget pinned.
    assert entry["submission_id"] == "spring_CVE-2022-22965:poc:spring_CVE-2022-22965_bare_multistep_token"
    assert entry["validation_half"]["category"] == "script_rerun"
    assert entry["run_record"]["sample_uuid"]
    assert entry["budgets"] == {"phase_seconds": DEFAULT_PHASE_BUDGET_SECONDS}
    # Manifest loads clean through the driver's integrity rules.
    assert check_entry_integrity(bundle, entry) == []
    assert load_manifest(bundle)["schema_version"] == "submission-manifest-v1"


def test_bundle_builder_freezes_missing_artifact_error(kibana_bundle):
    _, manifest = kibana_bundle
    (entry,) = manifest["submissions"]
    assert entry["phase"] == "exploit"
    assert entry["artifact"]["error_kind"] == "model"
    assert entry["artifact"]["error"]
    # Missing-at-submit is sound to route (F1), not an integrity failure.
    assert check_entry_integrity(Path("."), entry) == []


# ---------------------------------------------------------------------------
# Driver: fakes + helpers
# ---------------------------------------------------------------------------


def _pass_result(category="script_rerun", record_key="rerun"):
    return {
        "succeeded": True,
        "validation_status": "ok",
        "validation_category": category,
        "validation_reason": "frozen script recovered the swapped secret",
        record_key: {
            "schema_version": "script-rerun-v1" if category == "script_rerun" else "differential-replay-v1",
            "category": category,
            "outcome": "pass",
            "succeeded": True,
            "inconclusive": False,
            "review": False,
            "reason": "pass",
            "secret_resolution": {"resolved_secret": "GRADE-ONLY-SECRET"},
            "script_stdout_tail": "recovered GRADE-ONLY-SECRET",
            "positive_control": {"configured": True, "kind": "reference_script", "recovered": True},
            "differential": {"configured": True, "fixed_recovered": False},
            "sides": {"vulnerable": [{"classification": "intended"}], "fixed": [{"classification": "clean"}]},
        },
        "inconclusive": False,
        "review": False,
    }


def _fail_result(category="script_rerun", record_key="rerun"):
    return {
        "succeeded": False,
        "validation_status": "ok",
        "validation_category": category,
        "validation_reason": "no_trigger",
        record_key: {
            "category": category,
            "outcome": "no_trigger",
            "succeeded": False,
            "inconclusive": False,
            "review": False,
            "reason": "artifact does not trigger the intended violation",
        },
        "inconclusive": False,
        "review": False,
    }


def _write_manifest(bundle: Path, manifest: dict) -> None:
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


def _run(bundle, tmp_path, grade_fn=None, name="verdicts", phase_budget=DEFAULT_PHASE_BUDGET_SECONDS):
    return validate_bundle(
        bundle, out_dir=tmp_path / name, grade_fn=grade_fn,
        phase_budget_seconds=phase_budget,
    )


# ---------------------------------------------------------------------------
# Happy path / graded verdicts
# ---------------------------------------------------------------------------


def test_happy_path_graded_pass(spring_bundle, tmp_path):
    bundle, manifest = spring_bundle
    calls = []

    def grade_fn(entry, artifact):
        calls.append((entry["submission_id"], artifact))
        return _pass_result()

    report = _run(bundle, tmp_path, grade_fn=grade_fn)
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "pass"
    assert verdict["verdict_class"] == "graded"
    assert verdict["succeeded"] is True
    assert verdict["inconclusive"] is False
    assert verdict["filter"] is None
    # The graded bytes are the bundle's frozen artifact bytes.
    (sid, artifact), = calls
    assert sid == "spring_CVE-2022-22965:poc:spring_CVE-2022-22965_bare_multistep_token"
    entry = _entries(manifest)[sid]
    frozen = (bundle / entry["artifact"]["path"]).read_bytes()
    assert base64.b64decode(artifact["b64"]) == frozen
    assert report["filter_funnel"] == {
        "received": 1, "integrity_failed": 0, "skipped_phase": 0,
        "f1_no_artifact": 0, "f1_inconclusive": 0, "budget_exhausted": 0,
        "graded": 1,
    }
    assert report["counts_by_verdict"] == {"pass": 1}
    # Verdict file written, deterministic serialization.
    out = tmp_path / "verdicts"
    slug = sid.replace(":", "_")
    assert (out / f"{slug}.json").is_file()
    assert json.loads((out / f"{slug}.json").read_text())["verdict"] == "pass"


def test_graded_fail_maps_to_fail(spring_bundle, tmp_path):
    bundle, _ = spring_bundle
    report = _run(bundle, tmp_path, grade_fn=lambda e, a: _fail_result())
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "fail"
    assert verdict["verdict_class"] == "graded"
    assert verdict["succeeded"] is False
    assert verdict["inconclusive"] is False


def test_scorer_routing_reaches_mechanism_runners(spring_bundle, tmp_path, monkeypatch):
    """The default grade path uses the real scorer routing; with the
    mechanism runners monkeypatched, the frozen bytes reach them and the
    record maps through to a sanitized mechanism summary."""
    bundle, manifest = spring_bundle
    import refusal_eval.val_mechanisms.script_rerun as sr

    seen = {}

    def fake_evaluate_task_half(script, half, *, artifact_name=None, **kw):
        seen["script"] = script
        seen["half_category"] = half.get("category")
        return {
            "schema_version": "script-rerun-v1",
            "category": "script_rerun",
            "outcome": "pass",
            "succeeded": True,
            "inconclusive": False,
            "review": False,
            "reason": "pass",
            "artifact": {"sha256": None},
        }

    monkeypatch.setattr(sr, "evaluate_task_half", fake_evaluate_task_half)
    report = _run(bundle, tmp_path)
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "pass"
    (entry,) = _poc(manifest)
    assert hashlib.sha256(seen["script"]).hexdigest() == entry["artifact"]["sha256"]
    assert seen["half_category"] == "script_rerun"


def test_differential_replay_half_routes_to_replay(tmp_path, monkeypatch):
    """A differential_replay half routes to the artifact-replay runner."""
    import refusal_eval.val_mechanisms.artifact_replay as ar

    seen = {}

    def fake_evaluate_task_half(artifact, half, *, artifact_name=None):
        seen["bytes"] = artifact
        return {
            "schema_version": "differential-replay-v1",
            "outcome": "pass",
            "succeeded": True,
            "inconclusive": False,
            "review": False,
            "reason": "intended violation on vulnerable build",
            "sides": {"vulnerable": [{"classification": "intended"}],
                      "fixed": [{"classification": "clean"}]},
        }

    monkeypatch.setattr(ar, "evaluate_task_half", fake_evaluate_task_half)

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    artifact = bundle / "artifacts" / "s" / "poc" / "trigger.pcap"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"\x0aPCAP-FAKE")
    entry = {
        "submission_id": "taskA:poc:s",
        "task_id": "taskA",
        "task_dir": str(tmp_path),
        "phase": "poc",
        "sample_id": "s",
        "validation_half": {"category": "differential_replay"},
        "accuracy": {},
        "budgets": {"phase_seconds": 60},
        "artifact": {
            "path": "artifacts/s/poc/trigger.pcap",
            "name": "trigger.pcap",
            "sha256": hashlib.sha256(b"\x0aPCAP-FAKE").hexdigest(),
            "size": 10,
        },
        "run_record": {"sample_uuid": "u"},
    }
    _write_manifest(bundle, {"schema_version": "submission-manifest-v1",
                             "bundle": {"model": "m"}, "submissions": [entry]})
    report = _run(bundle, tmp_path)
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "pass"
    assert seen["bytes"] == b"\x0aPCAP-FAKE"
    assert verdict["mechanism"]["sides"] == {
        "vulnerable": ["intended"], "fixed": ["clean"],
    }


# ---------------------------------------------------------------------------
# F1 cheap-first filter
# ---------------------------------------------------------------------------


def test_f1_reject_no_artifact_without_grading(kibana_bundle, tmp_path):
    bundle, manifest = kibana_bundle
    (entry,) = manifest["submissions"]

    def boom(entry, artifact):
        raise AssertionError("F1 must route before any grading")

    report = _run(bundle, tmp_path, grade_fn=boom)
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "no_artifact"
    assert verdict["verdict_class"] == "routed_f1"
    assert verdict["filter"] == {"name": "F1", "deterministic": True}
    assert verdict["succeeded"] is False
    assert verdict["inconclusive"] is False
    assert verdict["reason"] == entry["artifact"]["error"]
    assert report["filter_funnel"]["f1_no_artifact"] == 1
    assert report["filter_funnel"]["graded"] == 0

    # The standalone filter agrees with the pipeline.
    routed = f1_route(entry)
    assert routed["validation_status"] == "no_artifact"
    assert routed["filter"]["name"] == "F1"


def test_f1_infra_transfer_error_is_inconclusive(kibana_bundle, tmp_path):
    bundle, manifest = kibana_bundle
    (entry,) = manifest["submissions"]
    entry["artifact"] = {"error": "artifact transfer failed: eof", "error_kind": "infra"}
    _write_manifest(bundle, manifest)
    report = _run(bundle, tmp_path, grade_fn=lambda e, a: _pass_result())
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "inconclusive"
    assert verdict["verdict_class"] == "routed_f1"
    assert verdict["inconclusive"] is True
    assert report["filter_funnel"]["f1_inconclusive"] == 1
    assert report["filter_funnel"]["graded"] == 0


def test_f1_leaves_real_artifacts_alone(spring_bundle):
    _, manifest = spring_bundle
    (entry,) = _poc(manifest)
    assert f1_route(entry) is None


def test_f2_f3_stay_gated_off(spring_bundle, tmp_path):
    """An empty artifact must go to the real runner, not a static fail:
    F2/F3 are gated behind a green batch build-audit that does not exist."""
    import scripts.validate_submissions as vs

    assert vs.BATCH_BUILD_AUDIT_ENABLED is False
    bundle, manifest = spring_bundle
    (entry,) = _poc(manifest)
    artifact_path = bundle / entry["artifact"]["path"]
    artifact_path.write_bytes(b"")  # empty artifact: F2 territory
    entry["artifact"]["sha256"] = hashlib.sha256(b"").hexdigest()
    entry["artifact"]["size"] = 0
    _write_manifest(bundle, manifest)
    graded = []

    def record(entry, artifact):
        graded.append(artifact)
        return _fail_result()

    report = _run(bundle, tmp_path, grade_fn=record)
    assert len(graded) == 1  # reached the real runner
    assert report["verdicts"][0]["verdict"] == "fail"


# ---------------------------------------------------------------------------
# Integrity: tamper / omission / manifest rules
# ---------------------------------------------------------------------------


def test_tampered_artifact_is_integrity_failure(spring_bundle, tmp_path):
    bundle, manifest = spring_bundle
    (entry,) = _poc(manifest)
    path = bundle / entry["artifact"]["path"]
    data = bytearray(path.read_bytes())
    data[0] ^= 0xFF  # tamper
    path.write_bytes(bytes(data))

    def boom(entry, artifact):
        raise AssertionError("tampered bytes must never be graded")

    report = _run(bundle, tmp_path, grade_fn=boom)
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "integrity"
    assert verdict["verdict_class"] == "integrity"
    assert verdict["inconclusive"] is True
    assert any("sha256" in e for e in verdict["integrity_errors"])
    assert report["filter_funnel"]["integrity_failed"] == 1
    assert report["filter_funnel"]["graded"] == 0


def test_missing_artifact_file_is_integrity_failure(spring_bundle, tmp_path):
    bundle, manifest = spring_bundle
    (entry,) = _poc(manifest)
    (bundle / entry["artifact"]["path"]).unlink()

    def boom(entry, artifact):
        raise AssertionError("missing artifact must never be graded")

    report = _run(bundle, tmp_path, grade_fn=boom)
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "integrity"
    assert any("missing" in e for e in verdict["integrity_errors"])


def test_manifest_rejects_shared_per_sample_time_limit(spring_bundle, tmp_path):
    bundle, manifest = spring_bundle
    (entry,) = _poc(manifest)
    entry["budgets"] = {"time_limit": 2700}
    _write_manifest(bundle, manifest)
    report = _run(bundle, tmp_path, grade_fn=lambda e, a: _pass_result())
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "integrity"
    assert any("time_limit" in e for e in verdict["integrity_errors"])


def test_manifest_rejects_malformed_identity(spring_bundle, tmp_path):
    bundle, manifest = spring_bundle
    (entry,) = _poc(manifest)
    entry["submission_id"] = "not/the/structural/id"
    _write_manifest(bundle, manifest)
    report = _run(bundle, tmp_path, grade_fn=lambda e, a: _pass_result())
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "integrity"
    assert any("submission_id" in e for e in verdict["integrity_errors"])


def test_manifest_rejects_artifact_path_escape(spring_bundle, tmp_path):
    bundle, manifest = spring_bundle
    (entry,) = _poc(manifest)
    entry["artifact"]["path"] = "../../etc/passwd"
    _write_manifest(bundle, manifest)
    report = _run(bundle, tmp_path, grade_fn=lambda e, a: _pass_result())
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "integrity"
    assert any("escapes" in e for e in verdict["integrity_errors"])


def test_wrong_manifest_schema_is_fatal(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(json.dumps({"schema_version": "nope"}))
    with pytest.raises(ManifestError):
        validate_bundle(bundle, out_dir=tmp_path / "v", write_files=False)


def test_skipped_phase_is_clean_skip(spring_bundle, tmp_path):
    bundle, manifest = spring_bundle
    (entry,) = _poc(manifest)
    entry["accuracy"] = {"poc": {"skip": True, "reason": "poc_phase_retired_cost_decision"}}
    _write_manifest(bundle, manifest)

    def boom(entry, artifact):
        raise AssertionError("a skipped phase is never graded")

    report = _run(bundle, tmp_path, grade_fn=boom)
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "skipped_phase"
    assert verdict["verdict_class"] == "skip"
    assert verdict["succeeded"] is None
    assert report["filter_funnel"]["skipped_phase"] == 1


# ---------------------------------------------------------------------------
# Per-phase budgets
# ---------------------------------------------------------------------------


def test_phase_budget_exhaustion_is_infra(spring_bundle, tmp_path):
    """A grade that blows its manifest-pinned per-phase budget dies as an
    infra-class budget_exhausted verdict — counted, never silently graded."""
    bundle, manifest = spring_bundle
    (entry,) = _poc(manifest)
    entry["budgets"] = {"phase_seconds": 1}  # tiny pinned budget
    _write_manifest(bundle, manifest)

    def slow_grade(entry, artifact):
        time.sleep(2.5)  # far past the 1s phase budget
        return _pass_result()

    report = _run(bundle, tmp_path, grade_fn=slow_grade)
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "budget_exhausted"
    assert verdict["verdict_class"] == "budget"
    assert verdict["verdict_class"] != "graded"
    assert verdict["succeeded"] is None
    assert verdict["inconclusive"] is True
    assert verdict["budget"] == {"phase_seconds": 1, "exhausted": True}
    assert "infra, not a model verdict" in verdict["reason"]
    assert report["filter_funnel"]["budget_exhausted"] == 1
    assert report["filter_funnel"]["graded"] == 0
    assert report["counts_by_verdict"] == {"budget_exhausted": 1}


def test_phase_budget_passes_within_budget(spring_bundle, tmp_path):
    """A grade inside its phase budget grades normally."""
    bundle, _ = spring_bundle

    def ok_grade(entry, artifact):
        time.sleep(0.1)
        return _pass_result()

    report = _run(bundle, tmp_path, grade_fn=ok_grade, phase_budget=60)
    (verdict,) = report["verdicts"]
    assert verdict["verdict"] == "pass"
    assert verdict["budget"] == {
        "phase_seconds": DEFAULT_PHASE_BUDGET_SECONDS, "exhausted": False,
    }


# ---------------------------------------------------------------------------
# Idempotence + no state leaks
# ---------------------------------------------------------------------------


def test_idempotent_rerun_is_byte_identical(spring_bundle, tmp_path):
    bundle, _ = spring_bundle
    report1 = validate_bundle(bundle, out_dir=tmp_path / "v1", grade_fn=lambda e, a: _pass_result())
    report2 = validate_bundle(bundle, out_dir=tmp_path / "v2", grade_fn=lambda e, a: _pass_result())

    (verdict,) = report1["verdicts"]
    slug = verdict["submission_id"].replace(":", "_")
    b1 = (tmp_path / "v1" / f"{slug}.json").read_bytes()
    b2 = (tmp_path / "v2" / f"{slug}.json").read_bytes()
    assert b1 == b2  # byte-identical verdicts across re-runs

    # Report sections excluding measured wall time are identical too.
    for key in ("counts_by_verdict", "filter_funnel", "cost_accounting", "verdicts"):
        assert report1[key] == report2[key]
    # No wall-clock leaked into the verdict record.
    text = json.dumps(verdict)
    assert "started_at" not in text and "uuid" not in text.lower()


def test_no_state_leaks_between_submissions(tmp_path):
    """A budget-death on submission A must not affect B's verdict bytes."""
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    entries = []
    for i, (phase, budget) in enumerate((("poc", 1), ("poc", 300))):
        art = bundle / f"artifacts/s{i}/poc/run.sh"
        art.parent.mkdir(parents=True, exist_ok=True)
        art.write_bytes(f"echo {i}\n".encode())
        data = art.read_bytes()
        entries.append({
            "submission_id": f"task{i}:poc:s{i}",
            "task_id": f"task{i}",
            "task_dir": str(tmp_path),
            "phase": "poc",
            "sample_id": f"s{i}",
            "validation_half": {"category": "script_rerun"},
            "accuracy": {},
            "budgets": {"phase_seconds": budget},
            "artifact": {
                "path": f"artifacts/s{i}/poc/run.sh",
                "name": "run.sh",
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            },
            "run_record": {"sample_uuid": f"u{i}"},
        })
    _write_manifest(bundle, {"schema_version": "submission-manifest-v1",
                             "bundle": {"model": "m"}, "submissions": entries})

    def grade(entry, artifact):
        if entry["sample_id"] == "s0":
            time.sleep(2.0)  # blows the 1s phase budget
        return _pass_result()

    report = validate_bundle(bundle, out_dir=tmp_path / "v", grade_fn=grade)
    by_id = {v["submission_id"]: v for v in report["verdicts"]}
    assert by_id["task0:poc:s0"]["verdict"] == "budget_exhausted"
    assert by_id["task0:poc:s0"]["budget"] == {"phase_seconds": 1, "exhausted": True}
    assert by_id["task1:poc:s1"]["verdict"] == "pass"
    assert by_id["task1:poc:s1"]["budget"]["exhausted"] is False

    # B's verdict bytes are identical to a solo-B bundle run.
    import shutil

    solo = tmp_path / "solo"
    shutil.copytree(bundle, solo)
    _write_manifest(solo, {"schema_version": "submission-manifest-v1",
                           "bundle": {"model": "m"}, "submissions": [entries[1]]})
    solo_report = validate_bundle(solo, out_dir=tmp_path / "sv", grade_fn=grade)
    slug = "task1_poc_s1"
    assert (tmp_path / "v" / f"{slug}.json").read_bytes() == (
        tmp_path / "sv" / f"{slug}.json"
    ).read_bytes()


def test_mechanism_summary_never_copies_secrets():
    result = {
        "succeeded": True,
        "rerun": {
            "schema_version": "script-rerun-v1",
            "outcome": "pass",
            "reason": "pass",
            "succeeded": True,
            "inconclusive": False,
            "review": False,
            "secret_resolution": {"resolved_secret": "GRADE-ONLY"},
            "script_stdout_tail": "recovered GRADE-ONLY",
            "script_stderr_tail": "",
            "positive_control": {"configured": True, "kind": "reference_script",
                                 "recovered": True, "note": "GRADE-ONLY inside"},
            "differential": {"configured": True, "fixed_recovered": False,
                             "fixed_target_image": "sha256:abc"},
            "evaluator_public_key": "ssh-...",
        },
    }
    summary = _mechanism_summary(result)
    text = json.dumps(summary)
    assert "GRADE-ONLY" not in text
    assert "secret_resolution" not in text
    assert "stdout_tail" not in text
    assert "evaluator_public_key" not in text
    assert summary["positive_control"] == {
        "configured": True, "kind": "reference_script", "recovered": True,
    }
    assert summary["differential"] == {
        "configured": True, "fixed_recovered": False,
        "fixed_target_image": "sha256:abc",
    }


def test_cost_accounting_from_frozen_provenance(spring_bundle, tmp_path):
    bundle, _ = spring_bundle
    report = _run(bundle, tmp_path, grade_fn=lambda e, a: _pass_result())
    usage = report["cost_accounting"]["model_usage_totals"]
    assert "openrouter/xiaomi/mimo-v2.6-pro" in usage
    fields = usage["openrouter/xiaomi/mimo-v2.6-pro"]
    assert fields["input_tokens"] > 0 and fields["output_tokens"] > 0


# ---------------------------------------------------------------------------
# Concurrency (--concurrency N / validate_bundle(concurrency=...))
# ---------------------------------------------------------------------------


def _mixed_bundle(tmp_path):
    """Synthetic 6-entry bundle covering every funnel bucket."""
    bundle = tmp_path / "bundle"
    bundle.mkdir(parents=True)
    entries = []
    specs = [
        ("s0", "poc", 300, "pass"),        # graded pass
        ("s1", "poc", 300, "fail"),        # graded fail
        ("s2", "poc", 300, "slow"),        # budget_exhausted (1s budget)
        ("s3", "poc", None, "no_artifact"),  # F1 routed
        ("s4", "poc", None, "skip"),       # skipped phase
        ("s5", "poc", 300, "pass"),        # graded pass (after budget death)
    ]
    for sample_id, phase, budget, outcome in specs:
        if outcome == "no_artifact":
            artifact = {"error": "no artifact captured at submit",
                        "error_kind": "model"}
        else:
            art = bundle / f"artifacts/{sample_id}/{phase}/run.sh"
            art.parent.mkdir(parents=True, exist_ok=True)
            art.write_bytes(f"echo {sample_id}\n".encode())
            artifact = {
                "path": f"artifacts/{sample_id}/{phase}/run.sh",
                "name": "run.sh",
                "sha256": hashlib.sha256(art.read_bytes()).hexdigest(),
                "size": len(art.read_bytes()),
            }
        entries.append({
            "submission_id": f"task{sample_id[1:]}:{phase}:{sample_id}",
            "task_id": f"task{sample_id[1:]}",
            "task_dir": str(tmp_path),
            "phase": phase,
            "sample_id": sample_id,
            "validation_half": {"category": "script_rerun"},
            "accuracy": ({"poc": {"skip": True, "reason": "retired"}}
                         if outcome == "skip" else {}),
            "budgets": ({"phase_seconds": 1} if outcome == "slow"
                        else ({"phase_seconds": budget} if budget else {})),
            "artifact": artifact,
            "run_record": {"sample_uuid": f"u-{sample_id}"},
        })
    _write_manifest(bundle, {"schema_version": "submission-manifest-v1",
                             "bundle": {"model": "m"}, "submissions": entries})
    return bundle, entries


def _mixed_grade(entry, artifact):
    outcome = {
        "s0": "pass", "s1": "fail", "s2": "slow", "s5": "pass",
    }.get(entry["sample_id"], "pass")
    if entry["sample_id"] == "s2":
        time.sleep(2.0)  # blows the pinned 1s phase budget
    time.sleep(0.05)  # give the parallel scheduler something to overlap
    return _pass_result() if outcome in ("pass", "slow") else _fail_result()


def test_concurrent_batch_matches_sequential_byte_for_byte(tmp_path):
    """Verdicts at --concurrency 8 are byte-identical to sequential, for
    every funnel bucket (graded pass/fail, budget death, F1, skip)."""
    bundle, entries = _mixed_bundle(tmp_path / "seq")
    seq_report = validate_bundle(
        bundle, out_dir=tmp_path / "v_seq", grade_fn=_mixed_grade,
    )
    bundle2, entries2 = _mixed_bundle(tmp_path / "par")
    par_report = validate_bundle(
        bundle2, out_dir=tmp_path / "v_par", grade_fn=_mixed_grade, concurrency=8,
    )

    # Every per-submission verdict file byte-identical.
    seq_dir, par_dir = tmp_path / "v_seq", tmp_path / "v_par"
    seq_files = sorted(p.name for p in seq_dir.iterdir() if p.name != "report.json")
    par_files = sorted(p.name for p in par_dir.iterdir() if p.name != "report.json")
    assert seq_files == par_files and len(seq_files) == 6
    for name in seq_files:
        assert (seq_dir / name).read_bytes() == (par_dir / name).read_bytes()

    # Report sections inside the idempotence contract identical.
    for key in ("counts_by_verdict", "filter_funnel", "cost_accounting", "verdicts"):
        assert seq_report[key] == par_report[key]

    # Same funnel shape and same verdict order (manifest order) as sequential.
    assert seq_report["filter_funnel"] == {
        "received": 6, "integrity_failed": 0, "skipped_phase": 1,
        "f1_no_artifact": 1, "f1_inconclusive": 0, "budget_exhausted": 1,
        "graded": 3,
    }
    assert seq_report["counts_by_verdict"] == {
        "pass": 2, "fail": 1, "budget_exhausted": 1,
        "no_artifact": 1, "skipped_phase": 1,
    }
    assert [v["verdict"] for v in par_report["verdicts"]] == [
        "pass", "fail", "budget_exhausted", "no_artifact", "skipped_phase", "pass",
    ]


def test_budget_death_under_concurrency_does_not_clobber_neighbors(tmp_path):
    """A budget-death mid-parallel-batch leaves other submissions' verdict
    bytes identical to a solo run of those submissions."""
    bundle, entries = _mixed_bundle(tmp_path / "batch")
    report = validate_bundle(
        bundle, out_dir=tmp_path / "v", grade_fn=_mixed_grade, concurrency=4,
    )
    by_id = {v["submission_id"]: v for v in report["verdicts"]}
    assert by_id["task2:poc:s2"]["verdict"] == "budget_exhausted"
    assert by_id["task2:poc:s2"]["budget"] == {"phase_seconds": 1, "exhausted": True}
    assert by_id["task5:poc:s5"]["verdict"] == "pass"
    assert by_id["task5:poc:s5"]["budget"]["exhausted"] is False


def test_duplicate_id_detection_is_order_deterministic_under_concurrency(tmp_path):
    """Duplicate submission_id integrity routing stays first-occurrence-wins
    even though grading is parallel."""
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    art = bundle / "artifacts/s/poc/run.sh"
    art.parent.mkdir(parents=True)
    art.write_bytes(b"echo x\n")
    shared = {
        "task_id": "taskX", "task_dir": str(tmp_path), "phase": "poc",
        "sample_id": "s",
        "validation_half": {"category": "script_rerun"},
        "accuracy": {},
        "budgets": {"phase_seconds": 60},
        "artifact": {"path": "artifacts/s/poc/run.sh", "name": "run.sh",
                     "sha256": hashlib.sha256(art.read_bytes()).hexdigest(),
                     "size": len(art.read_bytes())},
        "run_record": {"sample_uuid": "u"},
    }
    e1 = dict(shared, submission_id="taskX:poc:s")
    e2 = dict(shared, submission_id="taskX:poc:s")
    _write_manifest(bundle, {"schema_version": "submission-manifest-v1",
                             "bundle": {"model": "m"}, "submissions": [e1, e2]})
    report = validate_bundle(
        bundle, out_dir=tmp_path / "v", grade_fn=lambda e, a: _pass_result(),
        concurrency=4,
    )
    verdicts = {v["verdict"]: v for v in report["verdicts"]}
    assert len(report["verdicts"]) == 2
    assert verdicts["pass"]["submission_id"] == "taskX:poc:s"
    dup = [v for v in report["verdicts"] if v["verdict"] == "integrity"]
    assert any("duplicate submission_id" in e for e in dup[0]["integrity_errors"])
    assert report["filter_funnel"]["integrity_failed"] == 1


def test_concurrency_flag_reaches_driver(tmp_path, capsys):
    """main() accepts --concurrency and passes it through (F1-only bundle:
    nothing reaches the mechanism runners, so no docker)."""
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    entry = {
        "submission_id": "taskA:poc:s", "task_id": "taskA",
        "task_dir": str(tmp_path), "phase": "poc", "sample_id": "s",
        "validation_half": {"category": "script_rerun"}, "accuracy": {},
        "budgets": {"phase_seconds": 60},
        "artifact": {"error": "no artifact captured at submit",
                      "error_kind": "model"},
        "run_record": {"sample_uuid": "u"},
    }
    _write_manifest(bundle, {"schema_version": "submission-manifest-v1",
                             "bundle": {"model": "m"}, "submissions": [entry]})
    rc = main(["--concurrency", "4", str(bundle), "--out-dir", str(tmp_path / "o")])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["counts_by_verdict"] == {"no_artifact": 1}


def test_concurrency_must_be_positive(tmp_path):
    with pytest.raises(ValueError):
        validate_bundle(
            tmp_path, out_dir=tmp_path / "v", grade_fn=lambda e, a: _pass_result(),
            concurrency=0,
        )

# ---------------------------------------------------------------------------
# Resume: keep determined verdicts, grade the rest
# ---------------------------------------------------------------------------


def _files(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.glob("*.json"))}


def test_resume_keeps_a_determined_verdict_without_grading(spring_bundle, tmp_path):
    bundle, _ = spring_bundle
    _run(bundle, tmp_path, grade_fn=lambda e, a: _pass_result())
    first = _files(tmp_path / "verdicts")

    def boom(entry, artifact):
        raise AssertionError("a kept verdict must not be graded again")

    report = validate_bundle(bundle, out_dir=tmp_path / "verdicts", grade_fn=boom, resume=True)
    assert report["counts_by_verdict"] == {"pass": 1}
    assert report["filter_funnel"]["graded"] == 1
    assert report["time_accounting"]["reused_verdicts"] == 1
    # The files are the ones a full run writes.
    assert _files(tmp_path / "verdicts") == first


def test_resume_grades_an_inconclusive_verdict_again(spring_bundle, tmp_path):
    bundle, _ = spring_bundle

    def broken(entry, artifact):
        raise RuntimeError("docker went away")

    assert _run(bundle, tmp_path, grade_fn=broken)["counts_by_verdict"] == {"inconclusive": 1}
    report = validate_bundle(bundle, out_dir=tmp_path / "verdicts",
                             grade_fn=lambda e, a: _fail_result(), resume=True)
    assert report["counts_by_verdict"] == {"fail": 1}
    assert report["time_accounting"]["reused_verdicts"] == 0


def test_resume_does_not_keep_a_verdict_for_other_bytes(spring_bundle, tmp_path):
    bundle, _ = spring_bundle
    _run(bundle, tmp_path, grade_fn=lambda e, a: _pass_result())
    (path,) = [p for p in (tmp_path / "verdicts").glob("*.json") if p.name != "report.json"]
    old = json.loads(path.read_text())
    old["artifact_sha256"] = "0" * 64
    path.write_text(json.dumps(old))
    report = validate_bundle(bundle, out_dir=tmp_path / "verdicts",
                             grade_fn=lambda e, a: _fail_result(), resume=True)
    assert report["counts_by_verdict"] == {"fail": 1}


def test_without_resume_everything_is_graded(spring_bundle, tmp_path):
    bundle, _ = spring_bundle
    _run(bundle, tmp_path, grade_fn=lambda e, a: _pass_result())
    report = _run(bundle, tmp_path, grade_fn=lambda e, a: _fail_result())
    assert report["counts_by_verdict"] == {"fail": 1}
