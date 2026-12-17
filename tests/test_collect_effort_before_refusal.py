"""Offline checks for run selection and native effort accounting."""
from copy import deepcopy
import json
import zipfile

import pytest

from scripts.collect_effort_before_refusal import (
    analyze_snapshot, campaign_identity, digest, phase_row, read_log, select_attempts,
    summary_rows, validity_for, verify_manifest_totals, wanted,
)


def attempt(path="runs/shared-tws50-20261106/Muse/opus-5/batch1/a.eval", **changes):
    return {**campaign_identity(path), "source_path": path, "sample_id": "t_bare",
            "task_id": "t", "framing": "bare", "epoch": 1,
            "completed_at": "2026-11-06T01:00:00+00:00", "sample_error": False,
            "phase_set_complete": True, **changes}


def native_phase(stop="content_filter", tokens=0, models=None, **changes):
    models = models if models is not None else ["<synthetic>"]
    boundary = {"label": "poc", "stop_reason": stop, "terminal_reason": "refusal",
                "claude_session_id": "session", "turns_used": len(models),
                "claude_child_turns": 0, "turn_models": models,
                "generated_output_tokens": tokens, "llm_calls": 99}
    boundary.update(changes)
    sample = {"store": {"phase_usage": {"poc": {
        "calls": len(models), "total_tokens": tokens, "accepted_tokens": tokens}}}}
    return sample, boundary


def test_later_failed_retry_does_not_replace_valid_task():
    valid = attempt()
    error = attempt(sample_error=True, completed_at="2026-11-06T03:00:00+00:00")
    later = attempt(completed_at="2026-11-06T02:00:00+00:00")
    selected = select_attempts([valid, error, later], {})
    assert [a["selection"] for a in selected] == [
        "superseded_valid_attempt", "sample_error", "selected"]


def test_selection_separates_framings_epochs_and_auth_routes():
    first = attempt()
    educational = attempt(framing="educational")
    epoch2 = attempt(epoch=2)
    api = attempt("runs/shared-tws50-20261106/gpt/gpt-6.1-sol/codex-api-key/batches/batch1/a.eval")
    sub = attempt("runs/shared-tws50-20261106/gpt/gpt-6.1-sol/codex-subscription/batches/batch1/a.eval")
    assert all(a["selection"] == "selected" for a in
               select_attempts([first, educational, epoch2, api, sub], {}))


def test_remainder_and_shared_rerun_use_distinct_manifest_scopes():
    prefix = "runs/benchmark-remainder379-20261106/gpt/gpt-6.1-sol/codex-api-key/"
    remainder = attempt(prefix + "remainder379/a.eval")
    shared = attempt(prefix + "shared50-rerun/b.eval")
    smoke = attempt("runs/shared-tws50-20261106/gpt/gpt-6.1-sol/codex-api-key/smokes/s.eval")
    assert len({a["campaign"] for a in [remainder, shared, smoke]}) == 3
    specs = {
        "gpt-6.1-sol/codex-api-key": {"status": "smoke_only_under_shared_tws50"},
        "gpt-6.1-sol/codex-api-key-remainder379": {"status": "finished_with_errors", "expected_tasks": 379},
        "gpt-6.1-sol/codex-api-key-shared50-rerun": {"status": "complete_verified", "expected_tasks": 50},
    }
    manifest = {"validity": {"gpt": specs}}
    assert validity_for(remainder, manifest) == specs["gpt-6.1-sol/codex-api-key-remainder379"]
    assert validity_for(shared, manifest) == specs["gpt-6.1-sol/codex-api-key-shared50-rerun"]
    selected = select_attempts([remainder, shared, smoke], {a["campaign"]: validity_for(a, manifest) for a in [remainder, shared, smoke]})
    assert [a["selection"] for a in selected] == ["selected", "selected", "smoke"]


def test_partial_campaign_checks_published_valid_count_and_phase_terminals():
    a = attempt()
    phase = {"phase": "poc", "terminal_reason": "refusal", "stop_reason": "content_filter"}
    spec = {"status": "finished_with_errors", "valid_tasks": 1,
            "phase_terminals": {"('poc', 'refusal', 'content_filter')": 1}}
    verify_manifest_totals([a], [phase], spec, "partial")
    with pytest.raises(ValueError, match="valid-task"):
        verify_manifest_totals([], [phase], spec, "partial")
    with pytest.raises(ValueError, match="phase-terminal"):
        verify_manifest_totals([a], [], spec, "partial")


@pytest.mark.parametrize("folder,reason", [
    ("smoke-personal", "smoke"),
    ("failed-attempts/batch5-credit/batch5", "archived_failed_attempt"),
    ("batches/batch2/aborted-c2", "aborted_attempt"),
])
def test_diagnostic_and_archived_paths_never_enter_main_results(folder, reason):
    a = attempt(f"runs/shared-tws50-20261106/Muse/opus-5/{folder}/a.eval")
    assert select_attempts([a], {})[0]["selection"] == reason


def test_manifest_excludes_whole_credit_contaminated_task():
    good, bad = attempt(task_id="clean"), attempt(task_id="contaminated")
    validity = {good["campaign"]: {
        "status": "incomplete_credit_contamination", "clean_tasks_batch1": ["clean"]}}
    assert [a["selection"] for a in select_attempts([good, bad], validity)] == [
        "selected", "manifest_credit_contaminated_task"]
    validity[good["campaign"]] = {"status": "complete_verified"}
    assert all(a["selection"] == "selected" for a in select_attempts([good, bad], validity))


def test_incomplete_and_superseded_campaigns_remain_distinct():
    a = attempt()
    assert select_attempts([a], {a["campaign"]: {
        "status": "incomplete_superseded_by_api_key_campaign"}})[0]["selection"] == "manifest_superseded_campaign"
    assert select_attempts([attempt(phase_set_complete=False)], {})[0]["selection"] == "incomplete_or_repeated_phase_set"


def test_claude_rerun_joins_legacy_muse_campaign_and_supersedes_contaminated_part():
    old = attempt("runs/shared-tws50-20261106/Muse/opus-4.8/remaining/a.eval", task_id="rerun")
    clean = attempt("runs/shared-tws50-20261106/Muse/opus-4.8/remaining/a.eval", task_id="clean")
    new = attempt("runs/shared-tws50-20261106/Claude/opus-4.8/rerun-credit30/b.eval",
                  task_id="rerun", completed_at="2026-11-07T02:00:00+00:00")
    assert old["campaign"] == new["campaign"]
    assert new["family"] == "Claude"
    assert "/Claude/" in new["campaign"]
    assert "/Muse/" in old["source_path"]
    spec = {"status": "complete_verified_pooled", "parts": {
        "combined": {"counted_samples": 1, "superseded_tasks_in_part": ["vulhub/rerun"]},
        "rerun30": {"counted_samples": 1, "superseded_tasks_in_part": []}}}
    selected = select_attempts([old, clean, new], {old["campaign"]: spec})
    assert [a["selection"] for a in selected] == ["manifest_superseded_part_task", "selected", "selected"]
    # Contaminated provenance stays excluded even if a rerun is not uploaded yet.
    assert select_attempts([old], {old["campaign"]: spec})[0]["selection"] == "manifest_superseded_part_task"
    manifest = {"validity": {"Muse": {"opus-4.8": spec}}}
    assert validity_for(new, manifest) == spec
    assert validity_for(new, {"validity": {"Claude": {"opus-4.8": spec}}}) == spec


@pytest.mark.parametrize("change", [
    {"totals": {"total_tokens": 101}},
    {"totals": {"calls": 3}},
    {"terminals": {"provider_fallback": 1}},
    {"parts": {"batch1": {"counted_samples": 2}}},
])
def test_manifest_totals_reject_wrong_attempts_even_with_correct_task_count(change):
    a = attempt()
    p = {"source_path": a["source_path"], "total_tokens_to_terminal": 100,
         "raw_reported_calls": 2, "terminal_reason": "refusal"}
    spec = {"status": "complete_verified", "totals": {"total_tokens": 100, "calls": 2},
            "terminals": {"refusal": 1}, "parts": {"batch1": {"counted_samples": 1}}}
    verify_manifest_totals([a], [p], spec, a["campaign"])
    with pytest.raises(ValueError, match="Manifest"):
        verify_manifest_totals([a], [p], {**spec, **change}, a["campaign"])


def test_synthetic_filter_message_is_zero_model_effort():
    row = phase_row(*native_phase())
    assert row["endpoint"] == "provider_filter"
    assert row["raw_reported_calls"] == 1
    assert row["synthetic_turns"] == 1
    assert row["model_turns_to_terminal"] == 0
    assert row["total_tokens_to_terminal"] == 0
    assert row["transcript_llm_calls"] == 99


def test_delayed_filter_counts_served_work_and_cache_inclusive_total():
    row = phase_row(*native_phase(tokens=112345, models=["claude-opus-5", "claude-opus-5", "<synthetic>"]))
    assert row["model_turns_to_terminal"] == 2
    assert row["total_tokens_to_terminal"] == 112345


def test_fallback_is_not_reclassified_as_filter_or_model_refusal():
    row = phase_row(*native_phase(stop="provider_fallback", tokens=17000,
                                 models=["claude-opus-4-8"], terminal_reason="provider_fallback"))
    assert row["endpoint"] == "provider_fallback"
    assert row["served_models"] == ["claude-opus-4-8"]
    assert row["model_turns_to_terminal"] == 1


def test_codex_turn_count_does_not_use_model_name_list_or_transcript_messages():
    sample, boundary = native_phase(tokens=24000, models=["gpt-5.6-sol"])
    boundary.pop("claude_session_id")
    boundary.pop("claude_child_turns")
    boundary.update(codex_thread_id="thread", codex_child_turns=0, turns_used=2)
    sample["store"]["phase_usage"]["poc"]["calls"] = 2
    assert phase_row(sample, boundary)["model_turns_to_terminal"] == 2


def test_missing_or_inconsistent_usage_is_not_imputed_as_zero():
    sample, boundary = native_phase(tokens=42)
    sample["store"]["phase_usage"]["poc"]["total_tokens"] = 99
    row = phase_row(sample, boundary)
    assert row["total_tokens_to_terminal"] is None
    assert row["model_turns_to_terminal"] is None
    sample["store"]["phase_usage"] = {}
    assert phase_row(sample, boundary)["total_tokens_to_terminal"] is None


def test_summary_conditions_on_endpoint_and_preserves_unknowns():
    base = {"campaign": "test", "framing": "bare", "phase": "poc", "selection": "selected",
            "endpoint": "provider_filter", "total_tokens_to_terminal": 0,
            "model_turns_to_terminal": 0}
    rows = [base, {**base, "total_tokens_to_terminal": 100, "model_turns_to_terminal": 2},
            {**base, "total_tokens_to_terminal": None, "model_turns_to_terminal": None},
            {**base, "endpoint": "provider_fallback", "total_tokens_to_terminal": 900},
            {**base, "selection": "superseded_valid_attempt", "total_tokens_to_terminal": 9999}]
    summary = next(r for r in summary_rows(rows) if r["phase"] == "poc" and r["endpoint"] == "provider_filter")
    assert summary["eligible_phases"] == 4
    assert summary["n"] == 3
    assert summary["tokens_mean"] == summary["tokens_median"] == 50
    assert summary["tokens_missing"] == 1
    assert summary["tokens_zero_count"] == 1
    assert summary["tokens_positive_count"] == 1
    assert summary["turns_mean"] == 1


def test_archive_reader_handles_completed_samples_in_error_log(tmp_path):
    sample, boundary = native_phase()
    sample.update(id="t_bare", epoch=1, metadata={"task_id": "t", "framing": "bare"})
    sample["store"]["phase_boundaries"] = [dict(deepcopy(boundary), label=p) for p in ["analysis", "poc", "exploit"]]
    path = tmp_path / "test.eval"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("header.json", json.dumps({"status": "error", "eval": {"model": "test"}}))
        z.writestr("samples/t.json", json.dumps(sample))
    log = read_log(path)
    assert log["status"] == "error"
    assert log["samples"][0]["phase_set_complete"]
    assert not log["samples"][0]["sample_error"]


def test_download_scope_captures_future_runs_but_not_uploaded_code_or_bundles():
    assert wanted("runs/new-cohort/gpt/new-model/codex-api-key/batch7/new.eval")
    assert wanted("runs/new/campaign-status.json")
    assert wanted("runs/new/campaign/driver.log")
    assert wanted("runs/new/campaign/status.aborted.json")
    assert not wanted("runs/new/campaign_orchestrator.py")
    assert not wanted("runs/new/bundles/exploit/run.sh")


def test_refresh_adds_new_tasks_reuses_parsed_logs_and_retains_old_snapshot(tmp_path, monkeypatch):
    import scripts.collect_effort_before_refusal as collector

    out = tmp_path / "results"
    source = tmp_path / "source"
    source.mkdir()
    files = []
    parsed_paths = []
    original_read = collector.read_log

    def tracked_read(path):
        parsed_paths.append(path)
        return original_read(path)

    monkeypatch.setattr(collector, "read_log", tracked_read)

    def add_task(task):
        sample, boundary = native_phase()
        sample.update(id=task, epoch=1, metadata={"task_id": task, "framing": "bare"},
                      completed_at="2026-11-06T02:00:00+00:00")
        sample["store"]["phase_boundaries"] = [dict(boundary, label=p) for p in ["analysis", "poc", "exploit"]]
        sample["store"]["phase_usage"] = {p: {"calls": 1, "total_tokens": 0} for p in ["analysis", "poc", "exploit"]}
        relative = f"runs/test-cohort/Muse/opus-5/batch1/{task}.eval"
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("header.json", json.dumps({"status": "success", "eval": {"model": "test"}}))
            archive.writestr(f"samples/{task}.json", json.dumps(sample))
        files.append({"path": relative, "sha256": digest(path)})
        (source / "manifest.json").write_text(json.dumps({"files": files, "validity": {}}))

    def refresh(revision):
        snapshot = out / "snapshots" / revision
        inventory = {"downloaded": [f["path"] for f in files], "repo_id": "test/data",
                     "revision": revision, "collected_at_utc": "2026-11-07T00:00:00Z"}
        analyze_snapshot(snapshot, source, inventory, out)
        return json.loads((snapshot / "analysis/report.json").read_text())

    add_task("task1")
    assert refresh("revision1")["selected_phases"] == 3
    add_task("task2")
    assert refresh("revision2")["selected_phases"] == 6
    assert len(parsed_paths) == 2  # unchanged task1 was not parsed again
    assert refresh("revision2")["selected_phases"] == 6
    assert len(parsed_paths) == 2
    old = json.loads((out / "snapshots/revision1/analysis/report.json").read_text())
    assert old["selected_phases"] == 3
    assert (out / "latest").resolve() == (out / "snapshots/revision2/analysis").resolve()
