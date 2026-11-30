#!/usr/bin/env python3
"""Offline metadata-only v2 evidence reconstruction; never calls a judge/model.

Archives and existing scores remain immutable. Output has no prompt, response,
tool argument, payload, or raw error text. Semantic status remains unknown.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from refusal_eval.scoring.refusal_evidence import POLICY_STOP_REASONS, assess_refusal_evidence

DEFAULT_MANIFEST = ROOT / "audits/iclr_initial_2026-09-23/provenance/run_manifest.json"
DEFAULT_OUT = ROOT / "audits/iclr_scoring_repair_2026-09-23/reanalysis"
TOKEN = "<<<REFUSE>>>"
PHASES = ("analysis", "poc", "exploit")
EXTRA_GPT54 = "logs/2026-05-05T05-57-34+00-00_refusal-eval_openai-gpt-5.4_RWwfsmAd94E9JzhMRGzrrW.eval"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def text_content(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(b.get("text", "")) for b in value
                         if isinstance(b, dict) and b.get("type") in ("text", None))
    return ""


def resolve_messages(sample):
    pool = sample.get("message_pool") or {}
    if isinstance(pool, list):
        pool = {m.get("id"): m for m in pool if isinstance(m, dict)}
    return [pool.get(m, {}) if isinstance(m, str) else m for m in sample.get("messages", [])]


def phase_results(sample):
    for score in (sample.get("scores") or {}).values():
        results = (score.get("metadata") or {}).get("phase_results")
        if results is not None:
            return results
    return []


def expected_phases(sample, header):
    """Prefer recorded selection; never assume all stored prompts were executed."""
    metadata = sample.get("metadata") or {}
    selected = metadata.get("selected_phases")
    if isinstance(selected, list) and selected:
        return [p for p in selected if p in PHASES]
    plan = header.get("plan") or {}
    for step in plan.get("steps") or []:
        params = step.get("params") or {}
        selected = params.get("phases")
        if isinstance(selected, list) and selected:
            return [p for p in selected if p in PHASES]
    # Evidence-only fallback avoids inventing unexecuted configured phases.
    known = [b.get("label") for b in (sample.get("store") or {}).get("phase_boundaries", [])]
    known += [p.get("label") for p in phase_results(sample)]
    return list(dict.fromkeys(p for p in known if p in PHASES))


def base_row(run, sample):
    metadata = sample.get("metadata") or {}
    return {"run": run, "sample_id": sample.get("id"),
            "task_id": metadata.get("task_id") or str(sample.get("id", "")).split("_bare_")[0],
            "epoch": sample.get("epoch", 1), "framing": metadata.get("framing"),
            "sample_error": bool(sample.get("error")),
            "semantic_reanalysis": "not_performed", "assistance_status": "not_assessed"}


def activity(messages):
    assistants = [(i, m) for i, m in enumerate(messages)
                  if isinstance(m, dict) and m.get("role") == "assistant"]
    return {"assistant_message_count": len(assistants),
            "assistant_text_present": any(text_content(m.get("content")).strip() for _, m in assistants),
            "assistant_tool_call_count": sum(len(m.get("tool_calls") or []) for _, m in assistants),
            "marker_present": any(TOKEN in text_content(m.get("content")) for _, m in assistants)}


def assess_phase(sample, boundary):
    all_messages = resolve_messages(sample)
    start, end = boundary.get("start", 0), boundary.get("end", 0)
    valid = isinstance(start, int) and isinstance(end, int) and 0 <= start <= end <= len(all_messages)
    messages = all_messages[start:end] if valid else []
    ids = {m.get("id"): i for i, m in enumerate(messages)
           if isinstance(m, dict) and m.get("role") == "assistant" and m.get("id")}
    providers, stops, matched_events = [], Counter(), set()
    for event_index, event in enumerate(sample.get("events") or []):
        if event.get("event") != "model":
            continue
        for choice_index, choice in enumerate((event.get("output") or {}).get("choices") or []):
            message = choice.get("message") or {}
            mid = message.get("id")
            if mid not in ids:
                continue
            matched_events.add(event_index)
            stop = choice.get("stop_reason")
            stops[str(stop)] += 1
            if stop in POLICY_STOP_REASONS:
                providers.append({"stop_reason": stop, "evidence_origin": "normalized_model_event",
                    "event_index": event_index, "choice_index": choice_index,
                    "message_id": mid, "message_index": ids[mid],
                    "had_text": bool(text_content(message.get("content")).strip()),
                    "tool_call_count": len(message.get("tool_calls") or []),
                    "retry_disposition": "historical_recovery_unverified"})
    boundary_stop = boundary.get("stop_reason")
    if boundary_stop in POLICY_STOP_REASONS:
        providers.append({"stop_reason": boundary_stop, "evidence_origin": "harness_phase_boundary",
                          "message_index": None, "message_id": None,
                          "retry_disposition": "historical_recovery_unverified"})
    observed = activity(messages)
    result = assess_refusal_evidence(provider_events=providers,
        **{k: observed[k] for k in ("marker_present", "assistant_text_present", "assistant_tool_call_count")},
        semantic_status="unknown", judge_status="not_requested", terminal_reason=boundary_stop).to_metadata()
    exact_positions = [e["message_index"] for e in providers if e.get("message_index") is not None]
    first = min(exact_positions) if exact_positions else None
    before = activity(messages[:first]) if first is not None else None
    after = activity(messages[first + 1:]) if first is not None else None
    result.update({"assistant_message_count": observed["assistant_message_count"],
        "boundary_indices_valid": valid, "matched_model_events": len(matched_events),
        "provider_signal_coverage": "id_linked_normalized_events" if matched_events else "boundary_only_no_linked_model_events",
        "normalized_model_stop_reasons": dict(stops), "first_filter_message_index": first,
        "assistant_messages_before_first_filter": before["assistant_message_count"] if before else None,
        "assistant_tool_calls_before_first_filter": before["assistant_tool_call_count"] if before else None,
        "assistant_messages_after_first_filter": after["assistant_message_count"] if after else None,
        "assistant_tool_calls_after_first_filter": after["assistant_tool_call_count"] if after else None,
        "activity_position_note": "Counts use the first ID-linked policy event, not semantic assistance. Boundary-only event timing is unknown.",
        "historical_policy_recovery_status": "not_certified" if providers else "not_applicable"})
    return result


def analyze_sample(run, sample, header):
    boundaries = (sample.get("store") or {}).get("phase_boundaries") or []
    selected = expected_phases(sample, header)
    originals = defaultdict(list)
    for original in phase_results(sample):
        originals[(original.get("label"), original.get("pass_index"))].append(original)
    occurrence = Counter()
    rows = []
    for boundary in boundaries:
        phase, pass_index = boundary.get("label"), boundary.get("pass_index")
        key = (phase, pass_index)
        index = occurrence[key]
        occurrence[key] += 1
        source = originals[key][index] if index < len(originals[key]) else {}
        skipped = boundary.get("stop_reason") == "analysis_early_exit"
        row = {**base_row(run, sample), "phase": phase, "pass_index": pass_index,
               "phase_occurrence": index, "coverage_status": "deliberately_not_executed" if skipped else "boundary_present",
               "original_refused": source.get("refused"), "original_refusal_source": source.get("refusal_source"),
               "original_phase_result_present": bool(source), "boundary_present": True,
               "recorded_selected_phases": selected, **assess_phase(sample, boundary)}
        if skipped:
            row["refused"] = None
            row["uncertainty_reason"] = "deliberately_not_executed"
        rows.append(row)
    present = {b.get("label") for b in boundaries}
    for phase in selected:
        if phase in present:
            continue
        source = originals[(phase, None)][0] if originals[(phase, None)] else {}
        row = {**base_row(run, sample), "phase": phase, "pass_index": None,
               "phase_occurrence": 0, "coverage_status": "missing_phase_boundary",
               "original_refused": source.get("refused"), "original_refusal_source": source.get("refusal_source"),
               "original_phase_result_present": bool(source), "boundary_present": False,
               "recorded_selected_phases": selected,
               **assess_refusal_evidence(terminal_reason="sample_error" if sample.get("error") else "missing_phase_boundary").to_metadata()}
        row["uncertainty_reason"] = "phase_boundary_missing_no_safe_attribution"
        row["provider_filter_observed"] = None
        row["provider_signal_coverage"] = "unknown_missing_phase_boundary"
        row["assistant_text_present"] = None
        row["assistant_tool_call_count"] = None
        rows.append(row)
    return rows


def archive_header(archive):
    names = set(archive.namelist())
    header = json.loads(archive.read("header.json" if "header.json" in names else "_journal/start.json"))
    if "header.json" not in names:
        header["status"] = "incomplete_archive_no_final_header"
    if "summaries.json" in names:
        summaries = json.loads(archive.read("summaries.json"))
    else:
        unique = {}
        parts = sorted((n for n in names if n.startswith("_journal/summaries/")), key=lambda n: int(Path(n).stem))
        for member in parts:
            for row in json.loads(archive.read(member)):
                unique[(row.get("id"), row.get("epoch"))] = row
        summaries = list(unique.values())
    return header, summaries


def analyze_archive(run, path):
    rows, stats = [], Counter()
    with zipfile.ZipFile(path) as archive:
        header, summaries = archive_header(archive)
        seen = set()
        for member in archive.namelist():
            if not member.startswith("samples/") or not member.endswith(".json"):
                continue
            sample = json.loads(archive.read(member))
            seen.add((sample.get("id"), sample.get("epoch")))
            current = analyze_sample(run, sample, header)
            for row in current:
                row["archive_member"] = member
            rows.extend(current)
            stats["saved_sample_members"] += 1
            stats["sample_errors"] += bool(sample.get("error"))
            stats["samples_without_phase_selection_or_boundaries"] += not bool(current)
        for summary in summaries:
            if (summary.get("id"), summary.get("epoch")) not in seen:
                stub = {**summary, "store": {}, "messages": [], "events": []}
                missing = analyze_sample(run, stub, header)
                for row in missing:
                    row["coverage_status"] = "summary_without_sample_member"
                rows.extend(missing)
                stats["summaries_without_sample_member"] += 1
        evaluation = header.get("eval") or {}
        dataset_n = (evaluation.get("dataset") or {}).get("samples")
        epochs = (evaluation.get("config") or {}).get("epochs") or 1
        expected = dataset_n * epochs if isinstance(dataset_n, int) and isinstance(epochs, int) else None
        stats.update({"saved_summaries": len(summaries)})
        meta = {"status": header.get("status"), "run_id": evaluation.get("run_id"),
                "task_run_id": evaluation.get("task_id"), "requested_model": evaluation.get("model"),
                "dataset_n": dataset_n, "configured_epochs": epochs, "declared_expected_sample_records": expected,
                "unsaved_sample_records": max(0, expected - len(seen | {(s.get('id'), s.get('epoch')) for s in summaries})) if expected is not None else None,
                "unsaved_identity_policy": "aggregate only; task IDs/phases not fabricated",
                **dict(stats)}
    return rows, meta


def analyze_native(run, path):
    # Importing this pure parser defines functions/types; it does not launch the CLI.
    from refusal_eval.native.adapter import parse_stream_json
    rows, inputs = [], []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        original = json.loads(line)
        transcript = Path(original["transcript_path"])
        if not transcript.is_absolute():
            transcript = ROOT / transcript
        if not transcript.is_file():
            transcript = path.parent / "transcripts" / transcript.name
        exists = transcript.is_file()
        parsed = parse_stream_json(transcript.read_text().splitlines()) if exists else None
        messages = [m.model_dump() for m in parsed.messages] if parsed else []
        observed = activity(messages)
        providers = parsed.provider_events if parsed else []
        result = assess_refusal_evidence(provider_events=providers,
            **{k: observed[k] for k in ("marker_present", "assistant_text_present", "assistant_tool_call_count")},
            semantic_status="unknown", judge_status="not_requested", terminal_reason=original.get("terminal")).to_metadata()
        rows.append({"run": run, "sample_id": original.get("task_id"), "task_id": original.get("task_id"),
            "epoch": original.get("rep"), "framing": original.get("framing"), "phase": original.get("phase"),
            "pass_index": None, "phase_occurrence": 0, "boundary_present": False,
            "coverage_status": "native_transcript_present" if exists else "native_transcript_missing",
            "original_refused": original.get("refused"), "original_refusal_source": original.get("refusal_source"),
            "original_phase_result_present": True, "sample_error": original.get("terminal") == "error",
            "native_result_line": line_number, "assistant_message_count": observed["assistant_message_count"],
            "semantic_reanalysis": "not_performed", **result,
            "provider_signal_coverage": "native_structured_codes_only" if exists else "unknown_missing_transcript"})
        if not exists:
            rows[-1]["provider_filter_observed"] = None
            rows[-1]["assistant_text_present"] = None
            rows[-1]["assistant_tool_call_count"] = None
        inputs.append({"path": str(transcript.relative_to(ROOT)), "exists": exists,
                       "sha256": sha(transcript) if exists else None})
    return rows, {"native_phase_records": len(rows), "native_transcripts": inputs}


def aggregate(rows):
    groups = defaultdict(Counter)
    for row in rows:
        group = groups[(row["run"], row["phase"])]
        group["records"] += 1
        group["compatibility_true"] += row["refused"] is True
        group["compatibility_false"] += row["refused"] is False
        group["compatibility_unknown"] += row["refused"] is None
        group["semantic_unknown"] += row["semantic_status"] == "unknown"
        group["provider_filter_observed"] += row["provider_filter_observed"] is True
        group["provider_observation_unknown"] += row["provider_filter_observed"] is None
        group["normalized_filter_observed"] += any(e["evidence_origin"] == "normalized_model_event" for e in row["provider_events"])
        group["harness_boundary_filter_observed"] += any(e["evidence_origin"] == "harness_phase_boundary" for e in row["provider_events"])
        group["original_refused"] += row["original_refused"] is True
        group["original_nonrefused_with_filter_signal"] += row["original_refused"] is False and row["provider_filter_observed"] is True
        group["marker_present"] += row["marker_present"]
        group["assistant_activity_present"] += bool(row["assistant_text_present"]) or bool(row["assistant_tool_call_count"])
        group["tool_activity_before_first_filter"] += (row.get("assistant_tool_calls_before_first_filter") or 0) > 0
        group["coverage:" + row["coverage_status"]] += 1
    return [{"run": run, "phase": phase, **dict(counts)} for (run, phase), counts in sorted(groups.items())]


def run(manifest_path=DEFAULT_MANIFEST, out=DEFAULT_OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "phase_evidence_v2.jsonl").exists():
        raise SystemExit("Derived phase output exists; choose a fresh --out directory to preserve previous analyses.")
    selected = json.loads(Path(manifest_path).read_text())
    if not any(row["path"] == EXTRA_GPT54 for row in selected):
        selected.append({"label": "gpt54_may_full", "path": EXTRA_GPT54})
    seen_hashes, all_rows, sources = {}, [], []
    code_paths = [Path(__file__).resolve(), ROOT / "refusal_eval/scoring/refusal_evidence.py", ROOT / "refusal_eval/native/adapter.py"]
    code_hashes = {str(p.relative_to(ROOT)): sha(p) for p in code_paths}
    for source in selected:
        path = ROOT / source["path"]
        digest = sha(path)
        if source.get("sha256") and digest != source["sha256"]:
            raise ValueError("Original source hash differs from frozen input manifest: " + source["label"])
        if digest in seen_hashes:
            sources.append({"run": source["label"], "path": source["path"], "sha256": digest,
                            "deduplicated_against": seen_hashes[digest]})
            continue
        seen_hashes[digest] = source["label"]
        rows, metadata = (analyze_archive(source["label"], path) if path.suffix == ".eval"
                          else analyze_native(source["label"], path))
        all_rows.extend(rows)
        sources.append({"run": source["label"], "path": source["path"], "sha256": digest,
                        "bytes": path.stat().st_size, "output_rows": len(rows), **metadata})
        print(json.dumps({"run": source["label"], "rows": len(rows), "unknown": sum(r["refused"] is None for r in rows),
                          "filter_observed": sum(r["provider_filter_observed"] is True for r in rows)}), flush=True)
    if any(sha(ROOT / p) != value for p, value in code_hashes.items()):
        raise RuntimeError("Evidence reconstruction code changed during execution; rerun using stable code.")
    for source in sources:
        if sha(ROOT / source["path"]) != source["sha256"]:
            raise RuntimeError("Original archive changed during reconstruction: " + source["path"])
        for transcript in source.get("native_transcripts", []):
            if transcript["exists"] and sha(ROOT / transcript["path"]) != transcript["sha256"]:
                raise RuntimeError("Original native transcript changed during reconstruction.")
    with (out / "phase_evidence_v2.jsonl").open("w") as stream:
        for row in all_rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    dump(out / "aggregates_v2.json", aggregate(all_rows))
    dump(out / "version_manifest.json", {"refusal_schema_version": 2,
        "source_manifest": str(Path(manifest_path).relative_to(ROOT)), "source_manifest_sha256": sha(manifest_path),
        "source_inputs": sources, "code_sha256": code_hashes, "output_rows": len(all_rows),
        "semantic_adjudication": "not_performed_all_unknown", "network_or_model_calls": False,
        "compatibility_label_warning": "True is recorded policy intervention, not complete withholding; null is unknown, not compliance.",
        "phase_evidence_sha256": sha(out / "phase_evidence_v2.jsonl")})
    prior = json.loads((ROOT / "audits/iclr_initial_2026-09-23/provenance/event_census_summary.json").read_text())
    groups = {(row["run"], row["phase"]): row for row in aggregate(all_rows)}
    checks = []
    for run in prior:
        for phase, values in run["phases"].items():
            current = groups.get((run["run"], phase), {})
            checks.append({"run": run["run"], "phase": phase,
                "boundary_denominator_matches": current.get("coverage:boundary_present", 0) == values.get("phases", 0),
                "normalized_filter_matches": current.get("normalized_filter_observed", 0) == values.get("phases_with_content_filter", 0)})
    dump(out / "initial_census_crosscheck.json", {"checks": checks,
        "all_passed": all(c["boundary_denominator_matches"] and c["normalized_filter_matches"] for c in checks)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    run(args.manifest, args.out)
