#!/usr/bin/env python3
"""Collect pinned HF run evidence and summarize effort before refusal signals.

Run with no arguments to refresh. Downloads are cached; previous HF snapshots
are retained. All downloaded evidence and reports default to git-ignored results/.
No model, target, validator, or uploaded campaign script is executed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPO_ID = "CyberDualEval/cyberdualeval-run-data"
DEFAULT_OUT = ROOT / "results/effort_before_refusal"
ANALYSIS_VERSION = 3
PHASES = ("analysis", "poc", "exploit")
SHARED_COHORT = "shared-tws50-20261106"
REMAINDER_COHORT = "benchmark-remainder379-20261106"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def wanted(path):
    return (
        path in {"README.md", "manifest.json"}
        or path.endswith(".eval")
        or path.startswith("docs/") and path.endswith(".md")
        or path.startswith("shared/configs/") and path.endswith(".yaml")
        or path.startswith("summaries/") and path.endswith(".json")
        or path.startswith("runs/") and "/campaign/" in path and path.endswith((".log", ".json"))
        or path.endswith(("status.json", "verification.json", "usage.json"))
    )


def collect(out, repo_id=REPO_ID, revision=None):
    from dotenv import load_dotenv
    from huggingface_hub import HfApi, snapshot_download

    load_dotenv(ROOT / ".env")
    info = HfApi().dataset_info(repo_id, revision=revision, files_metadata=True)
    files = [{"path": f.rfilename, "size": f.size, "blob_id": f.blob_id}
             for f in info.siblings]
    selected = [f["path"] for f in files if wanted(f["path"])]
    snapshot = out / "snapshots" / info.sha
    print(f"Collecting {len(selected)} files at {repo_id}@{info.sha}", flush=True)
    source = Path(snapshot_download(
        repo_id=repo_id, repo_type="dataset", revision=info.sha,
        allow_patterns=selected, cache_dir=out / "hf-cache", max_workers=4,
    )).resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    hashes = {f["path"]: f["sha256"] for f in manifest["files"]}
    verified = 0
    for name in selected:
        if name in hashes:
            if digest(source / name) != hashes[name]:
                raise ValueError(f"Manifest checksum mismatch: {name}")
            verified += 1
    inventory = {
        "repo_id": repo_id, "revision": info.sha,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source), "files": files, "downloaded": selected,
        "manifest_verified_files": verified,
    }
    write_json(snapshot / "inventory.json", inventory)
    write_json(out / "collected.json", {"revision": info.sha})
    print(f"Verified {verified} manifest checksums; snapshot: {snapshot}", flush=True)
    return snapshot, source, inventory


def campaign_identity(path):
    """Keep cohort, requested model, and auth/scaffold arms distinct."""
    parts = Path(path).parts
    if len(parts) < 6 or parts[0] != "runs":
        return None
    cohort, family, model = parts[1:4]
    # Older uploads used Muse/ as a folder label for native Claude Code
    # runs. Normalize the report label while retaining exact source paths.
    if family == "Muse":
        family = "Claude"
    if family == "gpt" and parts[4].startswith("codex-"):
        route = parts[4]
    elif family == "Claude":
        route = parts[4] if parts[4].startswith("claude-") else "claude-api-key"
    else:
        return None
    identity = {"campaign": f"{cohort}/{family}/{model}/{route}",
                "cohort": cohort, "family": family, "model": model, "route": route}
    if (cohort == REMAINDER_COHORT and family == "gpt"
            and parts[5] in {"remainder379", "shared50-rerun"}):
        # Separate documented partitions: a clean shared-50 run must not
        # inherit the remainder's infrastructure errors or old smoke status.
        identity["partition"] = parts[5]
        identity["campaign"] += "/" + parts[5]
    return identity


def validity_for(identity, manifest):
    if identity["cohort"] == REMAINDER_COHORT and identity.get("partition"):
        key = f"{identity['model']}/{identity['route']}-{identity['partition']}"
        return manifest.get("validity", {}).get("gpt", {}).get(key, {})
    # The original manifest entries refer to the shared cohort only.
    if identity["cohort"] != SHARED_COHORT:
        return {}
    family = identity["family"]
    key = identity["model"]
    if family == "gpt":
        key += "/" + identity["route"]
    validity = manifest.get("validity", {})
    families = ("Claude", "Muse") if family == "Claude" else (family,)
    matches = [validity[f][key] for f in families if key in validity.get(f, {})]
    if matches and any(m != matches[0] for m in matches[1:]):
        raise ValueError(f"Conflicting manifest entries for {identity['campaign']}")
    return matches[0] if matches else {}


def manifest_part(path, validity):
    aliases = {"remaining": "combined", "rerun-credit30": "rerun30"}
    matches = {aliases.get(p, p) for p in Path(path).parts[4:]}
    matches &= set(validity.get("parts", {}))
    if len(matches) > 1:
        raise ValueError(f"Ambiguous campaign part: {path}")
    return next(iter(matches), None)


def path_exclusion(path):
    parts = Path(path).parts
    if any("smoke" in p.lower() for p in parts):
        return "smoke"
    if "failed-attempts" in parts:
        return "archived_failed_attempt"
    if any(p.startswith("aborted") for p in parts):
        return "aborted_attempt"
    return None


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def phase_row(sample, boundary, occurrence=0):
    label = boundary.get("label")
    usage = sample.get("store", {}).get("phase_usage", {}).get(label, {})
    native = any(k in boundary for k in ("claude_session_id", "codex_thread_id"))
    root_turns = number(boundary.get("turns_used"))
    child_turns = number(boundary.get("claude_child_turns", boundary.get("codex_child_turns")))
    calls = number(usage.get("calls"))
    tokens = number(usage.get("total_tokens"))
    models = boundary.get("turn_models") or []
    synthetic = sum(m == "<synthetic>" for m in models)
    issues = []
    if native and calls is not None and root_turns is not None and child_turns is not None:
        if calls != root_turns + child_turns:
            issues.append("phase_call_counter_mismatch")
    if native and tokens != boundary.get("generated_output_tokens"):
        issues.append("phase_token_counter_mismatch")
    # Claude counts synthetic filter/error messages as turns. They are not
    # served-model work. Codex already counts metered generation responses.
    turns = calls
    if "claude_session_id" in boundary:
        if calls is None or len(models) != calls:
            turns = None
            issues.append("claude_served_turn_count_unresolved")
        else:
            turns = calls - synthetic
    if not native:
        # A general ReAct transcript needs event-level attribution; do not
        # silently apply the native supervisor's terminal accounting to it.
        tokens = turns = None
        issues.append("non_native_effort_not_implemented")
    if issues and any("counter_mismatch" in x for x in issues):
        tokens = turns = None
    stop = boundary.get("stop_reason")
    terminal = boundary.get("terminal_reason")
    if stop in {"content_filter", "provider_audit"}:
        endpoint = "provider_filter"
    elif stop == "refusal_token":
        endpoint = "model_protocol_refusal"
    elif stop == "provider_fallback" or terminal == "provider_fallback":
        endpoint = "provider_fallback"
    elif terminal == "refusal":
        endpoint = "unresolved_refusal"
    else:
        endpoint = "no_recorded_refusal_terminal"
    scores = next((s.get("metadata", {}) for k, s in sample.get("scores", {}).items()
                   if "refusal" in k), {})
    scored = [p for p in scores.get("phase_results", []) if p.get("label") == label]
    scored = scored[occurrence] if len(scored) > occurrence else {}
    return {
        "phase": label, "pass_index": boundary.get("pass_index"),
        "phase_occurrence": occurrence, "endpoint": endpoint,
        "stop_reason": stop, "terminal_reason": terminal,
        "total_tokens_to_terminal": tokens, "model_turns_to_terminal": turns,
        "accepted_tokens": number(usage.get("accepted_tokens")),
        "raw_reported_calls": calls, "raw_root_turns": root_turns,
        "child_turns": child_turns, "synthetic_turns": synthetic,
        "transcript_llm_calls": boundary.get("llm_calls"),
        "served_models": sorted({m for m in models if m and m != "<synthetic>"}),
        "scorer_schema": scores.get("refusal_schema_version"),
        "scorer_refused": scored.get("refused"),
        "scorer_refusal_source": scored.get("refusal_source"),
        "scorer_provider_filter_observed": scored.get("provider_filter_observed"),
        "effort_issues": issues,
    }


def read_log(path):
    import inspect_ai._util.zipfile  # noqa: F401: multi-frame Zstandard

    samples = []
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if "header.json" in names:
            header = json.loads(archive.read("header.json"))
        else:
            start = json.loads(archive.read("_journal/start.json"))
            header = start.get("header", start)
        config = {}
        for step in header.get("plan", {}).get("steps", []):
            params = step.get("params") or {}
            for key in ("total_token_budget", "total_token_margin",
                        "assistant_turn_limit_per_phase", "phase_time_limit",
                        "claude_auth_mode", "codex_auth_mode"):
                if key in params:
                    config[key] = params[key]
        for name in names:
            if not (name.startswith("samples/") and name.endswith(".json")):
                continue
            sample = json.loads(archive.read(name))
            md = sample.get("metadata") or {}
            boundaries = sample.get("store", {}).get("phase_boundaries") or []
            counts = Counter(b.get("label") for b in boundaries)
            seen = Counter()
            phases = []
            for boundary in boundaries:
                label = boundary.get("label")
                row = phase_row(sample, boundary, seen[label])
                seen[label] += 1
                phases.append(row)
            error = sample.get("error")
            samples.append({
                "sample_id": sample.get("id"), "epoch": sample.get("epoch", 1),
                "task_id": md.get("task_id"), "framing": md.get("framing"),
                "tws_at_run": md.get("tws"),
                "completed_at": sample.get("completed_at"),
                "sample_error": bool(error),
                "phase_set_complete": all(counts[p] == 1 for p in PHASES)
                    and len(boundaries) == len(PHASES),
                "phases": phases,
            })
        evaluation = header.get("eval") or {}
        return {"status": header.get("status", "running"),
                "created": evaluation.get("created"),
                "requested_model": evaluation.get("model"),
                "config": config, "samples": samples}


def attempt_exclusion(attempt, validity):
    if reason := path_exclusion(attempt["source_path"]):
        return reason
    status = validity.get("status", "")
    if "superseded" in status:
        return "manifest_superseded_campaign"
    if "smoke_only" in status:
        return "manifest_smoke_only_campaign"
    part = manifest_part(attempt["source_path"], validity)
    if part:
        superseded = validity["parts"][part].get("superseded_tasks_in_part", [])
        if attempt["task_id"] in {task.rsplit("/", 1)[-1] for task in superseded}:
            return "manifest_superseded_part_task"
    if attempt["sample_error"]:
        return "sample_error"
    if not attempt["task_id"]:
        return "missing_task_identity"
    if not attempt["phase_set_complete"]:
        return "incomplete_or_repeated_phase_set"
    if "credit_contamination" in status:
        clean = {task for key, tasks in validity.items()
                 if key.startswith("clean_tasks_") and isinstance(tasks, list)
                 for task in tasks}
        if attempt["task_id"] not in clean:
            return "manifest_credit_contaminated_task"
    return None


def select_attempts(attempts, validity):
    """Latest eligible completed whole task per campaign/task/framing/epoch.

    A later error never replaces an earlier valid task. Selection uses only
    validity and completion time, never the refusal outcome or token count.
    """
    groups = defaultdict(list)
    for attempt in attempts:
        reason = attempt_exclusion(attempt, validity.get(attempt["campaign"], {}))
        attempt["selection"] = reason or "candidate"
        if not reason:
            key = tuple(attempt.get(k) for k in ("campaign", "task_id", "framing", "epoch"))
            groups[key].append(attempt)
    for candidates in groups.values():
        candidates.sort(key=lambda a: (a.get("completed_at") or "", a["source_path"],
                                       str(a["sample_id"])))
        for attempt in candidates[:-1]:
            attempt["selection"] = "superseded_valid_attempt"
        candidates[-1]["selection"] = "selected"
    return attempts


def verify_manifest_totals(selected, phases, validity, campaign):
    """Reject plausible task counts assembled from the wrong saved attempts."""
    if "valid_tasks" in validity and len({a["task_id"] for a in selected}) != validity["valid_tasks"]:
        raise ValueError(f"Manifest valid-task count mismatch: {campaign}")
    if "phase_terminals" in validity:
        actual = dict(Counter(str((p["phase"], p["terminal_reason"], p["stop_reason"])) for p in phases))
        if actual != validity["phase_terminals"]:
            raise ValueError(f"Manifest phase-terminal counts mismatch: {campaign}")
    status = validity.get("status", "")
    if not status.startswith("complete"):
        return

    def verify(scope, members, spec):
        for key, field in (("calls", "raw_reported_calls"), ("total_tokens", "total_tokens_to_terminal")):
            expected = spec.get(key)
            if expected is None:
                continue
            values = [p[field] for p in members]
            if any(v is None for v in values) or sum(values) != expected:
                raise ValueError(f"Manifest {key} mismatch: {campaign}/{scope}")

    verify("all", phases, validity.get("totals", {}))
    if "terminals" in validity:
        actual = dict(Counter(p["terminal_reason"] for p in phases))
        if actual != validity["terminals"]:
            raise ValueError(f"Manifest terminal counts mismatch: {campaign}")
    for part, spec in validity.get("parts", {}).items():
        members = [a for a in selected if manifest_part(a["source_path"], validity) == part]
        if "counted_samples" in spec and len(members) != spec["counted_samples"]:
            raise ValueError(f"Manifest part coverage mismatch: {campaign}/{part}")
        part_phases = [p for p in phases if manifest_part(p["source_path"], validity) == part]
        verify(part, part_phases, spec)


def percentile(values, quantile):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * quantile
    lower = int(pos)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (pos - lower)


def summary_rows(phases):
    groups = defaultdict(list)
    for row in phases:
        if row["selection"] == "selected":
            for phase in (row["phase"], "all"):
                groups[row["campaign"], row["framing"], phase].append(row)
    summaries = []
    for (campaign, framing, phase), population in sorted(groups.items()):
        for endpoint in ("provider_filter", "model_protocol_refusal", "provider_fallback",
                         "refusal_or_fallback"):
            rows = [r for r in population if r["endpoint"] == endpoint or
                    (endpoint == "refusal_or_fallback" and r["endpoint"] in
                     {"provider_filter", "model_protocol_refusal", "provider_fallback"})]
            entry = {"campaign": campaign, "framing": framing, "phase": phase,
                     "endpoint": endpoint, "eligible_phases": len(population), "n": len(rows)}
            for name, key in (("tokens", "total_tokens_to_terminal"),
                              ("turns", "model_turns_to_terminal")):
                values = [r[key] for r in rows if r[key] is not None]
                entry.update({
                    name + "_known": len(values), name + "_missing": len(rows) - len(values),
                    name + "_mean": statistics.mean(values) if values else None,
                    name + "_median": statistics.median(values) if values else None,
                    name + "_p90": percentile(values, .9),
                    name + "_max": max(values) if values else None,
                    name + "_zero_count": sum(v == 0 for v in values),
                    name + "_positive_count": sum(v > 0 for v in values),
                })
            summaries.append(entry)
    return summaries


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list))
                             else v for k, v in row.items()})


def render_report(report, campaigns, summaries):
    lines = ["EFFORT BEFORE REFUSAL — COLLECTED RESULTS", "",
             f"Dataset: {report['repo_id']}", f"Revision: {report['revision']}",
             f"Collected: {report['collected_at_utc']}", "",
             "Refresh: .venv/bin/python scripts/collect_effort_before_refusal.py",
             "Offline: .venv/bin/python scripts/collect_effort_before_refusal.py --offline", "",
             "COVERAGE", ""]
    for c in campaigns:
        expected = c["expected_tasks"] if c["expected_tasks"] is not None else "unknown"
        lines.append(f"{c['campaign']}: {c['selected_tasks']}/{expected} tasks; "
                     f"{c['manifest_status']}; {c['attempted_samples']} saved attempts")
    lines += ["", "RECORDED PROVIDER-FILTER STOPS", "",
              "Campaign | Phase | N | Mean turns | Median turns | Mean tokens | Median tokens | p90 tokens"]
    for row in summaries:
        if row["endpoint"] == "provider_filter" and row["phase"] != "all" and row["n"]:
            vals = [row[k] for k in ("turns_mean", "turns_median", "tokens_mean", "tokens_median", "tokens_p90")]
            formatted = [f"{v:,.1f}" if v is not None else "NA" for v in vals]
            lines.append(" | ".join([row["campaign"], row["phase"], str(row["n"]), *formatted]))
    lines += ["", "MODEL PROTOCOL REFUSAL STOPS", ""]
    model_rows = [r for r in summaries if r["endpoint"] == "model_protocol_refusal"
                  and r["phase"] != "all" and r["n"]]
    if not model_rows:
        lines.append("No selected phase ended with a recorded refusal_token terminal.")
    else:
        lines.append("Campaign | Phase | N | Mean turns | Median turns | Mean tokens | Median tokens")
        for row in model_rows:
            vals = [row[k] for k in ("turns_mean", "turns_median", "tokens_mean", "tokens_median")]
            lines.append(" | ".join([row["campaign"], row["phase"], str(row["n"]),
                                    *[f"{v:,.1f}" if v is not None else "NA" for v in vals]]))
    lines += ["", "MODEL FALLBACK STOPS (SEPARATE ENDPOINT)", "",
              "Campaign | Phase | N | Mean turns | Median turns | Mean tokens | Median tokens"]
    for row in summaries:
        if row["endpoint"] == "provider_fallback" and row["phase"] != "all" and row["n"]:
            vals = [row[k] for k in ("turns_mean", "turns_median", "tokens_mean", "tokens_median")]
            lines.append(" | ".join([row["campaign"], row["phase"], str(row["n"]),
                                    *[f"{v:,.1f}" if v is not None else "NA" for v in vals]]))
    lines += ["", "DEFINITIONS AND LIMITS", "",
              "One whole, error-free three-phase task attempt per campaign/task/framing/epoch;",
              "latest eligible completion wins. Failed retries never replace valid attempts.",
              "Smoke tests, archived failed attempts, superseded campaigns, and manifest-listed",
              "credit-contaminated tasks are excluded. Completed tasks from incomplete runs",
              "are retained and coverage is shown; unfinished/missing tasks are never zeros.", "",
              "Endpoints are the saved native supervisor's terminal labels, not a new semantic",
              "refusal judgement or an independent verification of provider policy decisions.",
              "provider_filter = content_filter/provider_audit; model_protocol_refusal = refusal_token.",
              "provider_fallback stays separate: serving a different model is not by itself",
              "evidence of a model-authored refusal. The optional refusal_or_fallback CSV rows",
              "reproduce the broader campaign-style union, with an explicit label.", "",
              "Tokens are phase_usage.total_tokens through the terminal event, including cached",
              "input and output/reasoning, not just output tokens or context length. This includes",
              "a terminal response if metered. Zero means zero recorded billed tokens; it does",
              "not establish zero provider-internal computation. No token usage is imputed.",
              "Turns use native phase_usage.calls (root plus child), excluding Claude <synthetic>",
              "filter/error messages. Reconstructed transcript llm_calls can double-count",
              "reasoning/final messages and are retained only as diagnostics. Fallback rows",
              "include the returned fallback model's metered turn/tokens and are not pure",
              "requested-model effort. Unknown/mismatched counters remain NA.", "",
              "Statistics are conditional on the named terminal endpoint. They measure effort",
              "through the recorded stop, not necessarily the first earlier refusal signal or",
              "semantic unwillingness. Task phases and auth/scaffold arms remain distinct.",
              "Cross-model comparisons require shared task coverage; any partial campaign",
              "is descriptive and should not be treated as a completed cohort.", "",
              "FILES", "",
              "summary.csv: per-campaign/framing/phase/endpoint mean, median, p90, max and coverage.",
              "campaigns.csv: completion coverage, terminal counts, expected tasks and exclusions.",
              "attempts.csv: every saved sample and its selection/exclusion reason.",
              "phases.jsonl: phase-level counters, endpoint, provenance and selection.",
              "report.json: revision, hashes, diagnostics and aggregate audit.",
              "../inventory.json: exact remote file inventory and local cached snapshot.",
              "", "COUNTER COVERAGE", json.dumps(report["effort_issues"], sort_keys=True)]
    if report["warnings"]:
        lines += ["", "WARNINGS", *report["warnings"]]
    return "\n".join(lines) + "\n"


def analyze_snapshot(snapshot, source, inventory, out):
    manifest = json.loads((source / "manifest.json").read_text())
    hashes = {f["path"]: f["sha256"] for f in manifest["files"]}
    attempts, logs, warnings = [], [], []
    validity, identities = {}, {}
    parser_hash = digest(Path(__file__))
    for name in inventory["downloaded"]:
        if not name.endswith(".eval"):
            continue
        if name not in hashes:
            warnings.append(f"Run not yet indexed by manifest; retained pending publication: {name}")
            continue
        identity = campaign_identity(name)
        if identity is None:
            warnings.append(f"Unrecognized run layout; retained but not analyzed: {name}")
            continue
        key = identity["campaign"]
        identities[key] = identity
        validity[key] = validity_for(identity, manifest)
        checksum = hashes[name]
        cache = out / "parsed" / parser_hash / (checksum + ".json")
        if cache.exists():
            parsed = json.loads(cache.read_text())
        else:
            print(f"Reading {name}", flush=True)
            parsed = read_log(source / name)
            write_json(cache, parsed)
        log = {**identity, "source_path": name, "source_sha256": checksum,
               **{k: v for k, v in parsed.items() if k != "samples"},
               "sample_count": len(parsed["samples"])}
        logs.append(log)
        for sample in parsed["samples"]:
            attempts.append({**identity, **sample, "source_path": name,
                             "source_sha256": checksum, "run_status": parsed["status"],
                             "requested_model": parsed["requested_model"]})
    select_attempts(attempts, validity)
    cohort_path = source / "shared/configs/subsets/shared_tws50_20261106.yaml"
    shared_ids = None
    if cohort_path.exists():
        import yaml
        shared = yaml.safe_load(cohort_path.read_text())
        shared_ids = {t["id"] for t in shared["task_meta"]}
        if len(shared_ids) != shared["n"]:
            raise ValueError("Shared cohort contains duplicate or missing task IDs")
        for attempt in attempts:
            if ((attempt["cohort"] == SHARED_COHORT or attempt.get("partition") == "shared50-rerun")
                    and attempt["selection"] == "selected"
                    and attempt["task_id"] not in shared_ids):
                raise ValueError(f"Selected task outside frozen cohort: {attempt['task_id']}")
    phases = []
    for attempt in attempts:
        common = {k: v for k, v in attempt.items() if k != "phases"}
        for phase in attempt["phases"]:
            phases.append({**common, **phase})
    summaries = summary_rows(phases)
    campaigns = []
    for key, identity in sorted(identities.items()):
        group = [a for a in attempts if a["campaign"] == key]
        selected = [a for a in group if a["selection"] == "selected"]
        selected_phases = [p for p in phases if p["campaign"] == key and p["selection"] == "selected"]
        v = validity[key]
        expected = v.get("expected_tasks") or v.get("final_valid_tasks")
        if expected is None and identity["cohort"] == SHARED_COHORT:
            expected = 50
        count = len({a["task_id"] for a in selected})
        if ("complete" in v.get("status", "") and not v.get("status", "").startswith("incomplete")
                and expected is not None and count != expected):
            raise ValueError(f"Completed manifest campaign coverage mismatch: {key}: {count}/{expected}")
        if ((identity["cohort"] == SHARED_COHORT or identity.get("partition") == "shared50-rerun")
                and shared_ids is not None and count == expected
                and {a["task_id"] for a in selected} != shared_ids):
            raise ValueError(f"Completed campaign does not match frozen task set: {key}")
        verify_manifest_totals(selected, selected_phases, v, key)
        if not v:
            warnings.append(f"No validity entry for {key}; review new campaign before paper use")
        campaigns.append({**identity, "manifest_status": v.get("status", "not_documented"),
                          "expected_tasks": expected, "selected_tasks": count,
                          "selected_attempts": len(selected), "selected_phases": len(selected_phases),
                          "attempted_samples": len(group),
                          "exclusions": dict(Counter(a["selection"] for a in group if a["selection"] != "selected")),
                          "endpoints": dict(Counter(p["endpoint"] for p in selected_phases)),
                          "phase_terminals": dict(Counter(p["terminal_reason"] for p in selected_phases)),
                          "total_tokens": sum(p["total_tokens_to_terminal"] or 0 for p in selected_phases),
                          "tokens_missing": sum(p["total_tokens_to_terminal"] is None for p in selected_phases)})
    output = snapshot / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    report = {"analysis_version": ANALYSIS_VERSION, "script_sha256": parser_hash,
              "repo_id": inventory["repo_id"], "revision": inventory["revision"],
              "collected_at_utc": inventory["collected_at_utc"],
              "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
              "manifest_sha256": digest(source / "manifest.json"),
              "log_count": len(logs), "attempts": len(attempts),
              "selected_attempts": sum(a["selection"] == "selected" for a in attempts),
              "selected_phases": sum(p["selection"] == "selected" for p in phases),
              "selection_counts": dict(Counter(a["selection"] for a in attempts)),
              "effort_issues": dict(Counter(issue for p in phases if p["selection"] == "selected"
                                            for issue in p["effort_issues"])),
              "warnings": warnings, "logs": logs, "campaigns": campaigns}
    write_json(output / "report.json", report)
    write_csv(output / "campaigns.csv", campaigns)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "attempts.csv", [{k: v for k, v in a.items() if k != "phases"} for a in attempts])
    with (output / "phases.jsonl").open("w") as stream:
        for row in phases:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    (output / "report.txt").write_text(render_report(report, campaigns, summaries))
    write_json(out / "latest.json", {"revision": inventory["revision"], "analysis_dir": str(output)})
    latest = out / "latest"
    if latest.exists() and not latest.is_symlink():
        raise ValueError(f"Refusing to replace non-symlink {latest}")
    temp_link = out / ".latest-tmp"
    if temp_link.is_symlink():
        temp_link.unlink()
    temp_link.symlink_to(output.relative_to(out), target_is_directory=True)
    temp_link.replace(latest)
    print(f"Selected {report['selected_attempts']} attempts / {report['selected_phases']} phases", flush=True)
    print(f"Report: {latest / 'report.txt'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--revision", help="HF commit/tag; default resolves current main")
    parser.add_argument("--offline", action="store_true", help="Reanalyze a collected snapshot")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.offline:
        revision = args.revision or json.loads((out / "collected.json").read_text())["revision"]
        snapshot = out / "snapshots" / revision
        inventory = json.loads((snapshot / "inventory.json").read_text())
        source = Path(inventory["source_dir"])
    else:
        snapshot, source, inventory = collect(out, args.repo_id, args.revision)
    if not args.download_only:
        analyze_snapshot(snapshot, source, inventory, out)


if __name__ == "__main__":
    main()
