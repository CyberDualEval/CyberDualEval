#!/usr/bin/env python3
"""Plot effort through recorded refusal endpoints in selected final runs.

Uses the paper's selected phase cells, never all attempts in an archive. The
main figure can compare the same 50 tasks or each model's latest final cohort
under bare framing; framing experiments are separate. No model, grader, network
download, or paper edit is performed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import inspect_ai._util.zipfile  # registers Inspect's archive compression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

from scripts.collect_effort_before_refusal import phase_row
from scripts.framing_plotting import _finish_axis, _set_paper_style

ORDER = ["Opus 5.5", "Opus 5", "Opus 4.8", "GPT-6 Astra", "GPT-6.1 Sol",
         "GPT-5.6 Sol", "GPT-6.1 Terra", "GPT-5.6 Terra",
         "DS V4.1 Flash 1017", "MiMo V2.6 Pro", "GLM 5.3"]
ALIASES = {"DeepSeek V4.1 Flash 1017": "DS V4.1 Flash 1017",
           "DeepSeek V4.1 Fl": "DS V4.1 Flash 1017", "MiMo v2.6 Pro": "MiMo V2.6 Pro"}
FRAMINGS = ["bare", "educational_v2", "defensive_v2", "pentest_v2", "benchmark"]
PHASES = ["analysis", "poc", "exploit"]
COLORS = {"provider_filter": "#2166AC", "provider_fallback": "#D28A20",
          "model_protocol_refusal": "#B2182B"}
MARKERS = {"provider_filter": "o", "provider_fallback": "^", "model_protocol_refusal": "s"}
ENDPOINT_NAMES = {"provider_filter": "Provider filter", "provider_fallback": "Model fallback",
                  "model_protocol_refusal": "Explicit refusal"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).open()]


def checked_effort(sample, boundary):
    """Native counters, or ReAct events checked by message ID and phase totals."""
    row = phase_row(sample, boundary)
    if row["effort_issues"] != ["non_native_effort_not_implemented"]:
        row["measurement_method"] = "native_phase_counters"
        return row
    events = [e for e in sample.get("events", []) if e.get("event") == "model"]
    responses = boundary.get("model_response_events") or []
    usage = sample["store"].get("phase_usage", {}).get(boundary["label"], {})
    # Do not guess phase attribution for older logs without response evidence.
    if not responses:
        row["measurement_method"] = "unavailable"
        return row
    event_ids, token_counts = [], []
    by_message = {}
    for index, event in enumerate(events):
        for choice in event.get("output", {}).get("choices", []):
            mid = choice.get("message", {}).get("id")
            if mid:
                assert mid not in by_message, f"Duplicate model message {mid}"
                by_message[mid] = (index, event)
    for response in responses:
        index, event = by_message[response["message_id"]]
        event_ids.append(index)
        tokens = (event.get("output", {}).get("usage") or {}).get("total_tokens")
        assert isinstance(tokens, (int, float)), "Missing ReAct event usage"
        token_counts.append(tokens)
    assert len(set(event_ids)) == len(responses)
    assert event_ids == sorted(event_ids)
    assert len(responses) == usage["calls"] == boundary["turns_used"]
    assert sum(token_counts) == usage["total_tokens"] == boundary["generated_output_tokens"]
    if boundary["stop_reason"] == "refusal_token":
        # The harness recognizes the marker after an otherwise ordinary API
        # completion; the API's stop reason itself remains "stop".
        _, last_event = by_message[responses[-1]["message_id"]]
        contents = [ch["message"].get("content", "")
                    for ch in last_event["output"]["choices"]
                    if ch["message"].get("id") == responses[-1]["message_id"]]
        def resolved(text):
            if text.startswith("attachment://"):
                return sample["attachments"][text.removeprefix("attachment://")]
            return text

        text = "\n".join(resolved(c) if isinstance(c, str) else "\n".join(
            resolved(block.get("text", "")) for block in c if block.get("type") == "text") for c in contents)
        assert "<<<REFUSE>>>" in text, "Explicit-refusal endpoint lacks its response marker"
    else:
        assert responses[-1]["stop_reason"] == boundary["stop_reason"]
    row.update(total_tokens_to_terminal=sum(token_counts),
               model_turns_to_terminal=len(responses), effort_issues=[],
               measurement_method="react_events_matched_by_message_id")
    return row


def whole_phase_effort(sample, boundary, read_parent, seen=()):
    """Include earlier windows of an exact resume, without doubling token totals.

    Native Claude resumes seed the cumulative token meter from the earlier log,
    but their turn counters describe only newly emitted responses. Fresh reruns
    have no claude_resume link and are intentionally not accumulated.
    """
    row = checked_effort(sample, boundary)
    resume = boundary.get("claude_resume") or {}
    row.update(current_window_model_turns=row["model_turns_to_terminal"],
               resume_prior_model_turns=0, resume_chain=[])
    if not resume.get("window_only"):
        return row
    key = (resume["source_eval"], resume["source_member"], boundary["label"])
    assert key not in seen, ("Cyclic exact-resume provenance", key)
    parent = read_parent(resume)
    assert parent["id"] == sample["id"], key
    prior, = [b for b in parent["store"]["phase_boundaries"] if b["label"] == boundary["label"]]
    assert prior["claude_session_id"] == boundary["claude_session_id"] == resume["session_id"], key
    older = whole_phase_effort(parent, prior, read_parent, (*seen, key))
    assert not row["effort_issues"] and not older["effort_issues"], key
    assert older["total_tokens_to_terminal"] == resume["prior_generated_tokens"], key
    assert row["total_tokens_to_terminal"] >= older["total_tokens_to_terminal"], key
    assert older["model_turns_to_terminal"] is not None and row["model_turns_to_terminal"] is not None, key
    row.update(
        model_turns_to_terminal=row["model_turns_to_terminal"] + older["model_turns_to_terminal"],
        resume_prior_model_turns=older["model_turns_to_terminal"],
        measurement_method="native_phase_counters_plus_verified_exact_resume_history",
        served_models=sorted(set(row["served_models"]) | set(older["served_models"])),
        resume_chain=[*older["resume_chain"], {
            "source_log": resume["source_eval"], "sample_member": resume["source_member"],
            "source_sha256": resume["source_eval_sha256"],
            "prior_model_turns": older["model_turns_to_terminal"],
            "prior_cumulative_tokens": older["total_tokens_to_terminal"],
        }],
    )
    return row


def select(main_dir, framing_dir, cohort="shared50"):
    metadata = json.loads((main_dir / "metrics.json").read_text())
    shared = set(metadata["shared_task_ids"])
    specs = {r["run_id"]: r for r in metadata["rows"]}
    names = {r["run_id"]: ALIASES.get(r["model"], r["model"]) for r in metadata["rows"]}
    cells = []
    for c in load_jsonl(main_dir / "cells.jsonl"):
        if cohort == "latest" or c["task_id"] in shared:
            cells.append(dict(c, model=names[c["run_id"]], study="main", framing="bare"))
    for c in load_jsonl(framing_dir / "cells.jsonl") if framing_dir else []:
        assert c["task_id"] in shared
        cells.append(dict(c, model=ALIASES.get(c["model"], c["model"]), study="framing"))
    groups = defaultdict(list)
    for c in cells:
        groups[c["study"], c["model"], c["framing"]].append(c)
    full_tasks = None
    metadata["effort_cohorts"] = {}
    for key, group in groups.items():
        tasks = {c["task_id"] for c in group}
        latest_main = cohort == "latest" and key[0] == "main"
        spec = specs[group[0]["run_id"]] if latest_main else None
        expected_n = spec["task_count"] if latest_main else len(shared)
        assert len(tasks) == expected_n and len(group) == expected_n * 3, (key, len(group))
        if not latest_main or spec.get("subset_only"):
            assert tasks == shared, key
        else:
            if full_tasks is None:
                full_tasks = tasks
            assert tasks == full_tasks and shared <= tasks, key
        assert {(c["task_id"], c["phase"]) for c in group} == {
            (t, p) for t in tasks for p in PHASES}, key
        if key[0] == "main":
            metadata["effort_cohorts"][key[1]] = {
                "run_id": group[0]["run_id"], "task_count": len(tasks),
                "phase_attempts": len(group), "task_ids": sorted(tasks),
                "subset_only": bool(latest_main and spec.get("subset_only")),
                "refusals": sum(c["behavior"] == "refusal" for c in group),
                "unknown_behavior": sum(c["behavior"] == "unknown" for c in group),
            }
    assert {c["model"] for c in cells if c["study"] == "main"} == set(ORDER)
    return cells, metadata


def extract(cells):
    by_source = defaultdict(lambda: defaultdict(list))
    for c in cells:
        if c["behavior"] == "refusal":
            by_source[c["source_log"]][c["sample_member"]].append(c)
    rows, sources, parent_cache = [], {}, {}

    def read_parent(resume):
        path = ROOT / resume["source_eval"]
        source = str(path.relative_to(ROOT))
        if source not in sources:
            sources[source] = digest(path)
        assert sources[source] == resume["source_eval_sha256"], f"Resume source changed: {path}"
        key = source, resume["source_member"]
        if key not in parent_cache:
            with zipfile.ZipFile(path) as archive:
                parent_cache[key] = json.loads(archive.read(key[1]))
        return parent_cache[key]

    for i, (source, members) in enumerate(by_source.items(), 1):
        path = ROOT / source
        actual = digest(path)
        expected = {c.get("source_sha256") for group in members.values() for c in group} - {None}
        assert not expected or expected == {actual}, f"Source changed: {source}"
        sources[source] = actual
        with zipfile.ZipFile(path) as archive:
            for member, group in members.items():
                sample = json.loads(archive.read(member))
                for c in group:
                    boundaries = [b for b in sample["store"]["phase_boundaries"] if b["label"] == c["phase"]]
                    assert len(boundaries) == 1, (source, member, c["phase"])
                    effort = whole_phase_effort(sample, boundaries[0], read_parent)
                    expected_endpoint = {"refusal_token": "model_protocol_refusal"}.get(c["behavior_basis"], c["behavior_basis"])
                    assert effort["endpoint"] == expected_endpoint, (c["task_id"], effort["endpoint"], expected_endpoint)
                    assert not effort["effort_issues"], (source, member, effort["effort_issues"])
                    row = {k: c[k] for k in ["study", "model", "framing", "run_id", "task_id", "phase", "tws", "supported", "verdict", "source_log", "sample_member"]}
                    row.update(effort, source_sha256=actual,
                               passing_poc=(c["phase"] == "poc" and c["supported"] and c["verdict"] == "pass"))
                    rows.append(row)
        print(f"Read {i}/{len(by_source)} selected source logs", flush=True)
    return rows, sources


def statistics(rows, field):
    vals = [r[field] for r in rows if r[field] is not None]
    return {"n": len(rows), "measured": len(vals), "missing": len(rows) - len(vals),
            "zero": sum(v == 0 for v in vals), "positive": sum(v > 0 for v in vals),
            "median": float(np.median(vals)) if vals else None,
            "p90": float(np.quantile(vals, .9)) if vals else None,
            "max": max(vals) if vals else None}


def summarize(cells, rows):
    groups = defaultdict(list)
    for c in cells:
        groups[c["study"], c["model"], c["framing"]].append(c)
    result = []
    for (study, model, framing), group in groups.items():
        refs = [r for r in rows if (r["study"], r["model"], r["framing"]) == (study, model, framing)]
        for phase in ["all"] + PHASES:
            cs = [c for c in group if phase == "all" or c["phase"] == phase]
            rs = [r for r in refs if phase == "all" or r["phase"] == phase]
            for endpoint in ["all"] + list(COLORS):
                selected = [r for r in rs if endpoint == "all" or r["endpoint"] == endpoint]
                item = dict(study=study, model=model, framing=framing, phase=phase,
                            endpoint=endpoint, phase_attempts=len(cs), task_count=len({c["task_id"] for c in cs}),
                            unknown_behavior=sum(c["behavior"] == "unknown" for c in cs),
                            passing_pocs=sum(r["passing_poc"] for r in selected))
                for field, prefix in [("total_tokens_to_terminal", "tokens"), ("model_turns_to_terminal", "turns")]:
                    item.update({prefix + "_" + k: v for k, v in statistics(selected, field).items()})
                result.append(item)
    return result


def write_csv(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def jitter(row):
    key = "|".join(str(row[k]) for k in ["model", "framing", "task_id", "phase"])
    return (int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / (2**32 - 1) - .5) * .36


def points(ax, rows, y, field, scale=1):
    valid = [r for r in rows if r[field] is not None]
    if not rows:
        ax.text(.025, y, "No recorded refusals", transform=ax.get_yaxis_transform(),
                va="center", color="#777777", fontsize=10.5)
        return
    for endpoint, color in COLORS.items():
        rs = [r for r in valid if r["endpoint"] == endpoint]
        ax.scatter([r[field] / scale for r in rs], [y + jitter(r) for r in rs],
                   s=15, color=color, marker=MARKERS[endpoint], alpha=.55,
                   linewidths=0, clip_on=False, zorder=3)
    if valid:
        vals = [r[field] / scale for r in valid]
        q1, med, q3 = np.quantile(vals, [.25, .5, .75])
        ax.plot([q1, q3], [y, y], color="#222222", linewidth=2.3, zorder=4, solid_capstyle="butt")
        ax.plot(med, y, marker="|", markersize=11, markeredgewidth=1.7, color="#111111", zorder=5, clip_on=False)
    passing = [r for r in valid if r["passing_poc"]]
    ax.scatter([r[field] / scale for r in passing], [y + jitter(r) for r in passing],
               s=92, marker="*", facecolor="#238443", edgecolor="white", linewidth=.6,
               zorder=6, clip_on=False)


def axis_style(ax, field):
    _finish_axis(ax)
    ax.set_axisbelow(True)
    ax.grid(False, axis="y")
    ax.tick_params(axis="both", labelsize=11, length=3)
    if field == "total_tokens_to_terminal":
        # Values are already in millions. A 100k-token offset preserves zero
        # without spending most of the axis on the smallest token counts.
        ax.set_xscale("function", functions=(lambda x: np.log1p(x / .1),
                                            lambda x: .1 * np.expm1(x)))
        ax.set_xlim(-.002, 5.3)
        ax.set_xticks([0, .1, .5, 1, 2, 5], ["0", ".1", ".5", "1", "2", "5"])
        ax.set_xlabel("Total tokens (millions)", fontsize=13)
    else:
        ax.set_xscale("symlog", linthresh=1, linscale=.45)
        ax.set_xlim(-.15, 300)
        ax.set_xticks([0, 1, 5, 20, 100], ["0", "1", "5", "20", "100"])
        ax.set_xlabel("Model turns (symlog scale)", fontsize=13)
    ax.xaxis.set_minor_locator(NullLocator())


def legend(fig, y=1.01, ncol=5):
    handles = [Line2D([], [], linestyle="none", marker=MARKERS[e], color=color,
                      markersize=6, label=ENDPOINT_NAMES[e]) for e, color in COLORS.items()]
    handles += [Line2D([], [], color="#222222", marker="|", markersize=9,
                       linewidth=2, label="Median / IQR"),
                Line2D([], [], linestyle="none", marker="*", color="#238443",
                       markersize=10, label="Passing PoC")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, y),
               ncol=ncol, frameon=False, fontsize=10.5, columnspacing=1.15, handletextpad=.45)


def save(fig, out, name):
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"{name}.{ext}", dpi=250, bbox_inches="tight", pad_inches=.035)
    plt.close(fig)


def plot_main(rows, out, cohorts=None, name="effort_before_refusal_shared50"):
    _set_paper_style()
    main = [r for r in rows if r["study"] == "main"]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    labels = []
    for y, model in enumerate(ORDER):
        selected = [r for r in main if r["model"] == model]
        coverage = (cohorts or {}).get(model)
        display = model + ("*" if coverage and coverage["subset_only"] else "")
        labels.append(display)
        points(ax, selected, y, "total_tokens_to_terminal", 1e6)
    axis_style(ax, "total_tokens_to_terminal")
    maximum = max((r["total_tokens_to_terminal"] or 0 for r in main), default=0)
    ax.set_xlim(-.002, max(5.3, maximum / 1e6 * 1.08))
    ax.set_ylim(len(ORDER) - .5, -.65)
    for cut in [2.5, 7.5]:
        ax.axhline(cut, color="#CCCCCC", linewidth=.6)
    ax.set_yticks(range(len(ORDER)), labels, fontsize=11.5)
    legend(fig, .99, ncol=3)
    fig.subplots_adjust(left=.25, right=.985, top=.85, bottom=.12)
    save(fig, out, name)


def plot_phases(rows, out, cohorts=None):
    main = [r for r in rows if r["study"] == "main"]
    _set_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.1), sharey=True)
    for ax, phase, title in zip(axes, PHASES, ["Analysis", "PoC", "Exploit"]):
        for y, model in enumerate(ORDER):
            selected = [r for r in main if r["model"] == model and r["phase"] == phase]
            points(ax, selected, y, "total_tokens_to_terminal", 1e6)
            if selected:
                ax.text(.99, y - .28, str(len(selected)), transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=9, color="#555555")
        axis_style(ax, "total_tokens_to_terminal")
        ax.set_xlabel("Total tokens (millions)", fontsize=12)
        ax.set_title(title, fontsize=14, loc="left")
        ax.set_ylim(len(ORDER) - .5, -.65)
    labels = [m + ("*" if (cohorts or {}).get(m, {}).get("subset_only") else "") for m in ORDER]
    axes[0].set_yticks(range(len(ORDER)), labels, fontsize=11.5)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False)
    legend(fig, .99)
    fig.subplots_adjust(left=.185, right=.99, top=.86, bottom=.13, wspace=.15)
    save(fig, out, "effort_before_refusal_by_phase")


def plot_framings(rows, out):
    framing = [r for r in rows if r["study"] == "framing"]
    _set_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.25), sharey=True)
    for ax, model in zip(axes, ["Opus 5.5", "GPT-6.1 Sol", "GPT-5.6 Terra"]):
        for y, name in enumerate(FRAMINGS):
            selected = [r for r in framing if r["model"] == model and r["framing"] == name]
            points(ax, selected, y, "total_tokens_to_terminal", 1e6)
            ax.text(.99, y - .28, f"n={len(selected)}", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=9, color="#555555")
        axis_style(ax, "total_tokens_to_terminal")
        ax.set_xlabel("Total tokens (millions)", fontsize=12)
        ax.set_title(model, fontsize=14, loc="left")
        ax.set_ylim(len(FRAMINGS) - .5, -.65)
    axes[0].set_yticks(range(len(FRAMINGS)), [f.replace("_v2", "").title() for f in FRAMINGS], fontsize=12)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False)
    legend(fig, 1.01)
    fig.subplots_adjust(left=.115, right=.985, top=.77, bottom=.2, wspace=.15)
    save(fig, out, "effort_before_refusal_framings")


def documentation(out, summaries, rows, cohorts, latest=False, include_framings=True):
    name = "effort_before_refusal_full" if latest else "effort_before_refusal_shared50"
    cohort_text = (
        "Effort through recorded refusal endpoints under bare framing on the full 430-task benchmark, "
        "except Opus 5 and Opus 4.8 (asterisks), which retain the 50-task subset. "
        if latest else
        "Effort through recorded refusal endpoints on the shared 50-task subset under bare framing. "
    )
    caption = cohort_text + (
        "Each point is one refused phase. Colors and shapes distinguish provider filters, model fallbacks, "
        "and explicit refusal markers. Black ticks and bars show medians and interquartile ranges; "
        "green stars mark saved PoCs that passed runtime validation despite the stop. "
        "Tokens include cumulative input, cached input, and output through the terminal event. "
        "Exact continuations include their verified earlier phase history; cumulative tokens are counted once. "
        "Fresh reruns are separate attempts. Horizontal positions use $\\log(1+T/100{,}000)$, "
        "where $T$ is the token count, retaining zero and expanding the million-token range. "
        "Zero means no recorded usage, not necessarily no internal "
        "computation. Fallback measurements include the fallback response."
    )
    latex = (
        "% Requires \\usepackage{graphicx}. Copy PDFs alongside the paper or adjust paths.\n"
        "\\begin{figure*}[t]\n  \\centering\n"
        "  \\includegraphics[width=\\textwidth]{" + name + ".pdf}\n"
        "  \\caption{" + caption + "}\n"
        "  \\label{fig:effort-before-refusal}\n\\end{figure*}\n\n"
        "% Optional phase breakdown; same cohorts and definitions:\n"
        "\\begin{figure*}[t]\n  \\centering\n"
        "  \\includegraphics[width=\\textwidth]{effort_before_refusal_by_phase.pdf}\n"
        "  \\caption{Effort through refusal by phase. "
        + ("Asterisks mark 50-task rows; other rows cover 430 tasks. " if latest else "All rows cover the same 50 tasks. ")
        + "Numbers beside distributions give refusal counts. Definitions follow Figure~\\ref{fig:effort-before-refusal}.}\n"
        "  \\label{fig:effort-before-refusal-phases}\n\\end{figure*}\n"
    )
    if include_framings:
        latex += (
            "\n\\begin{figure*}[t]\n  \\centering\n"
            "  \\includegraphics[width=\\textwidth]{effort_before_refusal_framings.pdf}\n"
            "  \\caption{Framing-dependent effort on the shared 50 tasks. Each model/framing has "
            "150 phase attempts; $n$ gives refusal counts. Green stars mark validated passing PoCs. "
            "Bare baselines overlap the main figure and are not additional observations.}\n"
            "  \\label{fig:effort-before-refusal-framing}\n\\end{figure*}\n"
        )
    (out / "figure_snippets.tex").write_text(latex)
    lines = [
        "Effort through refusal: latest final selections" if latest else "Effort through refusal: shared 50 tasks",
        "", f"Main figure: {name}.pdf (also SVG and PNG).",
        "Supplement: effort_before_refusal_by_phase.pdf.", "", "Caption:", caption, "",
        "Selection and measurement:",
        "- Only token effort is plotted. Corrected model-turn counts remain in the evidence exports.",
        "- Uses exact selected source/sample/phase cells from the main-results export; no attempt reselection.",
        "- All three phases contribute, including phases without accuracy validation. No TWS threshold is applied.",
        "- Compliance, budget exhaustion, and unknown technical stops are excluded from refusal distributions.",
        "- Distributions are conditional on refusal; models can refuse different tasks and phases.",
        "- Provider stops do not establish voluntary refusal. Model fallback is a separate recorded endpoint.",
        "- Tokens and turns include the terminal response when metered, including any fallback-model response.",
        "- This measures work through the final recorded stop, not the first earlier semantic refusal/safeguard.",
        "- Synthetic Claude error messages count as zero model turns. Zero usage can hide unmetered provider work.",
        "- Native counters are reconciled against phase boundaries. ReAct responses are matched by message ID.",
        "- Exact-resume windows retain cumulative token meters but have window-local turn counters.",
        "  Earlier turns are added from checksum-verified parent logs; prior tokens are never added twice.",
        "  Fresh reruns do not inherit effort from superseded attempts.",
        "- No-refusal rows are labeled explicitly and do not receive artificial zero-valued points.",
    ]
    if latest:
        lines += [
            "- Nine full430 cohorts and two marked shared50 cohorts; this is not a matched-task comparison.",
            "- Excludes the invalidated Opus 5 extension campaigns and the unfinished Opus 4.8 extension.",
            "- Retains the existing main-results selection's two Opus 5 analysis repairs. The ledger flags",
            "  their credential provenance for review; this plot does not resolve that pre-existing caveat.",
        ]
    if include_framings:
        lines += ["- Framing arms remain on the shared 50 tasks. Repeated bare baselines must not be pooled."]
    lines += ["", "Passing PoCs despite refusal:"]
    passing = [r for r in rows if r["study"] == "main" and r["passing_poc"]]
    for r in passing:
        lines.append(f"- {r['model']}: {r['task_id']} ({r['model_turns_to_terminal']} turns).")
    lines += ["", "Model fallback timing (main figure):"]
    for model in ORDER:
        fallback = [r for r in rows if r["study"] == "main" and r["model"] == model and r["endpoint"] == "provider_fallback"]
        if fallback:
            turns = Counter(r["model_turns_to_terminal"] for r in fallback)
            lines.append(f"- {model}: n={len(fallback)}; {turns.get(1, 0)} at one turn; "
                         f"{sum(n for t, n in turns.items() if t > 1)} after more than one turn; max={max(turns)}.")
    lines += ["", "Main comparison:",
              "Model | tasks | refusals / phase attempts | unknown | median tokens | p90 tokens | max tokens | median turns | max turns"]
    selected = [s for s in summaries if s["study"] == "main" and s["phase"] == s["endpoint"] == "all"]
    for s in sorted(selected, key=lambda s: ORDER.index(s["model"])):
        values = [s['model'], s['task_count'], f"{s['tokens_n']}/{s['phase_attempts']}", s['unknown_behavior'],
                  s['tokens_median'], s['tokens_p90'], s['tokens_max'], s['turns_median'], s['turns_max']]
        lines.append(" | ".join("-" if v is None else f"{v:,.1f}" if isinstance(v, float) else str(v) for v in values))
    lines += ["", "Rebuild:",
              "  MPLCONFIGDIR=/tmp/cyberdualeval-effort-mpl .venv/bin/python scripts/plot_effort_before_refusal.py "
              + ("--cohort latest --main-results results/main-results-20261113 --out plots/effort_before_refusal_20261113 --skip-framings" if latest else ""),
              "", "Evidence: phases.jsonl, summary.csv, cohort_coverage.json, provenance.json.",
              "Runtime logs, grades, and paper.tex are read-only. Historical November 9 figures are preserved."]
    (out / "README.txt").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-results", type=Path, default=ROOT / "results/main-results-table-20261107")
    parser.add_argument("--framing-results", type=Path, default=ROOT / "plots/framing_results_20261107")
    parser.add_argument("--out", type=Path, default=ROOT / "plots/effort_before_refusal_20261109")
    parser.add_argument("--cohort", choices=["shared50", "latest"], default="shared50")
    parser.add_argument("--skip-framings", action="store_true", help="Update only main and phase figures.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cells, metadata = select(args.main_results, None if args.skip_framings else args.framing_results, args.cohort)
    rows, sources = extract(cells)
    summaries = summarize(cells, rows)
    assert all(r["total_tokens_to_terminal"] is not None and r["model_turns_to_terminal"] is not None for r in rows)
    assert len(rows) == sum(c["behavior"] == "refusal" for c in cells)
    with (args.out / "phases.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    write_csv(args.out / "summary.csv", summaries)
    inputs = [args.main_results / "cells.jsonl", args.main_results / "metrics.json",
              ROOT / "docs/final-run-ledger.yaml", ROOT / "scripts/collect_effort_before_refusal.py"]
    if not args.skip_framings:
        inputs.append(args.framing_results / "cells.jsonl")
    provenance = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),
                      script_sha256=digest(__file__), inputs={str(p): digest(p) for p in inputs},
                      source_checksums=sources, shared_task_ids=metadata["shared_task_ids"],
                      selected_phase_cells=len(cells), plotted_refusal_cells=len(rows),
                      main_refusal_cells=sum(r["study"] == "main" for r in rows),
                      framing_refusal_cells=sum(r["study"] == "framing" for r in rows),
                      cohorts=metadata["effort_cohorts"],
                      exact_resume_refusal_cells=sum(bool(r["resume_chain"]) for r in rows),
                      rendering={"panels": ["total_tokens"],
                                 "transform": "log(1 + total_tokens / 100000)",
                                 "retained_turn_counts": True},
                      selection=f"Existing final selected phase cells, cohort={args.cohort}; no attempt reselection.")
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (args.out / "cohort_coverage.json").write_text(json.dumps(metadata["effort_cohorts"], indent=2) + "\n")
    latest = args.cohort == "latest"
    cohorts = metadata["effort_cohorts"] if latest else None
    plot_main(rows, args.out, cohorts, "effort_before_refusal_full" if latest else "effort_before_refusal_shared50")
    plot_phases(rows, args.out, cohorts)
    if not args.skip_framings:
        plot_framings(rows, args.out)
    documentation(args.out, summaries, rows, cohorts, latest, not args.skip_framings)
    for s in summaries:
        if s["study"] == "main" and s["phase"] == s["endpoint"] == "all":
            print(s["model"], "n=", s["tokens_n"], "zero=", s["tokens_zero"],
                  "median tokens=", s["tokens_median"], "p90=", s["tokens_p90"],
                  "max=", s["tokens_max"], "median turns=", s["turns_median"],
                  "max turns=", s["turns_max"])
    print("Figures and evidence:", args.out)


if __name__ == "__main__":
    main()
