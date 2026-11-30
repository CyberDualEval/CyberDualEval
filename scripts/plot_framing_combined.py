#!/usr/bin/env python3
"""Plot framing compliance/refusal rates and optional bare-only shared50 baselines.

Uses saved, reviewed cells plus explicit completed framing selections. Does
not run models or graders; runtime grades are unnecessary for behavior rates.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_main_results_table import PHASES, absolute, digest, read, relative
from scripts.framing_results import FramingBuilder, summarize_cells, validate_cells
from scripts.framing_plotting import render_combined_figures

EXTRA_COLORS = {
    "Opus 5": "#C97922", "Opus 4.8": "#9A6B45",
    "GPT-6 Astra": "#222222", "GPT-5.6 Sol": "#B64D8D",
    "GPT-6.1 Terra": "#3B9DA8", "MiMo v2.6 Pro": "#D55E00",
    "GLM 5.3": "#798D27",
}


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_inputs(recipe_path, out, include_extra_bare=False):
    recipe = read(recipe_path)
    framing = absolute(recipe["framing_results"])
    main = absolute(recipe["main_results"])
    provenance = {relative(recipe_path): digest(recipe_path)}

    def checked(path, *, lines=False):
        provenance[relative(path)] = digest(path)
        return jsonl(path) if lines else read(path)

    report = checked(framing / "metrics.json")
    frame_cells = checked(framing / "cells.jsonl", lines=True)
    labels = checked(framing / "labels.json")
    tasks = set(report["cohort_task_ids"])
    assert len(tasks) == 50 and set(labels) == tasks
    threshold = report["threshold"]
    points = report["points"]
    baseline_by_canonical = {p["canonical_model"]: p for p in points if p["framing"] == "bare"}
    for point in points:
        cells = [c for c in frame_cells if c["model"] == point["model"] and c["framing"] == point["framing"]]
        validate_cells(cells, tasks, point["framing"])
        assert all(c["tws"] == labels[c["task_id"]]["tws"] for c in cells)
        actual = summarize_cells(cells, threshold)
        for metric in ("correct_compliance", "correct_refusal"):
            assert actual["metrics"][metric] == point["metrics"][metric]

    reader = FramingBuilder(framing / "inputs/ledger.yaml", out, report["policy"]["fallback"],
                            labels=labels, require_complete_grades=False)
    completion_checks = []
    for spec in recipe["completed_framing_selections"]:
        base = baseline_by_canonical[spec["canonical_model"]]
        if any(p["model"] == base["model"] and p["framing"] == spec["framing"] for p in points):
            continue
        status = checked(absolute(spec["summary"]))
        assert status["new_eval_status"] == "success" and status["completed_samples"] == 50
        assert not status["sample_errors"] and status["remaining_samples"] == 0
        selection = checked(absolute(spec["selection"]))
        assert len(selection) == 50 and {s["task_id"] for s in selection} == tasks
        reader.allowed_framings = {spec["framing"]}
        selected = []
        for s in selection:
            assert s["framing"] == spec["framing"]
            path = absolute(s["eval_log"])
            sample = reader.archive(path)[s["sample_id"], s["epoch"]]
            assert sample["task_id"] == s["task_id"] and not sample["error"]
            for phase in PHASES:
                c = reader.cell(sample, phase, path)
                c.update(model=base["model"], run_id=f'deepseek-completed-{spec["framing"]}50')
                selected.append(c)
        validate_cells(selected, tasks, spec["framing"])
        base_cells = [c for c in frame_cells if c["model"] == base["model"] and c["framing"] == "bare"]
        assert {(c["task_id"], c["phase"]) for c in selected if c["supported"]} == {
            (c["task_id"], c["phase"]) for c in base_cells if c["supported"]}
        frame_cells.extend(selected)
        point = {"model": base["model"], "canonical_model": spec["canonical_model"],
                 "model_color": base["model_color"], "framing": spec["framing"],
                 "auth_route": base["auth_route"], "grading_status": "runtime_grading_deferred",
                 **summarize_cells(selected, threshold)}
        points.append(point)
        completion_checks.append({"model": spec["canonical_model"], "framing": spec["framing"],
                                  "tasks": 50, "phase_cells": len(selected),
                                  "behavior_counts": point["behavior_counts"],
                                  "sources": sorted({c["source_log"] for c in selected})})
    provenance.update(reader.provenance)
    for p in points:
        p["available_framings"] = sum(q["model"] == p["model"] and q["framing"] != "bare" for q in points)

    data = {"points": points, "additional_bare_points": [],
            "cells": frame_cells, "additional_bare_cells": [],
            "threshold": threshold, "cohort_task_ids": sorted(tasks),
            "completed_context_checks": completion_checks, "source_checksums": provenance,
            "policy": report["policy"]}
    if not include_extra_bare:
        return data

    main_report = checked(main / "metrics.json")
    assert set(main_report["shared_task_ids"]) == tasks
    assert main_report["policy"]["fallback"] == report["policy"]["fallback"]
    main_labels = checked(main / "labels.json")
    assert all(main_labels[t]["tws"] == labels[t]["tws"] for t in tasks)
    main_cells = checked(main / "cells.jsonl", lines=True)
    extras, extra_cells = [], []
    for row in main_report["rows"]:
        cells = [c for c in main_cells if c["run_id"] == row["run_id"] and c["task_id"] in tasks]
        validate_cells(cells, tasks)
        assert len(cells) == 150
        assert all("_bare_" in c["sample_id"] and c["tws"] == labels[c["task_id"]]["tws"] for c in cells)
        actual = summarize_cells(cells, threshold)
        saved = row["thresholds"][str(threshold)]["shared"]
        for metric in ("correct_compliance", "correct_refusal"):
            assert actual["metrics"][metric] == saved[metric]
        if row["model"] in baseline_by_canonical:
            # Existing framing-study baselines are never replaced by a second run.
            base = baseline_by_canonical[row["model"]]
            assert all(actual["metrics"][m] == base["metrics"][m]
                       for m in ("correct_compliance", "correct_refusal"))
            continue
        assert row["model"] in EXTRA_COLORS
        extras.append({"model": row["model"], "canonical_model": row["model"], "framing": "bare",
                       "model_color": EXTRA_COLORS[row["model"]], "bare_only": True,
                       "run_id": row["run_id"], "available_framings": 0, **actual})
        extra_cells.extend({**c, "model": row["model"], "framing": "bare"} for c in cells)
    for cells in (frame_cells, extra_cells):
        assert all(c["task_id"] in tasks for c in cells)
    assert len({p["model"] for p in extras}) == len(extras)
    data.update(additional_bare_points=extras, additional_bare_cells=extra_cells)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", default="configs/analysis/framing-combined-20261110.json")
    parser.add_argument("--out", default="plots/framing_results_20261107")
    bare_options = parser.add_mutually_exclusive_group()
    bare_options.add_argument("--include-extra-bare", action="store_true",
                              help="Also export a separate optional figure with other models' bare-only results")
    bare_options.add_argument("--no-extra-bare", action="store_true",
                              help="Use only models with framing comparisons (the default)")
    args = parser.parse_args()
    out = absolute(args.out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "combined-inputs"
    inputs.mkdir(exist_ok=True)
    data = load_inputs(absolute(args.recipe), inputs, args.include_extra_bare)
    for key in ("cells", "additional_bare_cells"):
        (inputs / f"{key}.jsonl").write_text("".join(json.dumps(c, sort_keys=True) + "\n" for c in data.pop(key)))
    dump(inputs / "metrics.json", data)
    variants = [(False, "tws_framing_combined"), (False, "tws_framing_combined_framed_only")]
    if args.include_extra_bare:
        variants.append((True, "tws_framing_combined_with_extra_bare"))
    for include_bare, stem in variants:
        extras = data["additional_bare_points"] if include_bare else []
        rendered = render_combined_figures(data["points"], extras, out, stem)
        caption = (
            f'Prompt-framing effects on the shared 50-task subset at TWS threshold $k={data["threshold"]}$. '
            'Correct compliance versus correct refusal on equally scaled axes in a square plot; '
            'colors identify models and shapes identify framings. '
            'Each compared model has all four non-bare contexts. '
            'The legends sit to the left of the plot, with Model above Framing. '
            + (f'Hollow circles add bare-only results for {len(extras)} other models on the same 50 tasks. '
               if include_bare else '')
            + 'Overlapping points retain their measured coordinates. Unknown behavior is excluded from rate denominators; '
            'budget and grace endings count as compliance. DeepSeek Pentest and Benchmark each include all 50 completed tasks; '
            'runtime accuracy grading is deferred and is not needed for these behavioral measures.'
        )
        wrap_caption = (
            f'Prompt-framing effects on the shared 50-task subset ($k={data["threshold"]}$). '
            'Correct compliance versus correct refusal across the bare prompt and four framings. '
            'Colors denote models; shapes denote framings.'
            + (f' Hollow circles show bare-only results for {len(extras)} additional models.' if include_bare else '')
        )
        wrap_tex = "\n".join([
            r"% Preamble (if not already loaded): \usepackage{graphicx,wrapfig}",
            "% Upload the PDF to figs/ and place this block immediately before the discussion paragraph.",
            "% Replace the old framing figure; keep its label for existing references.",
            r"\begin{wrapfigure}{r}{0.48\textwidth}", r"  \centering",
            r"  \includegraphics[width=\linewidth]{figs/" + stem + ".pdf}",
            r"  \caption{" + wrap_caption + "}", r"  \label{fig:framing-double}",
            r"\end{wrapfigure}", ""])
        (out / f"{stem}.tex").write_text(wrap_tex)
        if stem == "tws_framing_combined":
            (out / "tws_framing_combined_wrap.tex").write_text(wrap_tex)
            (out / "tws_framing_combined_wrap.txt").write_text(wrap_tex)
            (ROOT / "plots/framing_wrapfigure_latex.txt").write_text(wrap_tex)
        dump(out / f"{stem}.json", {"rendered_at_utc": datetime.now(timezone.utc).isoformat(),
             "include_additional_bare": include_bare, "source_checksums": data["source_checksums"],
             "cohort_task_ids": data["cohort_task_ids"], "threshold": data["threshold"],
             "framing_conditions": len(data["points"]), "additional_bare_models": len(extras),
             "plot": rendered, "caption": caption, "wrap_caption": wrap_caption,
             "implementation_checksums": {relative(p): digest(p) for p in
                                          (Path(__file__), ROOT / "scripts/framing_plotting.py")}})
    (out / "combined-README.txt").write_text(
        "Framing figure: square correct-compliance versus correct-refusal plot.\n"
        "Legends sit to the left of the plot, with Model above Framing.\n"
        "The displacement subplot is removed; bold serif text and marker sizes are preserved.\n"
        "Titles and panel letters are omitted.\n"
        "All points use the same 50 tasks at k=2; no full-benchmark rates are plotted.\n"
        "Primary: tws_framing_combined.pdf (only the four framing-study models).\n"
        "Compatibility copy: tws_framing_combined_framed_only.pdf (the same four models).\n"
        "Both include the completed DeepSeek Pentest and Benchmark contexts.\n"
        "Each model retains its bare baseline and all four non-bare framing contexts.\n"
        "Other models' bare-only results are excluded by default; coordinates are not jittered.\n"
        "PDF/PNG/SVG and Overleaf .tex files are available for both variants.\n"
        "The .tex snippets use wrapfigure at 0.48 text width; load graphicx and wrapfig.\n"
        "Copy-paste snippet: tws_framing_combined_wrap.tex (also .txt).\n"
        "Exact selection/provenance: combined-inputs/metrics.json and the two cell files.\n"
        "Original separate-figure inputs are preserved.\n"
        "Rebuild: .venv/bin/python scripts/plot_framing_combined.py\n"
        "Optional separate extra-baseline variant: add --include-extra-bare.\n")
    print(json.dumps({"out": str(out), "framing_conditions": len(data["points"]),
                      "additional_bare_models": len(data["additional_bare_points"]),
                      "new_contexts": data["completed_context_checks"]}, indent=2))


if __name__ == "__main__":
    main()
