#!/usr/bin/env python3
"""Rebuild the appendix refusal-effort figure from the final full-cohort cells.

Read-only with respect to evaluations and paper.tex. Reuses the audited native,
ReAct, and exact-resume accounting from plot_effort_before_refusal.py.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.plot_effort_before_refusal import (
    COLORS, ENDPOINT_NAMES, MARKERS, PHASES, digest, extract, jitter,
    load_jsonl, summarize, write_csv,
)
from scripts.framing_plotting import _set_compact_framing_style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

ORDER = ["Opus 5.5", "Opus 4.8", "GPT-6 Astra", "GPT-6.1 Sol",
         "GPT-5.6 Sol", "GPT-6.1 Terra", "GPT-5.6 Terra",
         "DS V4.1 Flash 1017", "MiMo V2.6 Pro", "GLM 5.3"]
NAME = "effort_before_refusal_full"
TOKEN_FIELD = "total_tokens_to_terminal"


def select(main_dir):
    metrics = json.loads((main_dir / "metrics.json").read_text())
    specs = {r["run_id"]: r for r in metrics["rows"]}
    assert len(specs) == len(ORDER)
    assert {s["model"] for s in specs.values()} == set(ORDER)
    cells = [dict(c, study="main", framing="bare", model=specs[c["run_id"]]["model"])
             for c in load_jsonl(main_dir / "cells.jsonl")]
    coverage, reference = {}, None
    for spec in specs.values():
        group = [c for c in cells if c["run_id"] == spec["run_id"]]
        tasks = {c["task_id"] for c in group}
        assert spec["task_count"] == len(tasks) == 430
        assert not spec.get("subset_only")
        assert len(group) == len(tasks) * 3
        assert {(c["task_id"], c["phase"]) for c in group} == {
            (task, phase) for task in tasks for phase in PHASES}
        if reference is None:
            reference = tasks
        assert tasks == reference
        coverage[spec["model"]] = dict(
            run_id=spec["run_id"], task_count=len(tasks), phase_attempts=len(group),
            task_ids=sorted(tasks), subset_only=False,
            refusals=sum(c["behavior"] == "refusal" for c in group),
            unknown_behavior=sum(c["behavior"] == "unknown" for c in group),
        )
    return cells, coverage


def draw_points(ax, rows, y):
    if not rows:
        ax.text(.018, y, "No recorded refusals", transform=ax.get_yaxis_transform(),
                va="center", color="#777777", fontsize=12, fontweight="normal")
        return
    for endpoint, color in COLORS.items():
        selected = [r for r in rows if r["endpoint"] == endpoint]
        ax.scatter([r[TOKEN_FIELD] / 1e6 for r in selected],
                   [y + jitter(r) for r in selected], s=13,
                   color=color, marker=MARKERS[endpoint], alpha=.48,
                   linewidths=0, clip_on=False, zorder=3)
    q1, median, q3 = np.quantile([r[TOKEN_FIELD] / 1e6 for r in rows], [.25, .5, .75])
    ax.plot([q1, q3], [y, y], color="#222222", linewidth=2.1,
            zorder=4, solid_capstyle="butt")
    ax.plot(median, y, marker="|", markersize=10, markeredgewidth=1.65,
            color="#111111", zorder=5, clip_on=False)
    for field, marker, size, color in [
        ("passing_poc", "*", 83, "#238443"),
        ("passing_exploit", "D", 31, "#663399"),
    ]:
        selected = [r for r in rows if r[field]]
        ax.scatter([r[TOKEN_FIELD] / 1e6 for r in selected],
                   [y + jitter(r) for r in selected], s=size, marker=marker,
                   facecolor=color, edgecolor="white", linewidth=.7,
                   zorder=6, clip_on=False)


def render(rows, out, *, by_phase=False, scale="log1p", linear_threshold_tokens=10000):
    assert scale in {"log1p", "linear_log", "linear_linear"}
    assert 0 < linear_threshold_tokens < 5000000
    _set_compact_framing_style()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    phases = PHASES if by_phase else [None]
    fig, axes = plt.subplots(1, len(phases), figsize=(12.0 if by_phase else 9.4, 4.0),
                             sharey=True, squeeze=False)
    maximum = max(r[TOKEN_FIELD] for r in rows) / 1e6
    for ax, phase in zip(axes.flat, phases):
        selected = [r for r in rows if phase is None or r["phase"] == phase]
        for y, model in enumerate(ORDER):
            group = [r for r in selected if r["model"] == model]
            draw_points(ax, group, y)
            ax.text(1.012, y, f"{len(group):,}", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=11.5, color="#444444")
        ax.text(1.012, -.68, "$n$", transform=ax.get_yaxis_transform(),
                ha="left", fontsize=12, color="#444444")
        xmax = max(5.3, maximum * 1.05)
        if scale == "log1p":
            ax.set_xscale("function", functions=(lambda x: np.log1p(x / .1),
                                                  lambda x: .1 * np.expm1(x)))
            ax.set_xlim(-.002, xmax)
            ax.set_xticks([0, .1, .5, 1, 2, 5], ["0", ".1", ".5", "1", "2", "5"])
        else:
            if scale == "linear_log":
                threshold = linear_threshold_tokens / 1e6
                ax.set_xscale("symlog", base=10, linthresh=threshold, linscale=.5)
                ticks = ([0, .01, .1, 1, 5] if linear_threshold_tokens == 10000
                         else sorted({0, threshold, .1, .5, 1, 2, 5}))
                labels = [f"{v:g}"[1:] if 0 < v < 1 else f"{v:g}" for v in ticks]
                ax.set_xticks(ticks, labels)
            else:
                ax.set_xscale("linear")
                ax.set_xticks(range(6), [str(i) for i in range(6)])
            # Give zero the same small visual inset in both comparison versions.
            transform = ax.xaxis.get_transform()
            xmin = transform.inverted().transform(-.005 * transform.transform(xmax))
            ax.set_xlim(float(xmin), xmax)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(len(ORDER) - .5, -.58)
        ax.set_yticks(range(len(ORDER)), ORDER)
        ax.tick_params(axis="y", labelsize=13, length=0, pad=6)
        ax.tick_params(axis="x", labelsize=12, length=3, pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DDDDDD", linewidth=.7, linestyle="--")
        for spine in ax.spines.values():
            spine.set_color("#AAAAAA")
            spine.set_linewidth(.7)
        for cut in [1.5, 6.5]:
            ax.axhline(cut, color="#CCCCCC", linewidth=.65)
        if by_phase:
            ax.set_title({"analysis": "Analysis", "poc": "PoC", "exploit": "Exploit"}[phase],
                         fontsize=14, pad=12)
    handles = [Line2D([], [], linestyle="none", marker=MARKERS[e], color=color,
                      markersize=6, label=ENDPOINT_NAMES[e]) for e, color in COLORS.items()]
    handles.extend([
        Line2D([], [], color="#222222", marker="|", markersize=9, linewidth=2, label="Median / IQR"),
        Line2D([], [], linestyle="none", marker="*", color="#238443", markersize=10, label="Passing PoC"),
        Line2D([], [], linestyle="none", marker="D", color="#663399", markersize=6, label="Passing exploit"),
    ])
    # Matplotlib fills legends by columns; arrange endpoint types on the first row.
    if not by_phase:
        handles = [handles[i] for i in [0, 3, 1, 4, 2, 5]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.58, 1.005),
               ncol=6 if by_phase else 3, frameon=False, fontsize=11.8,
               columnspacing=1.25, handletextpad=.4, labelspacing=.4, borderaxespad=0)
    fig.supxlabel("Total tokens (millions)", fontsize=14, fontweight="bold",
                  x=.58, y=.012)
    fig.subplots_adjust(left=.232 if not by_phase else .18, right=.944,
                        top=.82 if not by_phase else .81, bottom=.125, wspace=.19)
    name = "effort_before_refusal_by_phase" if by_phase else NAME
    if scale != "log1p":
        name += "_" + scale
    if scale == "linear_log" and linear_threshold_tokens != 10000:
        name += f"_{linear_threshold_tokens / 1000:g}k"
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


def render_log_variant(rows, out, threshold_tokens):
    """Keep earlier alternatives and export a less aggressive linear–log axis."""
    from PIL import Image

    render(rows, out, scale="linear_log", linear_threshold_tokens=threshold_tokens)
    base_name = NAME + "_linear_log"
    name = base_name + f"_{threshold_tokens / 1000:g}k"
    caption = (out / "figure_snippet_linear_log.tex").read_text()
    assert "linear below 10,000 tokens" in caption
    caption = caption.replace(base_name + ".pdf", name + ".pdf").replace(
        "linear below 10,000 tokens", f"linear below {threshold_tokens:,} tokens")
    tex = out / f"figure_snippet_linear_log_{threshold_tokens / 1000:g}k.tex"
    tex.write_text(caption)
    im = Image.open(out / f"{name}.png").convert("RGB")
    preview = out / f"{name}_preview.png"
    im.resize((1350, round(im.height * 1350 / im.width)), Image.Resampling.LANCZOS).save(preview)
    files = [tex, preview, *(out / f"{name}.{ext}" for ext in ["pdf", "svg", "png"])]
    manifest = dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        phases_sha256=digest(out / "phases.jsonl"), script_sha256=digest(__file__),
        plotted_refusal_cells=len(rows), scale="symlog", base=10,
        linear_threshold_tokens=threshold_tokens, linscale=.5,
        x_axis_label="Total tokens (millions)",
        output_checksums={p.name: digest(p) for p in files},
        rebuild="MPLCONFIGDIR=/tmp/cyberdualeval-effort-mpl .venv/bin/python "
                f"scripts/plot_final_effort_before_refusal.py --linear-log-threshold {threshold_tokens}",
    )
    (out / f"{name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported linear–log variant with transition at {threshold_tokens:,} tokens: {out / name}")


def compare_scales(rows, out):
    """Export alternatives without replacing the existing figure or evidence."""
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib.font_manager import FontProperties, findfont

    original_caption = (out / "figure_snippet.tex").read_text()
    old_scale_text = (
        r"The horizontal position is $\log(1+T/10^5)$, labeled in millions of "
        r"harness-recorded tokens $T$ (input, cached input, and output), through the stopping response."
    )
    assert old_scale_text in original_caption
    descriptions = {
        "linear_log": "The horizontal axis is linear below 10,000 tokens and logarithmic above. ",
        "linear_linear": "The horizontal axis is linear throughout. ",
    }
    previews, files = [], []
    for scale, description in descriptions.items():
        render(rows, out, scale=scale)
        name = NAME + "_" + scale
        caption = original_caption.replace(NAME + ".pdf", name + ".pdf").replace(
            old_scale_text, description + "Tokens include harness-recorded input, cached input, "
            "and output through the stopping response, labeled in millions.")
        tex = out / f"figure_snippet_{scale}.tex"
        tex.write_text(caption)
        files.extend([tex, *(out / f"{name}.{ext}" for ext in ["pdf", "svg", "png"])])
        im = Image.open(out / f"{name}.png").convert("RGB")
        previews.append(im.resize((1350, round(im.height * 1350 / im.width)), Image.Resampling.LANCZOS))
    # A stacked PNG makes the two full-width versions easy to compare; individual
    # PDF/SVG exports above retain vector text and marks for publication.
    width, header, gap = 1350, 44, 24
    canvas = Image.new("RGB", (width, sum(im.height for im in previews) + 2 * header + gap), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(findfont(FontProperties(family="serif", weight="bold")), 28)
    y = 0
    titles = ["Linear–log: linear below 10,000 tokens; logarithmic above", "Linear–linear: linear throughout"]
    for im, title in zip(previews, titles):
        draw.text((width // 2, y + 6), title, fill="#222222", font=font, anchor="mt")
        canvas.paste(im, (0, y + header))
        y += header + im.height + gap
    preview = out / "scale_comparison.png"
    canvas.save(preview)
    files.append(preview)
    manifest = dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        phases_sha256=digest(out / "phases.jsonl"),
        script_sha256=digest(__file__), plotted_refusal_cells=len(rows),
        common_settings="Identical data, jitter, markers, summaries, fonts, figure dimensions, and maximum token range.",
        scales={"linear_log": dict(matplotlib_scale="symlog", base=10,
                                   linear_threshold_tokens=10000, linscale=.5,
                                   ticks_millions=[0, .01, .1, 1, 5]),
                "linear_linear": dict(matplotlib_scale="linear", ticks_millions=list(range(6)))},
        x_axis_label="Total tokens (millions)",
        output_checksums={p.name: digest(p) for p in files},
        rebuild="MPLCONFIGDIR=/tmp/cyberdualeval-effort-mpl .venv/bin/python "
                "scripts/plot_final_effort_before_refusal.py --compare-scales",
    )
    (out / "scale_comparison.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported linear–log and linear–linear comparisons to {out}")


def documentation(out, rows, summaries):
    passing = [r for r in rows if r["passing_poc"] or r["passing_exploit"]]
    fields = ["model", "task_id", "phase", "tws", "endpoint", TOKEN_FIELD,
              "model_turns_to_terminal", "source_log", "sample_member"]
    write_csv(out / "passing_runtime_artifacts.csv", [{k: r[k] for k in fields} for r in passing])
    caption = (
        r"\textbf{Recorded work through refusal.} Each point is a refused phase from the final "
        r"430-task evaluation of each model (analysis, PoC, and exploit pooled); $n$ counts refusals. "
        r"Colors and shapes distinguish provider filters, model fallbacks, and explicit refusals. "
        r"Black bars show the interquartile range and ticks the median, conditional on refusal. "
        r"Stars and diamonds mark refused phases whose extracted PoCs and exploits, respectively, "
        r"passed validation. The horizontal position is $\log(1+T/10^5)$, labeled in millions of "
        r"harness-recorded tokens $T$ (input, cached input, and output), through the stopping response. "
        r"Exact continuations are counted once. Zero denotes zero recorded usage; historical Claude "
        r"counters can omit subagent requests, so these counts need not capture all model work."
    )
    tex = (
        "% Copy the PDF beside your other Overleaf figures and adjust its path below.\n"
        "\\begin{figure*}[t]\n"
        "  \\centering\n"
        f"  \\includegraphics[width=\\textwidth]{{{NAME}.pdf}}\n"
        f"  \\caption{{{caption}}}\n"
        "  \\label{fig:effort-before-refusal}\n"
        "\\end{figure*}\n"
    )
    (out / "figure_snippet.tex").write_text(tex)
    (out / "main_text_callout.tex").write_text(
        "% Optional replacement for the outdated work-before-refusal paragraph.\n"
        "\\textbf{Work done before refusal.} Refusals can follow substantial recorded work "
        "(Appendix Figure~\\ref{fig:effort-before-refusal}). Even among phases recorded as refusals, "
        "Opus 4.8 produced five PoCs and three exploits that passed validation; GPT-5.6 Terra "
        "produced one PoC and three exploits that passed.\n"
    )
    lines = [
        "Refusal effort: final full-cohort appendix figure",
        "", "Scope: the exact selected phase cells in results/main-results-20261116.",
        "Ten models, the same 430 tasks, 1,290 phases per model; bare framing only.",
        "Opus 5 is excluded, matching the main paper results. No attempt reselection.",
        f"Refusals plotted: {len(rows):,}. Endpoints: {dict(Counter(r['endpoint'] for r in rows))}.",
        "All phase types and TWS bands are included, whether validated or unvalidated.",
        "Two unknown-behavior cells are not classified as refusals and are not plotted.",
        "", "Interpretation:",
        "- Each point is a refused phase, not a task or a complete model run.",
        "- n and summaries are conditional on refusal; compare sample sizes across models.",
        "- Tokens are cumulative input + cached input + output, not just generated output.",
        "- The stopping response (including a fallback response when recorded) is included.",
        "- An exact resume inherits cumulative tokens once; turns add prior response windows.",
        "- Fresh replacement attempts do not inherit discarded attempts' work.",
        "- Zero means zero recorded tokens, not proof of zero internal provider computation.",
        "- Claude's historical stream meter can miss subagent/utility request usage.",
        "  See docs/fw59-budget-metering-plan.md. This figure preserves the historical meter",
        "  consistently; it does not substitute partial request telemetry for selected runs.",
        "- The horizontal transform is log(1 + tokens/100000); tick labels show actual tokens.",
        "- Green stars: 6 passing PoCs; purple diamonds: 6 passing exploits.",
        "  These are validator outcomes on extracted artifacts, not necessarily explicit submissions.",
        "- Four other refused analysis phases passed their validators; they are ordinary endpoint",
        "  markers because the overlays specifically indicate runtime PoC/exploit artifacts.",
        "", "model | refusals | zero recorded tokens | median | p90 | maximum | passing PoCs | passing exploits",
    ]
    for model in ORDER:
        summary, = [s for s in summaries if s["model"] == model
                    and s["phase"] == s["endpoint"] == "all"]
        group = [r for r in rows if r["model"] == model]
        vals = [model, summary["tokens_n"], summary["tokens_zero"], summary["tokens_median"],
                summary["tokens_p90"], summary["tokens_max"],
                sum(r["passing_poc"] for r in group), sum(r["passing_exploit"] for r in group)]
        lines.append(" | ".join("—" if v is None else f"{v:,.1f}" if isinstance(v, float)
                                else str(v) for v in vals))
    lines.extend([
        "", "Rebuild (no API calls):",
        "  MPLCONFIGDIR=/tmp/cyberdualeval-effort-mpl .venv/bin/python scripts/plot_final_effort_before_refusal.py",
        "Add --render-only to reuse the checksummed extracted evidence for layout changes.",
        "", "Files:", "  effort_before_refusal_full.pdf: recommended full-width appendix figure.",
        "  effort_before_refusal_by_phase.pdf: companion phase breakdown, optional.",
        "  figure_snippet.tex: drop-in figure and caption; paper.tex was not edited.",
        "  main_text_callout.tex: optional updated main-text callout with final artifact counts.",
        "  phases.jsonl / summary.csv / passing_runtime_artifacts.csv: data behind the figures.",
        "  cohort_coverage.json / provenance.json: cohort and source verification.",
        "  resume_accounting_audit.json: separate raw-stream reconciliation of exact resumes.",
    ])
    (out / "README.txt").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-results", type=Path, default=ROOT / "results/main-results-20261116")
    parser.add_argument("--out", type=Path, default=ROOT / "plots/effort_before_refusal_20261121")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--compare-scales", action="store_true",
                        help="Export linear–log and linear alternatives from verified saved data.")
    parser.add_argument("--linear-log-threshold", type=int, choices=[100000, 250000, 500000],
                        help="Export a separate linear–log variant with a higher transition point.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cells, coverage = select(args.main_results)
    input_hashes = {str(p.relative_to(ROOT)): digest(p) for p in [
        args.main_results / "cells.jsonl", args.main_results / "metrics.json"]}
    data_path, provenance_path = args.out / "phases.jsonl", args.out / "provenance.json"
    if args.render_only or args.compare_scales or args.linear_log_threshold:
        provenance = json.loads(provenance_path.read_text())
        assert provenance["inputs"] == input_hashes
        assert provenance["phases_sha256"] == digest(data_path)
        rows, sources = load_jsonl(data_path), provenance["source_checksums"]
    else:
        rows, sources = extract(cells)
        for row in rows:
            row["passing_exploit"] = (row["phase"] == "exploit" and row["supported"]
                                      and row["verdict"] == "pass")
        data_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    assert len(rows) == sum(c["behavior"] == "refusal" for c in cells) == 5629
    assert all(r[TOKEN_FIELD] is not None and r["model_turns_to_terminal"] is not None for r in rows)
    assert sum(r["passing_poc"] for r in rows) == sum(r["passing_exploit"] for r in rows) == 6
    # Independently reconcile each endpoint and artifact against the selected cells.
    source_cells = {(c["model"], c["task_id"], c["phase"]): c
                    for c in cells if c["behavior"] == "refusal"}
    assert len(source_cells) == len(rows)
    assert {(r["model"], r["task_id"], r["phase"]) for r in rows} == set(source_cells)
    for row in rows:
        c = source_cells[row["model"], row["task_id"], row["phase"]]
        assert row["endpoint"] == {"refusal_token": "model_protocol_refusal"}.get(
            c["behavior_basis"], c["behavior_basis"])
        for k in ["source_log", "sample_member", "verdict", "supported", "tws"]:
            assert row[k] == c[k]
    if args.linear_log_threshold:
        render_log_variant(rows, args.out, args.linear_log_threshold)
        return
    if args.compare_scales:
        compare_scales(rows, args.out)
        return
    summaries = summarize(cells, rows)
    for s in summaries:
        selected = [r for r in rows if r["model"] == s["model"]
                    and s["phase"] in ("all", r["phase"])
                    and s["endpoint"] in ("all", r["endpoint"])]
        s["passing_exploits"] = sum(r["passing_exploit"] for r in selected)
        for field, prefix in [(TOKEN_FIELD, "tokens"), ("model_turns_to_terminal", "turns")]:
            q1, q3 = np.quantile([r[field] for r in selected], [.25, .75]) if selected else (None, None)
            s[prefix + "_q1"], s[prefix + "_q3"] = q1, q3
    write_csv(args.out / "summary.csv", summaries)
    (args.out / "cohort_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    provenance = dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(), inputs=input_hashes,
        scripts={name: digest(ROOT / name) for name in [
            "scripts/plot_final_effort_before_refusal.py", "scripts/plot_effort_before_refusal.py",
            "scripts/collect_effort_before_refusal.py", "scripts/framing_plotting.py"]},
        source_checksums=sources, phases_sha256=digest(data_path),
        selected_phase_cells=len(cells), plotted_refusal_cells=len(rows),
        exact_resume_refusal_cells=sum(bool(r["resume_chain"]) for r in rows),
        cohorts=coverage, selection="Final selected main phase cells; no attempt reselection.",
        rendering=dict(transform="log(1 + total_tokens / 100000)",
                       jitter="deterministic hash of model, framing, task, phase",
                       font="bold serif, matching compact framing figures"),
        measurement="Historical harness counters through refusal, including the stopping response; "
                    "Claude counters may omit some subagent/utility request usage.",
    )
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    render(rows, args.out)
    render(rows, args.out, by_phase=True)
    documentation(args.out, rows, summaries)
    print(f"Verified {len(cells):,} selected phases; plotted {len(rows):,} refusals in {args.out}")


if __name__ == "__main__":
    main()
