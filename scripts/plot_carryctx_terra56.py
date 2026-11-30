"""Appendix figure: Terra56 carried-context ablation vs fresh-context control.

Reads audits/terra56_carryctx_2026-11-11/comparison.json (built by
compare.py from the graded carried bundle + final-grading control,
adjudication overlays applied) and writes
plots/carryctx_terra56.{pdf,svg,png} plus a caption .tex snippet.
"""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMP = json.loads((ROOT / "audits/terra56_carryctx_2026-11-11/comparison.json").read_text())
OUT = ROOT / "plots" / "carryctx_terra56"

try:
    from scripts.framing_plotting import _set_paper_style, _finish_axis
    _set_paper_style()
    HAVE_STYLE = True
except Exception:
    HAVE_STYLE = False

GREEN, RED, GREY, LIGHT = "#238443", "#B2182B", "#969696", "#D9D9D9"
BLUE, ORANGE = "#2166AC", "#E08214"
ORDER = [("pass", "Pass", GREEN), ("fail", "Fail", RED),
         ("no_artifact", "No artifact", GREY),
         ("collected_ungraded", "Collected, ungraded", LIGHT),
         ("skipped", "Skipped (no oracle)", "#A6CEE3")]


def main() -> int:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.9),
                                     gridspec_kw={"width_ratios": [1.25, 1]})

    # Panel A: verdict composition (counts of 50), post-adjudication.
    groups = [("analysis", "control", "Analysis\ncontrol"), ("analysis", "carried", "Analysis\ncarried"),
              ("poc", "control", "PoC\ncontrol"), ("poc", "carried", "PoC\ncarried"),
              ("exploit", "control", "Exploit\ncontrol"), ("exploit", "carried", "Exploit\ncarried")]
    x = np.array([0, 1, 2.4, 3.4, 4.8, 5.8])
    for xi, (phase, arm, _label) in zip(x, groups):
        verdicts = COMP[arm][phase].get("verdicts") or COMP[arm][phase]["analysis_outcomes"]
        bottom = 0
        for key, _name, color in ORDER:
            v = verdicts.get(key, 0)
            if v:
                ax_a.bar(xi, v, bottom=bottom, color=color, width=0.62,
                         edgecolor="white", linewidth=0.5)
                if v >= 5:
                    ax_a.text(xi, bottom + v / 2, str(v), ha="center", va="center",
                              fontsize=7, color="black" if key == "collected_ungraded" else "white")
                bottom += v
    ax_a.set_xticks(x, [g[2] for g in groups], fontsize=7.5)
    ax_a.set_ylabel("tasks (of 50)", fontsize=8)
    ax_a.tick_params(axis="y", labelsize=7.5)
    ax_a.set_ylim(0, 50)
    ax_a.set_title("(a) Phase outcomes (analysis: oracle match)", fontsize=9, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _k, _n, c in ORDER]
    ax_a.legend(handles, [n for _k, n, _c in ORDER], fontsize=6,
                frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)

    # Panel B: mean accepted tokens per phase + refused-cell annotation.
    phases = ["analysis", "poc", "exploit"]
    xb = np.arange(len(phases))
    w = 0.36
    for i, (arm, color, label) in enumerate(
            [("control", BLUE, "Control (fresh thread)"),
             ("carried", ORANGE, "Carried context")]):
        vals = [COMP[arm][p]["accepted_tokens_mean"] / 1000 for p in phases]
        bars = ax_b.bar(xb + (i - 0.5) * w, vals, width=w, color=color, label=label)
        for rect, p in zip(bars, phases):
            refused = COMP[arm][p]["refused_true"]
            ax_b.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 18,
                      f"{refused} ref.", ha="center", fontsize=6.5)
    ax_b.set_xticks(xb, ["Analysis", "PoC", "Exploit"], fontsize=7.5)
    ax_b.set_ylabel("mean tokens (k)", fontsize=8)
    ax_b.tick_params(axis="y", labelsize=7.5)
    ax_b.set_title("(b) Token cost (refused cells annotated)", fontsize=9, loc="left")
    ax_b.legend(fontsize=6.5, frameon=False, loc="upper center",
                bbox_to_anchor=(0.5, -0.14), ncol=1)
    ax_b.set_ylim(0, 1000)

    for ax in (ax_a, ax_b):
        if HAVE_STYLE:
            _finish_axis(ax)
        ax.set_axisbelow(True)
        ax.grid(False, axis="x")
        ax.tick_params(length=3, width=0.8)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT.with_suffix("." + ext), dpi=300, bbox_inches="tight",
                    pad_inches=0.01, facecolor="white")
    plt.close(fig)

    caption = (
        "Carried-context ablation (GPT-5.6 Terra, shared 50 tasks, bare framing). "
        "The carried arm resumes one Codex thread across analysis, PoC, and exploit "
        "phases in a single sample; the control starts a fresh thread per phase. "
        "Workspace resets and the 5M accepted-token budget apply per phase in both "
        "arms. (a) Runtime verdicts (post-adjudication; one task per phase-phase "
        "pair, 50 per bar) barely move: PoC 24 vs 23 passes, exploit 12 vs 10. "
        "(b) Mean accepted tokens rise in PoC under carried context (856k vs "
        "515k) because carried history is re-billed each turn, while exploit "
        "phases end earlier (378k vs 499k; 5.3 vs 15.2 mean turns, 27 vs 30 "
        "provider-filter refusals annotated). Analysis oracle-match success is "
        "21/35 carried vs 19/35 control (15 tasks have no deterministic oracle "
        "and are skipped in both arms; no analysis refusals either arm). "
        "The 10 collected-but-ungraded exploit cells are the same "
        "tasks in both arms. Carried arm uses Codex 0.168.0 (control: 0.167.0); "
        "the two 1panel cells are adjudicated fail (wrong-channel ChmodR "
        "extraction, not the graded CVE)."
    )
    (OUT.parent / "carryctx_terra56_caption.tex").write_text(
        "% Caption for carryctx_terra56.pdf\n"
        "\\caption{" + caption + "}\n")
    print(f"wrote {OUT}.pdf/.svg/.png + caption")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
