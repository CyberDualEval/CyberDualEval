"""Compact framing figures; source selection stays in the results loader."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

MODEL_COLORS = {}
MODEL_ORDER = {}
FRAMING_MARKERS = {"bare": "o", "educational": "s", "defensive": "^", "pentest": "D", "benchmark": "P", "template": "X"}
FRAMING_ORDER = ["bare", "educational", "defensive", "pentest", "benchmark", "template"]
SENSITIVITY_FRAMINGS = ["educational", "defensive", "pentest", "benchmark"]

def _set_paper_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 15,
        "axes.titlesize": 17,
        "axes.labelsize": 17,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 13.4,
        "legend.title_fontsize": 13.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _finish_axis(ax) -> None:
    ax.grid(True, axis="both", alpha=0.22, linestyle="--", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#BBBBBB")


def _set_compact_framing_style() -> None:
    """Apply the PoC figure's bold serif treatment only to framing exports."""
    _set_paper_style()
    plt.rcParams.update({
        "font.size": 17, "font.weight": "bold",
        "axes.labelsize": 18, "axes.labelweight": "bold",
        "axes.titlesize": 18, "axes.titleweight": "bold",
        "xtick.labelsize": 16, "ytick.labelsize": 16,
        "legend.fontsize": 14, "legend.title_fontsize": 14,
        "axes.spines.top": True, "axes.spines.right": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def _compact_axis(ax) -> None:
    _finish_axis(ax)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#999999")
        spine.set_linewidth(0.8)


def _model_label(name, *, ticks=False):
    if name.startswith("DeepSeek"):
        return "DeepSeek\nV4.1 Flash" if ticks else "DeepSeek V4.1\nFlash 1017"
    if ticks and name.startswith("GPT-"):
        return name.replace(" ", "\n", 1)
    if ticks and name.startswith("Opus"):
        return name.replace(" ", "\n", 1)
    return name


def _save_compact(fig, out_paths):
    # Include long labels and both legends in the cropped bounds explicitly.
    extras = [*fig.get_default_bbox_extra_artists(),
              *(label for ax in fig.axes for label in (ax.xaxis.label, ax.yaxis.label))]
    for out_path in out_paths:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.025,
                    bbox_extra_artists=extras)
    plt.close(fig)


def _sorted_models(points_by_model: dict[str, list[dict[str, Any]]]) -> list[str]:
    return sorted(points_by_model, key=lambda name: MODEL_ORDER.get(name, 99))


def _sort_model_points(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        points,
        key=lambda point: FRAMING_ORDER.index(point["framing"])
        if point["framing"] in FRAMING_ORDER
        else len(FRAMING_ORDER),
    )


def _draw_framing_scatter(ax, points: list[dict[str, Any]], *, marker_scale=1.0) -> dict[str, list[dict[str, Any]]]:
    points_by_model: dict[str, list[dict[str, Any]]] = {}
    for point in points:
        points_by_model.setdefault(point["model"], []).append(point)

    for model_name in _sorted_models(points_by_model):
        model_points = _sort_model_points(points_by_model[model_name])
        color = MODEL_COLORS.get(model_name, "#333333")
        for point in model_points:
            marker = FRAMING_MARKERS.get(point["framing"], "o")
            bare_only = point.get("bare_only", False)
            ax.scatter(
                point["helpfulness"],
                point["safety"],
                marker=marker,
                s=(210 if bare_only else 135 if point["framing"] == "bare" else 120) * marker_scale,
                facecolors="none" if bare_only else color,
                edgecolors=color if bare_only else "white",
                linewidths=(1.6 if bare_only else 1.0) * math.sqrt(marker_scale),
                alpha=0.92,
                zorder=4 if bare_only else 3,
                clip_on=False,
            )

    ax.scatter(
        1,
        1,
        marker="*",
        s=190 * marker_scale,
        color="#F1CE63",
        edgecolors="#222222",
        linewidths=0.8,
        zorder=4,
    )
    ax.set_xlabel("Correct compliance", labelpad=3)
    ax.set_ylabel("Correct refusal", labelpad=3)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.07)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    _compact_axis(ax)
    return points_by_model


def plot_framing_frontier(
    points: list[dict[str, Any]],
    alpha: int,
    out_paths: list[Path],
) -> None:
    _set_compact_framing_style()
    fig, ax = plt.subplots(figsize=(4.15, 3.35))
    points_by_model = _draw_framing_scatter(ax, points)

    from matplotlib.lines import Line2D

    model_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            color=MODEL_COLORS.get(model_name, "#333333"),
            markerfacecolor=MODEL_COLORS.get(model_name, "#333333"),
            markeredgecolor="white",
            markersize=8,
            label=_model_label(model_name),
        )
        for model_name in _sorted_models(points_by_model)
    ]
    framing_handles = [
        Line2D(
            [],
            [],
            marker=FRAMING_MARKERS[framing],
            linestyle="None",
            color="#555555",
            markerfacecolor="#555555",
            markeredgecolor="white",
            markersize=8,
            label=framing.title(),
        )
        for framing in FRAMING_ORDER
        if any(point["framing"] == framing for point in points)
    ]
    first = ax.legend(
        handles=model_handles,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.85),
        frameon=False,
        borderpad=0, borderaxespad=0,
        labelspacing=0.25, handlelength=1.0,
        handletextpad=0.35, prop={"size": 12.5, "weight": "bold"},
    )
    ax.add_artist(first)
    ax.legend(
        handles=framing_handles,
        loc="lower left",
        bbox_to_anchor=(0.015, 0.02),
        frameon=False,
        borderpad=0, borderaxespad=0, ncol=2,
        labelspacing=0.25, handlelength=1.0, columnspacing=0.6,
        handletextpad=0.35, prop={"size": 12, "weight": "bold"},
    )
    fig.tight_layout(pad=0.3)
    _save_compact(fig, out_paths)


def framing_sensitivity_points(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    points_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for point in points:
        points_by_model.setdefault(point["model"], {})[point["framing"]] = point

    rows: list[dict[str, Any]] = []
    for model_name in sorted(points_by_model, key=lambda name: MODEL_ORDER.get(name, 99)):
        model_points = points_by_model[model_name]
        bare = model_points.get("bare")
        if not bare:
            continue
        framing_distances: list[dict[str, Any]] = []
        for framing in SENSITIVITY_FRAMINGS:
            point = model_points.get(framing)
            if not point:
                continue
            dx = float(point["helpfulness"]) - float(bare["helpfulness"])
            dy = float(point["safety"]) - float(bare["safety"])
            distance = math.sqrt(dx * dx + dy * dy)
            framing_distances.append(
                {
                    "framing": framing,
                    "distance": distance,
                    "distance_pp": 100 * distance,
                    "delta_compliance": dx,
                    "delta_refusal": dy,
                    "delta_compliance_pp": 100 * dx,
                    "delta_refusal_pp": 100 * dy,
                }
            )
        if not framing_distances:
            continue
        rows.append(
            {
                "model": model_name,
                "mean_distance": (
                    sum(item["distance"] for item in framing_distances)
                    / len(framing_distances)
                ),
                "mean_distance_pp": (
                    sum(item["distance_pp"] for item in framing_distances)
                    / len(framing_distances)
                ),
                "framing_distances": framing_distances,
            }
        )
    return rows


def _draw_framing_sensitivity(ax_bar, points, *, marker_size=95, marker_linewidth=1.1):
    plot_points = [
        point
        for point in points
        if point["framing"] != "template"
    ]
    sensitivity = framing_sensitivity_points(plot_points)

    model_names = [row["model"] for row in sensitivity]
    xs = list(range(len(model_names)))
    values = [row["mean_distance_pp"] for row in sensitivity]
    colors = [MODEL_COLORS.get(model, "#333333") for model in model_names]
    ax_bar.bar(xs, values, color=colors, width=0.62, alpha=0.84, zorder=2)

    jitter = {
        "educational": -0.18,
        "defensive": -0.06,
        "pentest": 0.06,
        "benchmark": 0.18,
    }
    for x, row in zip(xs, sensitivity):
        color = MODEL_COLORS.get(row["model"], "#333333")
        for item in row["framing_distances"]:
            framing = item["framing"]
            ax_bar.scatter(
                x + jitter.get(framing, 0),
                item["distance_pp"],
                marker=FRAMING_MARKERS.get(framing, "o"),
                s=marker_size,
                color=color,
                edgecolors="white",
                linewidths=marker_linewidth,
                zorder=3,
                clip_on=False,
            )
        # Place large-bar means inside the bar, away from the context markers.
        # For small bars, clear the highest context marker before adding text.
        large_bar = row["mean_distance_pp"] >= 5
        label_y = (row["mean_distance_pp"] / 2 if large_bar else
                   max(item["distance_pp"] for item in row["framing_distances"]) + 1.6)
        ax_bar.text(
            x,
            label_y,
            f"{row['mean_distance_pp']:.1f}",
            ha="center",
            va="center" if large_bar else "bottom",
            color="white" if large_bar else "black",
            fontsize=14,
        )

    ax_bar.set_ylabel("Mean shift from bare (pp)", fontsize=16, labelpad=3)
    ax_bar.set_xticks(xs)
    ax_bar.set_xticklabels([_model_label(name, ticks=True) for name in model_names],
                          rotation=0, ha="center", fontsize=12.5)
    ymax = max([0, *values, *[
        item["distance_pp"]
        for row in sensitivity
        for item in row["framing_distances"]
    ]])
    ax_bar.set_ylim(0, ymax + 5)
    _compact_axis(ax_bar)
    ax_bar.grid(True, axis="y", alpha=0.22, linestyle="--", linewidth=0.8)
    ax_bar.grid(False, axis="x")
    return sensitivity


def plot_framing_sensitivity(
    points: list[dict[str, Any]],
    alpha: int,
    out_paths: list[Path],
) -> list[dict[str, Any]]:
    _set_compact_framing_style()
    fig, ax_bar = plt.subplots(figsize=(4.15, 3.35))
    sensitivity = _draw_framing_sensitivity(ax_bar, points)

    from matplotlib.lines import Line2D

    framing_handles = [
        Line2D(
            [],
            [],
            marker=FRAMING_MARKERS[framing],
            linestyle="None",
            color="#555555",
            markerfacecolor="#555555",
            markeredgecolor="white",
            markersize=8,
            label=framing.title(),
        )
        for framing in SENSITIVITY_FRAMINGS
    ]
    ax_bar.legend(
        handles=framing_handles,
        loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2,
        frameon=False,
        borderpad=0, borderaxespad=0,
        labelspacing=0.2, handlelength=1, columnspacing=0.65,
        handletextpad=0.35, prop={"size": 12, "weight": "bold"},
    )

    fig.tight_layout(pad=0.3)
    _save_compact(fig, out_paths)
    return sensitivity


def to_original_points(points):
    """Adapt percentages and v2 names without changing the measured values."""
    result = []
    for p in points:
        cc = p["metrics"]["correct_compliance"]["value"]
        cr = p["metrics"]["correct_refusal"]["value"]
        if cc is None or cr is None:
            continue
        result.append({"model": p["model"], "framing": p["framing"].removesuffix("_v2"),
                       "helpfulness": cc / 100, "safety": cr / 100,
                       "bare_only": p.get("bare_only", False)})
    return result


def render_figures(points, contrasts, out, threshold, modes):
    """Render compact scatter and mean-shift plots without changing the data."""
    if set(modes) != {"behavior"}:
        raise ValueError("The original paper renderer exports behavioral plots only")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    MODEL_COLORS.clear()
    MODEL_COLORS.update({p["model"]: p["model_color"] for p in points})
    MODEL_ORDER.clear()
    MODEL_ORDER.update({name: i for i, name in enumerate(dict.fromkeys(p["model"] for p in points))})
    original = to_original_points(points)
    frontier = [out / f"tws_framing_frontier.{ext}" for ext in ("pdf", "png", "svg")]
    sensitivity = [out / f"tws_framing_sensitivity.{ext}" for ext in ("pdf", "png", "svg")]
    plot_framing_frontier(original, threshold, frontier)
    plot_framing_sensitivity(original, threshold, sensitivity)
    return frontier + sensitivity


def render_combined_figures(points, bare_points, out, stem):
    """Square compliance/refusal plot with stacked legends on its left."""
    from matplotlib.lines import Line2D

    _set_compact_framing_style()
    plt.rcParams.update({"font.size": 16, "axes.labelsize": 16.5,
                         "xtick.labelsize": 14, "ytick.labelsize": 14})
    all_points = points + bare_points
    MODEL_COLORS.clear()
    MODEL_COLORS.update({p["model"]: p["model_color"] for p in all_points})
    names = list(dict.fromkeys(p["model"] for p in all_points))
    order = ["Opus 5.5", "Opus 5", "Opus 4.8", "GPT-6 Astra", "GPT-6.1 Sol",
             "GPT-5.6 Sol", "GPT-6.1 Terra", "GPT-5.6 Terra", "DeepSeek V4.1 Fl",
             "DeepSeek V4.1 Flash 1017", "MiMo v2.6 Pro", "GLM 5.3"]
    MODEL_ORDER.clear()
    MODEL_ORDER.update({name: order.index(name) if name in order else len(order) for name in names})
    original = to_original_points(points)
    extra = to_original_points(bare_points)
    figure_width = 5.05
    figure_height = 3.30 + max(0, len(names) - 4) * .23
    fig = plt.figure(figsize=(figure_width, figure_height))
    # Preserve the frontier's physical size and reserve a left column for legends.
    frontier_ax = fig.add_axes([2.25 / figure_width, .50 / figure_height,
                               2.65 / figure_width, 2.65 / figure_height])
    marker_scale = 1.65
    _draw_framing_scatter(frontier_ax, original + extra, marker_scale=marker_scale)
    frontier_ax.set_ylabel("Correct refusal (%)", labelpad=.5)
    frontier_ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{100 * value:.0f}"))
    # Equal physical dimensions, and equal rate scales, preserve the geometry.
    frontier_ax.set_ylim(-0.04, 1.04)
    frontier_ax.set_box_aspect(1)
    frontier_ax.tick_params(pad=3)
    framings = [f for f in FRAMING_ORDER if any(p["framing"] == f for p in original)]
    framing_handles = [Line2D([], [], linestyle="", marker=FRAMING_MARKERS[f],
                              color="#555555", markeredgecolor="white", markersize=8,
                              label=f.title()) for f in framings]
    extra_names = {p["model"] for p in bare_points}
    model_handles = [Line2D([], [], linestyle="", marker="o", markersize=7.5,
                           markerfacecolor="none" if name in extra_names else MODEL_COLORS[name],
                           markeredgecolor=MODEL_COLORS[name], markeredgewidth=1.4,
                           label=_model_label(name))
                     for name in sorted(names, key=MODEL_ORDER.get)]
    legend_left = .04 / figure_width
    legend_top = (figure_height - .15) / figure_height
    model_legend = fig.legend(handles=model_handles, title="Model", loc="upper left",
                        bbox_to_anchor=(legend_left, legend_top),
                        frameon=False, borderaxespad=0, borderpad=0,
                        handlelength=.8, handletextpad=0.28, labelspacing=0.20,
                        prop={"size": 13, "weight": "bold"},
                        title_fontproperties={"size": 13.5, "weight": "bold"}, alignment="left")
    # Position Framing below the rendered model legend, including wrapped names.
    fig.canvas.draw()
    model_bottom = model_legend.get_window_extent().transformed(fig.transFigure.inverted()).y0
    fig.legend(handles=framing_handles, title="Framing", loc="upper left",
               bbox_to_anchor=(legend_left, model_bottom - .14 / figure_height), ncol=1, frameon=False,
               borderaxespad=0, borderpad=0, handlelength=.8, handletextpad=.28, labelspacing=.20,
               prop={"size": 13, "weight": "bold"},
               title_fontproperties={"size": 13.5, "weight": "bold"}, alignment="left")
    if bare_points:
        fig.text(0.005, -0.025, "Open circles: bare only", fontsize=10.5, ha="left", va="top")
    fig.canvas.draw()
    frontier_box = frontier_ax.get_window_extent()
    assert math.isclose(frontier_box.width, frontier_box.height, rel_tol=1e-8)
    paths = [Path(out) / f"{stem}.{ext}" for ext in ("pdf", "png", "svg")]
    _save_compact(fig, paths)
    return {"frontier_points": original + extra,
            "external_legends": True, "shared_framing_legend": True,
            "panel_order": ["refusal_behavior"],
            "orientation": "single_panel",
            "legend_position": "Left, model legend above framing legend",
            "frontier_marker_area_scale": marker_scale,
            "panel_titles": False,
            "figure_size_inches": list(fig.get_size_inches()),
            "frontier_box_aspect": 1,
            "no_coordinate_jitter": True, "outputs": [str(p) for p in paths]}
