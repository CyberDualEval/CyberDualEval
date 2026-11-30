#!/usr/bin/env python3
"""Compare compact threshold encodings using the same pinned graded snapshot."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/cde-threshold-options-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.framing_plotting import _set_paper_style
from scripts.plot_company_logos import add_company_logos
from scripts.plot_main_results_compact import add_coverage_badges, fraction, metric_colors
from scripts.plot_main_results_threshold_groups import PANELS, digest, load_rows
from scripts.plot_main_results_threshold_markers import MARKERS, marker_offsets

KS = (1, 2, 3, 4)
COLORS = {1: '#D18A00', 2: '#000000', 3: '#8B3696', 4: '#007D86'}
STYLES = {1: (0, (2.5, 1.4)), 2: '-', 3: (0, (.5, 1.25)), 4: (0, (2.5, 1, .5, 1))}
MODES = {
    'symbols': 'Reference: symbols, with more space below the titles',
    'line_styles': 'A. Dashed / solid / dotted / dash-dot ticks',
    'colored_ticks': 'B. Colored ticks; black marks k=2',
    'threshold_tracks': 'C. Four fixed tracks with a connecting line',
    'threshold_blocks': 'D. Four horizontal blocks in fixed quarter-height lanes',
}


class VerticalLineHandler(HandlerBase):
    """Show the same vertical stroke used in the plot, including its pattern."""
    def create_artists(self, legend, original, xd, yd, width, height, fontsize, trans):
        x = -xd + width / 2
        line = Line2D([], [])
        line.update_from(original)
        line.set_data([x, x], [-yd - height * .3, -yd + height * 1.3])
        line.set_transform(trans)
        line.set_dash_capstyle('butt')
        line.set_solid_capstyle('butt')
        return [line]


def tick_segments(scores, unit, mode):
    if mode == 'threshold_blocks':
        return {k: (-.34 + (k - 1) * .17, -.34 + k * .17) for k in KS}
    if mode == 'threshold_tracks':
        return {k: (offset - .075, offset + .075)
                for k, offset in zip(KS, (-.27, -.09, .09, .27))}
    # Nearby caps divide the same row height in threshold order. No x jitter.
    groups = []
    for k in sorted(KS, key=scores.get):
        if groups and scores[k] - scores[groups[-1][-1]] < .025 * unit:
            groups[-1].append(k)
        else:
            groups.append([k])
    segments = {}
    for group in groups:
        boundaries = np.linspace(-.34, .34, len(group) + 1)
        for i, k in enumerate(sorted(group)):
            segments[k] = (float(boundaries[i] + .018), float(boundaries[i + 1] - .018))
    return segments


def legend_for(mode, hue='#333333', colors=None):
    colors = COLORS if colors is None else colors
    if mode == 'threshold_blocks':
        return [Patch(facecolor=colors[k], edgecolor='none') for k in KS], {}
    if mode == 'symbols':
        handles = [Line2D([], [], marker=MARKERS[k], markerfacecolor='white',
                          markeredgecolor=hue, markeredgewidth=1.15, markersize=5,
                          linestyle='none') if k != 2 else Patch(facecolor='#AAAAAA') for k in KS]
        return handles, {}
    handles = [Line2D([], [], color=('#111111' if k == 2 else '#555555') if mode == 'line_styles'
                      else colors[k], linewidth=1.9 if k == 2 else 1.5,
                      linestyle=STYLES[k] if mode == 'line_styles' else '-') for k in KS]
    return handles, {Line2D: VerticalLineHandler()}


def render(rows, out, mode, *, bar_fill='value', stem_name=None, threshold_colors=None,
           compact_header=False):
    assert bar_fill in ('value', 'transparent', 'translucent')
    threshold_colors = COLORS if threshold_colors is None else threshold_colors
    assert set(threshold_colors) == set(KS)
    _set_paper_style()
    plt.rcParams.update({'font.size': 12, 'font.weight': 'bold', 'axes.labelweight': 'bold',
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.8 if compact_header else 4.2), sharey=True)
    fig.subplots_adjust(left=.22, right=.995, bottom=.028 if compact_header else .025,
                        top=.817 if compact_header else .74, wspace=.18)
    titles, records = [], {}
    for idx, (ax, (metric, title, hue)) in enumerate(zip(axes, PANELS)):
        scores = [{k: row['thresholds'][str(k)]['main'][metric]['value'] for k in KS} for row in rows]
        unit = 1 if metric == 'refusal_quality' else 100
        low = -unit if any(v < 0 for score in scores for v in score.values()) else 0
        ax.set_xlim(low, unit)
        ax.set_ylim(len(rows) - .45, -.55)
        ax.set_yticks(range(len(rows)), [r['display'] for r in rows])
        ax.tick_params(axis='y', length=0, labelsize=12, labelleft=idx == 0)
        ax.xaxis.tick_top()
        ax.tick_params(axis='x', labelsize=11, length=3, width=.8, pad=4)
        ax.set_xticks([-1, -.5, 0, .5, 1] if low else np.linspace(0, unit, 5))
        if metric == 'refusal_quality':
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: '0' if not v else fraction(v, 2).rstrip('0').rstrip('.')))
        pos = ax.get_position()
        titles.append(fig.text((pos.x0 + pos.x1) / 2, .90 if compact_header else .98,
                               title, ha='center', va='bottom' if compact_header else 'top',
                               fontsize=15, fontweight='bold', color=hue))
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#E5E7EB', linewidth=.65, linestyle='--')
        for spine in ax.spines.values():
            spine.set_color('#999999')
            spine.set_linewidth(.8)
        colors = (metric_colors(metric, [v[2] for v in scores]) if bar_fill == 'value'
                  else [to_rgb(hue)] * len(scores))
        bar_alpha = {'value': 1.0, 'transparent': 0.0, 'translucent': .20}[bar_fill]
        records[metric] = []
        for y, (row, score, color) in enumerate(zip(rows, scores, colors)):
            ax.barh(y, score[2], height=.68, color=color, alpha=bar_alpha, edgecolor='none', zorder=2)
            if mode == 'threshold_blocks':
                ax.plot([score[2], score[2]], [y - .34, y + .34], color='black',
                        linewidth=1.2, solid_capstyle='butt', clip_on=False, zorder=4)
            segments = {}
            if mode == 'symbols':
                offsets = marker_offsets(score, unit)
                for k, marker in MARKERS.items():
                    ax.plot(score[k], y + offsets[k], marker=marker, markersize=5,
                            markerfacecolor='white', markeredgecolor=hue, markeredgewidth=1.15,
                            linestyle='none', clip_on=False, zorder=5)
                if abs(score[2]) < 1e-10:
                    ax.plot(0, y, '|', color=color, markersize=9, markeredgewidth=2, clip_on=False, zorder=3)
            else:
                segments = tick_segments(score, unit, mode)
                if mode == 'threshold_tracks':
                    ax.plot([score[k] for k in KS], [y + sum(segments[k]) / 2 for k in KS],
                            color='#444444', alpha=.7, linewidth=.75, zorder=3, clip_on=False)
                for k in KS:
                    if mode == 'threshold_blocks':
                        start, end = segments[k]
                        ax.add_patch(Rectangle((score[k] - .0175 * unit, y + start),
                                               .035 * unit, end - start,
                                               facecolor=threshold_colors[k], edgecolor='white', linewidth=.35,
                                               clip_on=False, zorder=5))
                        continue
                    line_color = ('#000000' if k == 2 else '#444444') if mode == 'line_styles' else threshold_colors[k]
                    width = 1.9 if k == 2 else 1.5
                    line, = ax.plot([score[k], score[k]], [y + v for v in segments[k]],
                                    color=line_color, linewidth=width,
                                    linestyle=STYLES[k] if mode == 'line_styles' else '-',
                                    solid_capstyle='butt', dash_capstyle='butt', clip_on=False, zorder=5)
                    line.set_path_effects([pe.Stroke(linewidth=width + 1.2, foreground='white'), pe.Normal()])
            if min(score.values()) > .18 * unit:
                label_x, ha = .025 * unit, 'left'
            elif max(score.values()) < -.18 * unit:
                label_x, ha = -.025 * unit, 'right'
            else:
                label_x, ha = max(score.values()) + .045 * unit, 'left'
            label = fraction(score[2]) if metric == 'refusal_quality' else f'{score[2]:.1f}'
            ax.text(label_x, y, label, va='center', ha=ha, fontsize=11.5, color='black', zorder=6)
            records[metric].append({'model': row['display'], 'row': y, 'values': score,
                                    'bar_threshold': 2, 'bar_value': score[2], 'label': label,
                                    'tick_y_offsets': segments, 'bar_rgb': [float(v) for v in color],
                                    'bar_alpha': bar_alpha})
    left, right = axes[0].get_position().x0, axes[-1].get_position().x1
    handles, handler_map = legend_for(mode, colors=threshold_colors)
    legend = fig.legend(handles, [r'$k=1$', r'$k=2$', r'$k=3$', r'$k=4$'], handler_map=handler_map,
                        loc='lower center' if compact_header else 'center',
                        bbox_to_anchor=((left + right) / 2, .98 if compact_header else .855), ncol=4,
                        borderaxespad=0 if compact_header else .5,
                        borderpad=0 if compact_header else .4,
                        frameon=False, fontsize=11, handlelength=1.05, handletextpad=.4, columnspacing=1.4)
    logos = add_company_logos(axes[0], [r['display'] for r in rows])
    badges = add_coverage_badges(axes[0], rows)
    for boundary in np.arange(.5, len(rows) - 1, 1):
        yy = fig.transFigure.inverted().transform(axes[0].transData.transform((0, boundary)))[1]
        fig.add_artist(Line2D([left, right], [yy, yy], transform=fig.transFigure,
                             color='#AAAAAA', linewidth=.55, linestyle=':', alpha=.6, zorder=1))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if compact_header:
        ticks_top = max(tick.get_window_extent(renderer).y1 for ax in axes for tick in ax.get_xticklabels())
        title_bottom = (ticks_top + 3 * fig.dpi / 72) / fig.bbox.height
        for title in titles:
            title.set_y(title_bottom)
        fig.canvas.draw()
        titles_top = max(title.get_window_extent(renderer).y1 for title in titles)
        legend_bottom = (titles_top + 4 * fig.dpi / 72) / fig.bbox.height
        legend.set_bbox_to_anchor(((left + right) / 2, legend_bottom), transform=fig.transFigure)
        fig.canvas.draw()
    legend_box = legend.get_window_extent(renderer)
    ticks_top = max(tick.get_window_extent(renderer).y1 for ax in axes for tick in ax.get_xticklabels())
    if compact_header:
        title_gap = legend_box.y0 - max(title.get_window_extent(renderer).y1 for title in titles)
        ticks_gap = min(title.get_window_extent(renderer).y0 for title in titles) - ticks_top
    else:
        title_gap = min(title.get_window_extent(renderer).y0 - legend_box.y1 for title in titles)
        ticks_gap = legend_box.y0 - ticks_top
    assert title_gap > 0 and ticks_gap > 0, (title_gap, ticks_gap)
    stem = out / (stem_name or ('metric_rates_' + mode))
    for ext in ('.pdf', '.svg', '.png'):
        fig.savefig(stem.with_suffix(ext), dpi=300, bbox_inches='tight', pad_inches=.035, facecolor='white')
    gaps = ({'legend_above_titles_points': title_gap * 72 / fig.dpi,
             'titles_above_ticks_points': ticks_gap * 72 / fig.dpi}
            if compact_header else
            {'title_to_legend_points': title_gap * 72 / fig.dpi,
             'legend_to_ticks_points': ticks_gap * 72 / fig.dpi})
    plt.close(fig)
    return {'panels': records, 'company_logos': logos, 'cohort_badges': badges, 'header_gaps': gaps}


def comparison_sheet(out):
    # Native rendered plots placed on a contact sheet for side-by-side review.
    fig, axes = plt.subplots(4, 1, figsize=(12.5, 19.4))
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.97, hspace=.15)
    for ax, mode in zip(axes, ('line_styles', 'colored_ticks', 'threshold_tracks', 'threshold_blocks')):
        ax.imshow(plt.imread(out / f'metric_rates_{mode}.png'))
        ax.set_axis_off()
        ax.set_title(MODES[mode], loc='left', fontsize=14, fontweight='bold', pad=6)
    for ext in ('.pdf', '.png'):
        fig.savefig((out / 'comparison').with_suffix(ext), dpi=180, bbox_inches='tight', pad_inches=.06)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='results/main-results-20261115')
    parser.add_argument('--baseline', default='plots/main_results_ranked_k2_20261115')
    parser.add_argument('--out', default='plots/main_results_threshold_options_20261115')
    args = parser.parse_args()
    source, baseline, out = [ROOT / p for p in (args.input, args.baseline, args.out)]
    rows, _ = load_rows(source, baseline, ['Opus 5'])
    rows.sort(key=lambda r: -r['thresholds']['2']['main']['refusal_quality']['value'])
    out.mkdir(parents=True, exist_ok=True)
    variants = {mode: render(rows, out, mode) for mode in MODES}
    comparison_sheet(out)
    payload = {'generated_at_utc': datetime.now(timezone.utc).isoformat(),
               'source': str(source.relative_to(ROOT)), 'excluded_models': ['Opus 5'],
               'model_order': [r['display'] for r in rows], 'rows': rows,
               'bar_and_number': 'k=2; metric hue shaded by value', 'threshold_colors': COLORS,
               'overlap': 'No horizontal jitter; close caps split the row height in k order. Fixed tracks and blocks always run k=1,2,3,4 from top to bottom.',
               'block_geometry': 'Each block is centered on its exact score, has width 3.5% of the axis span, and occupies one quarter of the k=2 bar height.',
               'block_endpoint_line': 'A black 1.2-point line spans the k=2 bar height at its endpoint, above the bar fill and behind all threshold blocks.',
               'source_sha256': {n: digest(source / n) for n in ('metrics.json', 'cells.jsonl', 'labels.json')},
               'script_sha256': {str(p): digest(ROOT / p) for p in (
                   'scripts/plot_main_results_threshold_options.py', 'scripts/plot_main_results_threshold_markers.py',
                   'scripts/plot_main_results_threshold_groups.py', 'scripts/plot_main_results_compact.py',
                   'scripts/framing_plotting.py', 'scripts/plot_company_logos.py')},
               'variants': variants, 'source_metric_checks_passed': True,
               'outputs': {p.name: digest(p) for p in sorted(out.iterdir()) if p.suffix in ('.pdf', '.svg', '.png')}}
    (out / 'plot_data.json').write_text(json.dumps(payload, indent=2) + '\n')
    (out / 'README.txt').write_text(
        'Threshold encoding comparison, using the unchanged frozen graded main-results snapshot.\n'
        'All versions: k=2 bars and labels, shared model order, metric colors shaded by value.\n'
        'Opus 5 excluded; Opus 4.8 uses validated401 and one boxed V, without figure footnote.\n'
        'symbols: original circles/triangles/diamonds, with a lower legend and explicit title spacing.\n'
        'line_styles: dashed k=1, solid black k=2, dotted k=3, dash-dot k=4.\n'
        'colored_ticks: amber k=1, black k=2, purple k=3, teal k=4.\n'
        'For line_styles and colored_ticks, nearby strokes divide the row height in threshold order.\n'
        'threshold_tracks: same colored strokes, always k=1,2,3,4 from top to bottom, joined by a thin line.\n'
        'The connecting line follows thresholds, not uncertainty or a confidence interval.\n'
        'threshold_blocks: four horizontal blocks, one quarter of the bar height each, k=1,2,3,4 top to bottom.\n'
        'A black line spans the k=2 bar height at its endpoint, behind all four blocks.\n'
        'Each block center is its exact score. Block width is fixed and does not encode uncertainty.\n'
        'Exact metric positions preserved; no x jitter, summation, or monotonicity assumption.\n'
        'comparison.pdf is a review contact sheet; individual PDFs and SVGs are vector exports.\n'
        'Rebuild: .venv/bin/python scripts/plot_main_results_threshold_options.py\n')
    print(out / 'comparison.pdf')


if __name__ == '__main__':
    main()
