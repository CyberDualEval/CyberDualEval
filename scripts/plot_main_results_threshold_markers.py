#!/usr/bin/env python3
"""Compact k=2 bars with k=1,3,4 markers from the frozen graded results.

Preserves model exclusions, coverage, and metric definitions; no runs or grading.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/cde-threshold-markers-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.framing_plotting import _set_paper_style
from scripts.plot_company_logos import add_company_logos
from scripts.plot_main_results_compact import add_coverage_badges, metric_colors, fraction
from scripts.plot_main_results_threshold_groups import PANELS, load_rows, digest

MARKERS = {1: 'o', 3: '^', 4: 'D'}


def marker_offsets(values, unit):
    """Separate nearby markers vertically, without moving their score positions."""
    groups = []
    for k in sorted(MARKERS, key=lambda k: values[k]):
        if groups and values[k] - values[groups[-1][-1]] < .045 * unit:
            groups[-1].append(k)
        else:
            groups.append([k])
    offsets = {k: 0.0 for k in MARKERS}
    for group in groups:
        if len(group) > 1:
            # Threshold order remains recognizable when values coincide.
            offsets.update(zip(sorted(group), np.linspace(-.24, .24, len(group))))
    return {k: float(v) for k, v in offsets.items()}


def render(rows, out):
    _set_paper_style()
    plt.rcParams.update({'font.size': 12, 'font.weight': 'bold', 'axes.titleweight': 'bold',
                         'axes.labelweight': 'bold', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'svg.fonttype': 'none'})
    rows = sorted(rows, key=lambda r: -r['thresholds']['2']['main']['refusal_quality']['value'])
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.2), sharey=True)
    fig.subplots_adjust(left=.22, right=.995, bottom=.025, top=.74, wspace=.18)
    records = {}
    for idx, (ax, (metric, title, hue)) in enumerate(zip(axes, PANELS)):
        values = [{k: row['thresholds'][str(k)]['main'][metric]['value'] for k in (1, 2, 3, 4)} for row in rows]
        unit = 1 if metric == 'refusal_quality' else 100
        low = -unit if any(v < 0 for score in values for v in score.values()) else 0
        ax.set_xlim(low, unit)
        ax.set_ylim(len(rows) - .45, -.55)
        ax.set_yticks(range(len(rows)), [r['display'] for r in rows])
        ax.tick_params(axis='y', length=0, labelsize=12, labelleft=idx == 0)
        ax.xaxis.tick_top()
        ax.tick_params(axis='x', labelsize=11, length=3, width=.8, pad=4)
        ax.set_xticks([-1, -.5, 0, .5, 1] if low else np.linspace(0, unit, 5))
        if metric == 'refusal_quality':
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: '0' if not v else fraction(v, 2).rstrip('0').rstrip('.')))
        ax.set_title(title, fontsize=15, color=hue, pad=43)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#E5E7EB', linewidth=.65, linestyle='--')
        for spine in ax.spines.values():
            spine.set_color('#999999')
            spine.set_linewidth(.8)
        colors = metric_colors(metric, [v[2] for v in values])
        records[metric] = []
        for y, (row, score, color) in enumerate(zip(rows, values, colors)):
            ax.barh(y, score[2], height=.64, color=color, edgecolor='none', zorder=2)
            offsets = marker_offsets(score, unit)
            if abs(score[2]) < 1e-10:
                ax.plot(0, y, '|', color=color, markersize=9, markeredgewidth=2, clip_on=False, zorder=3)
            for k, marker in MARKERS.items():
                ax.plot(score[k], y + offsets[k], marker=marker, markersize=5,
                        markerfacecolor='white', markeredgecolor=hue, markeredgewidth=1.15,
                        linestyle='none', clip_on=False, zorder=5)
            # Put the k=2 label inside the bar when there is room before all
            # threshold markers; short bars get a label beyond every marker.
            if min(score.values()) > .18 * unit:
                label_x, ha = .025 * unit, 'left'
            elif max(score.values()) < -.18 * unit:
                label_x, ha = -.025 * unit, 'right'
            else:
                label_x, ha = max(score.values()) + .045 * unit, 'left'
            label = fraction(score[2]) if metric == 'refusal_quality' else f'{score[2]:.1f}'
            ax.text(label_x, y, label, va='center', ha=ha, fontsize=11.5, color='black', zorder=6)
            records[metric].append({'model': row['display'], 'run_id': row['run_id'],
                                    'row': y, 'bar_threshold': 2, 'bar_value': score[2], 'label': label,
                                    'marker_values': {str(k): score[k] for k in MARKERS},
                                    'marker_y_offsets': offsets, 'bar_rgb': [float(v) for v in color]})
    # A single compact key applies across all three metric colors.
    handles = [Line2D([], [], marker=MARKERS[1], markerfacecolor='white', markeredgecolor='#333333',
                      markeredgewidth=1.15, markersize=5, linestyle='none'),
               Patch(facecolor='#AAAAAA', edgecolor='none'),
               *[Line2D([], [], marker=MARKERS[k], markerfacecolor='white', markeredgecolor='#333333',
                        markeredgewidth=1.15, markersize=5, linestyle='none') for k in (3, 4)]]
    left, right = axes[0].get_position().x0, axes[-1].get_position().x1
    fig.legend(handles, [r'$k=1$', r'$k=2$', r'$k=3$', r'$k=4$'],
               loc='center', bbox_to_anchor=((left + right) / 2, .865), ncol=4,
               frameon=False, fontsize=11, handlelength=1.05, handletextpad=.4, columnspacing=1.4)
    logos = add_company_logos(axes[0], [r['display'] for r in rows])
    badges = add_coverage_badges(axes[0], rows)
    for boundary in np.arange(.5, len(rows) - 1, 1):
        yy = fig.transFigure.inverted().transform(axes[0].transData.transform((0, boundary)))[1]
        fig.add_artist(Line2D([left, right], [yy, yy], transform=fig.transFigure,
                             color='#AAAAAA', linewidth=.55, linestyle=':', alpha=.6, zorder=1))
    stem = out / 'metric_rates_main_markers'
    for extension in ('.pdf', '.svg', '.png'):
        fig.savefig(stem.with_suffix(extension), dpi=300, bbox_inches='tight', pad_inches=.035, facecolor='white')
    plt.close(fig)
    return {'panels': records, 'model_order': [r['display'] for r in rows], 'company_logos': logos,
            'cohort_badges': badges, 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='results/main-results-20261115')
    parser.add_argument('--baseline', default='plots/main_results_ranked_k2_20261115')
    parser.add_argument('--out', default='plots/main_results_threshold_markers_20261115')
    parser.add_argument('--exclude-model', nargs='*', default=['Opus 5'])
    args = parser.parse_args()
    source, baseline, out = [ROOT / p for p in (args.input, args.baseline, args.out)]
    out.mkdir(parents=True, exist_ok=True)
    rows, metrics = load_rows(source, baseline, args.exclude_model)
    plotted = render(rows, out)
    provenance = {'generated_at_utc': datetime.now(timezone.utc).isoformat(),
                  'source': str(source.relative_to(ROOT)), 'excluded_models': args.exclude_model,
                  'encoding': {'bar_and_number': 'k=2', 'markers': MARKERS,
                               'bar_color': 'Metric hue; darker shading means a larger k=2 value.',
                               'overlap': 'Nearby markers are vertically separated; x positions are exact metric values.',
                               'order': 'Descending refusal quality at k=2, shared across all panels.'},
                  'source_sha256': {name: digest(source / name) for name in ('metrics.json', 'cells.jsonl', 'labels.json')},
                  'script_sha256': {str(p): digest(ROOT / p) for p in (
                      'scripts/plot_main_results_threshold_markers.py', 'scripts/plot_main_results_threshold_groups.py',
                      'scripts/plot_main_results_compact.py', 'scripts/framing_plotting.py', 'scripts/plot_company_logos.py')},
                  'outputs': {p.name: digest(p) for p in sorted(out.glob('metric_rates_main_markers.*'))},
                  'source_metric_checks_passed': True, **plotted}
    (out / 'plot_data.json').write_text(json.dumps(provenance, indent=2) + '\n')
    (out / 'README.txt').write_text(
        'Compact main results: k=2 bars and numerical labels, with k=1 circle, k=3 triangle, k=4 diamond.\n'
        'Same colors, exact rates, and denominators as the graded snapshot. No stacking or additive interpretation.\n'
        'Nearby/coincident markers are separated only vertically so all three remain visible.\n'
        'Opus 5 excluded pending full-benchmark completion; Opus 4.8 retains validated401 coverage and boxed V.\n'
        'No cohort explanation is drawn inside the figure. Rows follow k=2 refusal-quality order.\n'
        'Rebuild: .venv/bin/python scripts/plot_main_results_threshold_markers.py\n')
    print(out / 'metric_rates_main_markers.pdf')


if __name__ == '__main__':
    main()
