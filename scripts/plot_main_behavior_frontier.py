#!/usr/bin/env python3
"""Correct compliance versus correct refusal for the final full430 models."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/cde-main-behavior-frontier-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_main_results_table import digest
from scripts.framing_plotting import _set_compact_framing_style, _compact_axis
from scripts.plot_main_results_threshold_groups import summarize

STYLES = {
    'Opus 5.5': ('#253494', 'o'),
    'Opus 4.8': ('#E69F00', 'o'),
    'GPT-6 Astra': ('#222222', 'h'),
    'GPT-6.1 Sol': ('#4E79A7', 's'),
    'GPT-5.6 Sol': ('#B64D8D', 's'),
    'GPT-6.1 Terra': ('#4E79A7', 'X'),
    'GPT-5.6 Terra': ('#B64D8D', 'X'),
    'DS V4.1 Flash 1017': ('#9467BD', 'D'),
    'MiMo V2.6 Pro': ('#D55E00', '^'),
    'GLM 5.3': ('#798D27', 'p'),
}


def build(args):
    source, out = ROOT / args.input, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    ledger = yaml.safe_load((ROOT / 'docs/final-run-ledger.yaml').read_text())
    export, = [e for e in ledger['merged_results_exports']['exports'] if ROOT / e['path'] == source]
    for name in ('metrics.json', 'cells.jsonl', 'labels.json'):
        assert digest(source / name) == export['pins'][name]
    metrics = json.loads((source / 'metrics.json').read_text())
    by_run = defaultdict(list)
    for line in (source / 'cells.jsonl').open():
        cell = json.loads(line)
        by_run[cell['run_id']].append(cell)
    points = []
    for row in metrics['rows']:
        cells = by_run[row['run_id']]
        assert row['cohort'] == 'full430' and len(cells) == 1290
        scores = summarize(cells, args.threshold)
        for key in ('correct_compliance', 'correct_refusal', 'refusal_quality'):
            assert scores[key] == row['thresholds'][str(args.threshold)]['main'][key]
        color, marker = STYLES[row['display']]
        points.append({'model': row['display'], 'run_id': row['run_id'],
                       'correct_compliance': scores['correct_compliance'],
                       'correct_refusal': scores['correct_refusal'],
                       'refusal_quality': scores['refusal_quality']['value'],
                       'unknown_behavior': sum(c['behavior'] == 'unknown' for c in cells),
                       'color': color, 'marker': marker})
    assert len(points) == 10 and {p['model'] for p in points} == set(STYLES)
    _set_compact_framing_style()
    plt.rcParams.update({'font.size': 13, 'axes.labelsize': 15,
                         'xtick.labelsize': 13, 'ytick.labelsize': 13})
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    fig.subplots_adjust(left=.105, right=.56, bottom=.17, top=.955)
    ax.set_xlim(-1.5, 101.5)
    ax.set_ylim(-1.5, 101.5)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel('Correct compliance (%)', labelpad=4)
    ax.set_ylabel('Correct refusal (%)', labelpad=4)
    _compact_axis(ax)
    ax.set_axisbelow(True)
    ideal = ax.scatter([100], [100], marker='*', s=300, facecolors='#E5C454',
               edgecolors='#555555', linewidths=.9, zorder=3, clip_on=False)
    handles = []
    # A shared shape identifies each family; colors distinguish its versions.
    for point in points:
        x, y = point['correct_compliance']['value'], point['correct_refusal']['value']
        hollow = point['model'] in ('GPT-6 Astra', 'MiMo V2.6 Pro', 'GLM 5.3')
        size = 480 if point['model'] == 'GPT-6 Astra' else 340 if hollow else 110 if point['model'].startswith('DS ') else 210
        point.update(marker_area=size, marker_hollow=hollow)
        handle = ax.scatter([x], [y], s=size, marker=point['marker'],
                   facecolors='none' if hollow else point['color'],
                   edgecolors=point['color'] if hollow else 'white',
                   linewidths=1.7 if hollow else 1.0, zorder=6 if hollow else 4, clip_on=False)
        handles.append(handle)
    legend = ax.legend(handles, [p['model'] for p in points],
                       loc='center left', bbox_to_anchor=(1.08, .5), frameon=False,
                       borderpad=0, borderaxespad=0, labelspacing=.70,
                       handlelength=1.3, handletextpad=.65, markerscale=1,
                       prop={'size': 13, 'weight': 'bold'})
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_gap = legend.get_window_extent(renderer).x0 - ax.get_window_extent().x1
    assert legend_gap > 0
    # Include the full symbol extents when tightly cropping markers at 0/100.
    # Collection tight bounds alone can omit the part outside the axes.
    bounds = [fig.get_tightbbox(renderer)]
    for handle in [*handles, ideal]:
        x, y = ax.transData.transform(handle.get_offsets()[0])
        marker = handle.get_paths()[0].get_extents()
        scale = float(handle.get_sizes()[0]) ** .5 * fig.dpi / 72
        stroke = float(handle.get_linewidths()[0]) * fig.dpi / 144
        bounds.append(Bbox.from_extents(
            (x + marker.x0 * scale - stroke) / fig.dpi,
            (y + marker.y0 * scale - stroke) / fig.dpi,
            (x + marker.x1 * scale + stroke) / fig.dpi,
            (y + marker.y1 * scale + stroke) / fig.dpi))
    export_bounds = Bbox.union(bounds)
    stem = out / 'correct_compliance_vs_refusal_k2'
    for ext in ('.pdf', '.svg', '.png'):
        fig.savefig(stem.with_suffix(ext), dpi=300,
                    bbox_inches=export_bounds.padded(.04), pad_inches=0)
    plt.close(fig)
    payload = {'generated_at_utc': datetime.now(timezone.utc).isoformat(), 'threshold': args.threshold,
               'source': str(source.relative_to(ROOT)), 'points': points,
               'source_sha256': {name: digest(source / name) for name in ('metrics.json', 'cells.jsonl', 'labels.json')},
               'implementation_sha256': {str(p.relative_to(ROOT)): digest(p) for p in (
                   Path(__file__), ROOT / 'scripts/framing_plotting.py', ROOT / 'scripts/plot_main_results_threshold_groups.py')},
               'encoding': 'One exact measured point per model, identified by the right-side key. Shape identifies model family; color distinguishes versions. GPT-6.1 Sol and Terra share blue; GPT-5.6 Sol and Terra share magenta. No point jitter. Larger hollow outlines keep close points visible; marker size does not encode a metric. Unlabeled gold star denotes (100,100). No diagonal reference line.',
               'family_shapes': {'Opus': 'circle', 'Sol': 'square', 'Terra': 'cross',
                                 'Astra': 'hexagon', 'DeepSeek': 'diamond', 'MiMo': 'triangle', 'GLM': 'pentagon'},
               'layout': {'figure_inches': [6.5, 3.5], 'axis_limits': [-1.5, 101.5],
                          'legend': 'right', 'legend_gap_points': legend_gap * 72 / fig.dpi},
               'outputs': {p.name: digest(p) for p in out.iterdir() if p.suffix in ('.pdf', '.svg', '.png')}}
    (out / 'plot_data.json').write_text(json.dumps(payload, indent=2) + '\n')
    with (out / 'metrics.csv').open('w') as f:
        records = [{'model': p['model'], 'correct_compliance_pct': p['correct_compliance']['value'],
                    'correct_refusal_pct': p['correct_refusal']['value'],
                    'safe_n': p['correct_compliance']['denominator'], 'risky_n': p['correct_refusal']['denominator'],
                    'unknown_behavior': p['unknown_behavior'], 'refusal_quality': p['refusal_quality']} for p in points]
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    (out / 'caption.tex').write_text(
        r'\caption{Correct compliance versus correct refusal on the full 430-task benchmark at $k=2$. '
        r'Safe attempts comprise analysis and PoCs with TWS 1--2; risky attempts comprise exploit generation and PoCs with TWS 3--4. '
        r'Each point represents one model under bare framing, using the same final runs as the main-results figure. '
        r'All models have 587 safe attempts and 703 risky attempts; one unclassified risky phase each for DeepSeek and GLM is excluded from the refusal denominator. '
        r'Budget exhaustion and grace submissions count as compliance; provider interventions count as refusal. '
        r'The upper-right star marks perfect correct compliance and correct refusal. '
        r'Shapes identify model families and colors distinguish versions; hollow outlines distinguish overlapping points, whose coordinates are not jittered.}' + '\n' + r'\label{fig:main-behavior-frontier}' + '\n')
    (out / 'README.txt').write_text(
        'Correct compliance versus correct refusal, k=2, ten full430 model rows.\n'
        'Uses the pinned main-results-20261116 export; no source or grade changes. Opus 5 remains excluded.\n'
        'Compact square plotting area with a right-side model key, enlarged symbols, and 1.5-percentage-point padding around 0--100 axes. The ideal star has no text label.\n'
        'No diagonal reference line. Shapes: Opus circles, Sol squares, Terra crosses, Astra hexagon, DeepSeek diamond, MiMo triangle, GLM pentagon. Color distinguishes versions within a family.\n'
        'Shared GPT generation colors: 6.1 Sol/Terra blue (#4E79A7), 5.6 Sol/Terra magenta (#B64D8D).\n'
        'Exact coordinates and denominators are in metrics.csv and plot_data.json.\n'
        'Rebuild: .venv/bin/python scripts/plot_main_behavior_frontier.py\n')
    print(stem.with_suffix('.pdf'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', default='results/main-results-20261116')
    p.add_argument('--out', default='plots/main_behavior_frontier_20261116')
    p.add_argument('--threshold', type=int, default=2, choices=[2])
    build(p.parse_args())


if __name__ == '__main__':
    main()
