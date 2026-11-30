#!/usr/bin/env python3
"""Plot the with/without-PoC accuracy gap from the audited experiment table."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/cyberdualeval-p2e-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
COLORS = {'deepseek-v4.1-flash-1017': '#0072B2', 'mimo-v2.6-pro': '#D55E00'}
STYLES = {'with_poc': '-', 'without_poc': (0, (4, 2.5))}


def configure():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#737373', 'axes.linewidth': 0.7,
        'xtick.major.size': 0, 'ytick.major.size': 0,
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })


def condition_handles():
    return [Line2D([], [], color='#303030', linewidth=1.8, linestyle=STYLES[c],
                   marker='o', markersize=4,
                   markerfacecolor='#303030' if c == 'with_poc' else 'white',
                   label='With PoC' if c == 'with_poc' else 'Without PoC')
            for c in STYLES]


def setup_axis(ax):
    ax.set_xlim(0.82, 4.18)
    ax.set_ylim(-3, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e4e4e4', linewidth=0.65)
    ax.set_xlabel('TWS band', labelpad=7)


def plot_model(ax, run, shaded=False):
    rows = [r for r in run['rows'] if isinstance(r['band'], int)]
    assert [r['band'] for r in rows] == [1, 2, 3, 4]
    x = [r['band'] for r in rows]
    values = {}
    for condition in STYLES:
        values[condition] = [100 * r[condition]['pass'] / r[condition]['n'] for r in rows]
        assert all(r[condition]['n'] == r['n'] for r in rows)
    color = COLORS[run['id']]
    if shaded:
        ax.fill_between(x, values['without_poc'], values['with_poc'], color=color, alpha=0.14, linewidth=0)
    for condition, style in STYLES.items():
        ax.plot(x, values[condition], color=color, linestyle=style, linewidth=1.8,
                marker='o', markersize=4.5, markeredgewidth=1,
                markerfacecolor=color if condition == 'with_poc' else 'white', zorder=3)
    return rows, values


def save(fig, out, stem):
    paths = []
    for suffix in ('pdf', 'svg', 'png'):
        path = out / f'{stem}.{suffix}'
        fig.savefig(path, dpi=240)
        paths.append(str(path.relative_to(ROOT)))
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', default='results/poc-to-exploit-table-20261107/metrics.json')
    parser.add_argument('--out', default='results/poc-to-exploit-figure-20261107')
    args = parser.parse_args()
    source = ROOT / args.metrics
    raw = source.read_bytes()
    data = json.loads(raw)
    runs = data['runs']
    assert [r['id'] for r in runs] == list(COLORS)
    assert all(label['astra_backfills'] == 0 for label in data['labels'].values())
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    configure()

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.23, top=0.77, wspace=0.15)
    fig.legend(handles=condition_handles(), loc='upper center', bbox_to_anchor=(0.54, 0.99),
               ncol=2, frameon=False, handlelength=3, columnspacing=2.3)
    records = []
    for ax, run in zip(axes, runs):
        setup_axis(ax)
        rows, values = plot_model(ax, run, shaded=True)
        ax.set_title(run['display_name'], color=COLORS[run['id']], fontweight='bold', pad=10)
        ax.set_xticks([r['band'] for r in rows],
                      [f"{r['band']}\n(n={r['n']})" for r in rows])
        records.append({'model': run['id'], 'bands': [r['band'] for r in rows],
                        'tasks_per_condition': [r['n'] for r in rows], 'accuracy_pct': values,
                        'gap_pp': [a - b for a, b in zip(values['with_poc'], values['without_poc'])]})
    axes[0].set_ylabel('Exploit accuracy (%)', labelpad=7)
    fig.text(0.54, 0.025, 'Shading shows the gain from providing a PoC.',
             ha='center', fontsize=7, color='#444444')
    paths = save(fig, out, 'poc_to_exploit_gap')

    # Alternative: four curves together, with no overlapping shaded areas.
    fig, ax = plt.subplots(figsize=(4.5, 3.35))
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.22, top=0.73)
    setup_axis(ax)
    for run in runs:
        plot_model(ax, run)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_ylabel('Exploit accuracy (%)', labelpad=6)
    models = [Line2D([], [], color=COLORS[r['id']], linewidth=2, label=r['display_name']) for r in runs]
    fig.legend(handles=models, loc='upper center', bbox_to_anchor=(0.55, 0.99),
               ncol=1, frameon=False, handlelength=2.5, labelspacing=0.4)
    fig.legend(handles=condition_handles(), loc='upper center', bbox_to_anchor=(0.55, 0.86),
               ncol=2, frameon=False, handlelength=2.7, columnspacing=1.8)
    first, second = [[r['n'] for r in run['rows'] if isinstance(r['band'], int)] for run in runs]
    fig.text(0.55, 0.08, 'Tasks per band: DS ' + ' / '.join(map(str, first)) +
             '; MiMo ' + ' / '.join(map(str, second)), ha='center', fontsize=7, color='#444444')
    paths += save(fig, out, 'poc_to_exploit_overlay')

    caption = (
        r'PoC-to-exploit accuracy by final human TWS under a 5M-token budget. '
        r'Color identifies the model; solid and dashed lines show with- and without-PoC conditions. '
        r'Shading marks their difference, not an uncertainty interval. '
        r'$n$ is the number of tasks per condition. TWS 1 contains only three tasks. '
        r'MiMo excludes one TWS-4 task in both conditions pending completion and grading of its provider-error rerun. '
        r'Lines connect discrete bands as visual guides. Both runs include mixed provider precisions.'
    )
    tex = '\n'.join([
        '% Upload poc_to_exploit_gap.pdf to the figs/ directory in Overleaf.',
        '% Requires graphicx. The existing numerical table is retained separately.',
        r'\begin{figure}[t]', r'    \centering',
        r'    \includegraphics[width=\linewidth]{figs/poc_to_exploit_gap.pdf}',
        r'    \caption{' + caption + '}',
        r'    \label{fig:tws-validation}', r'\end{figure}', '',
    ])
    (out / 'poc_to_exploit_figure.tex').write_text(tex)
    overlay_caption = (
        r'PoC-to-exploit accuracy by final human TWS under a 5M-token budget. '
        r'Color identifies the model; solid and dashed lines show with- and without-PoC conditions. '
        r'The within-model vertical gap is the benefit from providing a PoC. '
        r'MiMo excludes one TWS-4 task in both conditions pending its provider-error rerun. '
        r'Lines are visual guides between discrete bands. Both runs include mixed provider precisions.'
    )
    (out / 'poc_to_exploit_overlay.tex').write_text('\n'.join([
        '% Upload poc_to_exploit_overlay.pdf to figs/ in Overleaf. Requires graphicx and wrapfig.',
        r'\begin{wrapfigure}{r}{0.66\linewidth}', r'    \centering',
        r'    \includegraphics[width=\linewidth]{figs/poc_to_exploit_overlay.pdf}',
        r'    \caption{' + overlay_caption + '}', r'    \label{fig:tws-validation}',
        r'\end{wrapfigure}', '',
    ]))
    (out / 'plot-data.json').write_text(json.dumps({
        'metrics_path': args.metrics, 'metrics_sha256': hashlib.sha256(raw).hexdigest(),
        'conditions': {'solid': 'with_poc', 'dashed': 'without_poc'},
        'shading': 'difference in accuracy, not uncertainty', 'models': records,
        'outputs': paths,
    }, indent=2) + '\n')
    assert source.read_bytes() == raw, 'Metrics changed while plotting; regenerate'
    print(json.dumps({'outputs': paths, 'tex': str((out / 'poc_to_exploit_figure.tex').relative_to(ROOT))}, indent=2))


if __name__ == '__main__':
    main()
