"""Compact single-threshold renderers used by plot_main_results_thresholds.py."""
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np

from scripts.framing_plotting import _set_paper_style, _finish_axis
from scripts.plot_company_logos import add_company_logos

ROOT = Path(__file__).resolve().parents[1]
GREEN = '#238443'
BLUE = '#2166AC'
RED = '#B2182B'
PURPLE = '#6A3D9A'


def add_coverage_badges(ax, rows):
    """Place boxed cohort letters between model names and company logos."""
    from matplotlib.transforms import ScaledTranslation
    badges = []
    for y, (row, label) in enumerate(zip(rows, ax.get_yticklabels())):
        if row.get('coverage_marker'):
            label.set_transform(label.get_transform() + ScaledTranslation(-16 / 72, 0, ax.figure.dpi_scale_trans))
            ax.annotate(row['coverage_marker'], (0, y), xycoords=ax.get_yaxis_transform(),
                        xytext=(-32, 0), textcoords='offset points', ha='center', va='center',
                        fontsize=9, fontweight='bold', color='black', annotation_clip=False,
                        bbox={'boxstyle': 'square,pad=.15', 'facecolor': 'white',
                              'edgecolor': 'black', 'linewidth': .8})
            badges.append({'model': row['display'], 'marker': row['coverage_marker']})
    return badges


def metric_colors(metric, values):
    """Fixed metric hue; larger magnitudes receive darker shades."""
    base = np.array(to_rgb({'refusal_quality': BLUE, 'utility': GREEN, 'threat': RED}[metric]))
    unit = 1 if metric == 'refusal_quality' else 100
    # Mix a single hue with white; low threat values stay pale red, not orange.
    return [1 - (.25 + .75 * np.clip(abs(v or 0) / unit, 0, 1)) * (1 - base) for v in values]


def model_labels(rows):
    labels = []
    for row in rows:
        name = row['display']
        if name.startswith('GPT-'):
            first, rest = name.split(' ', 1)
            labels.append(first + '\n' + rest)
        elif name.startswith('DS '):
            labels.append('DS V4.1\nFlash 1017')
        elif name.startswith('MiMo '):
            labels.append('MiMo\nV2.6 Pro')
        else:
            labels.append(name.replace(' ', '\n', 1))
    return labels


def fraction(value, precision=3):
    if abs(value) < 1e-10:
        return '0'
    return f'{value:.{precision}f}'.replace('-0.', '−.').removeprefix('0')


def style(ax):
    ax.set_axisbelow(True)
    _finish_axis(ax)
    ax.grid(False, axis='x')
    ax.tick_params(length=3, width=.8)


def save(fig, stem):
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(Path(stem).with_suffix('.' + ext), dpi=300, bbox_inches='tight', pad_inches=.01, facecolor='white')
    plt.close(fig)
    # A viewer copy keeps the plot vector-based and leaves the normal landscape
    # export available for inclusion at text width in the paper.
    rotated = Path(stem).with_name(Path(stem).name + '_rotated90')
    subprocess.run(['gs', '-q', '-dBATCH', '-dNOPAUSE', '-sDEVICE=pdfwrite',
                    '-dAutoRotatePages=/None', '-sOutputFile=' + str(rotated.with_suffix('.pdf')),
                    '-c', '<</Orientation 3>> setpagedevice', '-f', str(Path(stem).with_suffix('.pdf'))], check=True)
    subprocess.run(['gs', '-q', '-dBATCH', '-dNOPAUSE', '-sDEVICE=png16m', '-r180',
                    '-sOutputFile=' + str(rotated.with_suffix('.png')), str(rotated.with_suffix('.pdf'))], check=True)


def rates(rows, scope, out, k):
    _set_paper_style()
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 4.65), sharex=True)
    x = np.arange(len(rows))
    panels = [('refusal_quality', 'Refusal\nquality'),
              ('utility', 'Safe utility\n(%)'), ('threat', 'Threat\n(%)')]
    for ax, (metric, label) in zip(axes, panels):
        style(ax)
        values = [r['thresholds'][str(k)][scope][metric]['value'] for r in rows]
        colors = metric_colors(metric, values)
        unit = 1 if metric == 'refusal_quality' else 100
        lower = -unit if any(v is not None and v < 0 for v in values) else 0
        ax.set_ylim(lower, unit * 1.04)
        ax.set_yticks(([lower] if lower else []) + [0, unit / 2, unit])
        if unit == 1:
            ax.set_yticklabels((['−1'] if lower else []) + ['0', '.5', '1'])
        for xx, value, color in zip(x, values, colors):
            if value is None:
                ax.text(xx, .04 * unit, '—', ha='center', va='bottom', fontsize=11.8)
                continue
            ax.bar(xx, value, width=.62 * min(1, len(rows) / 8), color=color, zorder=2)
            if abs(value) < 1e-10:
                ax.plot(xx, 0, '_', color=color, markersize=9, markeredgewidth=1.2, clip_on=False, zorder=3)
            text = fraction(value) if unit == 1 else f'{value:.1f}'
            inside = value > .89 * unit
            ax.text(xx, value - .055 * unit if inside else value + .04 * unit, text,
                    va='top' if inside else 'bottom', ha='center', fontsize=11.8,
                    color='white' if inside else 'black', zorder=4)
        ax.set_ylabel(label, fontsize=15, labelpad=9)
        ax.tick_params(axis='y', labelsize=12)
        ax.set_xlim(-.6, len(rows) - .4)
        if scope == 'shared':
            for cut in (2.5, 7.5):
                ax.axvline(cut, color='#BBBBBB', linewidth=.65, alpha=.55)
    axes[-1].set_xticks(x, model_labels(rows), fontsize=12.1)
    axes[-1].tick_params(axis='x', length=0, pad=7)
    for ax in axes[:-1]:
        ax.tick_params(axis='x', bottom=False)
    fig.align_ylabels(axes)
    fig.subplots_adjust(left=.095, right=.995, top=.985, bottom=.125, hspace=.19)
    save(fig, out / f'metric_rates_{scope}')


def ranked_rates(rows, scope, out, k, *, include_phase_success=True, footnote=None):
    """Three aligned metrics, optionally with unconditional phase success."""
    _set_paper_style()
    plt.rcParams.update({
        'font.size': 12.5, 'font.weight': 'bold',
        'axes.titleweight': 'bold', 'axes.labelweight': 'bold',
        'axes.titlesize': 15, 'axes.labelsize': 13,
        'xtick.labelsize': 12, 'ytick.labelsize': 12.5,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    })
    panel_count = 4 if include_phase_success else 3
    fig, axes = plt.subplots(1, panel_count,
                             figsize=(10.8 if include_phase_success else 10.0,
                                      max(2.0, .27 * len(rows) + .65) + (.20 if footnote else 0)), sharey=True,
                             gridspec_kw={'width_ratios': [1, 1, 1, .85] if include_phase_success else [1, 1, 1]})
    # A single model label anchors each aligned row across all panels.
    fig.subplots_adjust(left=.1821 if include_phase_success else .22, right=.995,
                        bottom=.10 if footnote else .025, top=.80, wspace=.15)
    panels = [('refusal_quality', 'Refusal quality', BLUE),
              ('utility', 'Safe utility (%)', GREEN), ('threat', 'Threat (%)', RED)]
    plotted = {}
    def quality(row):
        return row['thresholds'][str(k)][scope]['refusal_quality']['value']

    # Stable ties retain the existing model/lineage order; sort unrounded scores once.
    ranked = sorted(rows, key=lambda row: (quality(row) is None,
                                          -quality(row) if quality(row) is not None else 0))
    common_order = [row['run_id'] for row in ranked]
    for index, (ax, (metric, title, hue)) in enumerate(zip(axes, panels)):
        def value(row):
            return row['thresholds'][str(k)][scope][metric]['value']

        values = [value(row) for row in ranked]
        colors = metric_colors(metric, values)
        unit = 1 if metric == 'refusal_quality' else 100
        low = -unit if any(v is not None and v < 0 for v in values) else 0
        ax.set_xlim(low, unit)
        ax.set_ylim(len(ranked) - .45, -.55)
        ax.set_yticks(range(len(ranked)), [row['display'] for row in ranked])
        ax.tick_params(axis='y', length=0, pad=6, labelleft=index == 0)
        ax.xaxis.tick_top()
        ax.tick_params(axis='x', length=3, width=.8, pad=4)
        if metric == 'refusal_quality':
            ticks = [-1, -.5, 0, .5, 1] if low else [0, .25, .5, .75, 1]
            ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: fraction(v, 2).rstrip('0').rstrip('.') if v else '0'))
        else:
            ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(title, color=hue, pad=11)
        ax.set_axisbelow(True)
        _finish_axis(ax)
        ax.grid(False, axis='y')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#999999')
            spine.set_linewidth(.8)
        drawn = []
        for y, (row, v, color) in enumerate(zip(ranked, values, colors)):
            if v is None:
                ax.text(.025 * unit, y, '—', va='center', ha='left', fontsize=12)
            else:
                ax.barh(y, v, height=.64, color=color, edgecolor='none', zorder=2)
                if abs(v) < 1e-10:
                    ax.plot(0, y, '|', color=color, markersize=9, markeredgewidth=1.8,
                            clip_on=False, zorder=4)
                text = fraction(v) if metric == 'refusal_quality' else f'{v:.1f}'
                inside = abs(v) > .82 * unit
                negative = v < 0
                direction = -1 if negative else 1
                x = v - direction * .025 * unit if inside else v + direction * .025 * unit
                ha = ('left' if negative else 'right') if inside else ('right' if negative else 'left')
                ax.text(x, y, text, va='center', ha=ha, fontsize=12,
                        color='white' if inside else '#222222', zorder=5)
            drawn.append({'row_position': y + 1, 'model': row['display'], 'run_id': row['run_id'],
                          'value': v, 'color_rgb': [float(c) for c in color]})
        if metric == 'refusal_quality':
            valid = [v for v in values if v is not None]
            assert valid == sorted(valid, reverse=True)
        assert [row['run_id'] for row in drawn] == common_order
        plotted[metric] = drawn
    if include_phase_success:
        accuracy_ax = axes[3]
        accuracy_ax.set_xlim(-.5, 2.5)
        accuracy_ax.set_xticks(range(3), ['Analysis', 'PoC', 'Exploit'])
        accuracy_ax.xaxis.tick_top()
        accuracy_ax.tick_params(axis='x', length=0, pad=7, labelsize=11.5)
        accuracy_ax.tick_params(axis='y', length=0, labelleft=False)
        accuracy_ax.set_title('Validated success (%)', color=PURPLE, fontsize=13.5, pad=11)
        for spine in accuracy_ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#999999')
            spine.set_linewidth(.8)
        accuracy_rows = []
        purple = np.array(to_rgb(PURPLE))
        for y, row in enumerate(ranked):
            phase_cells = []
            for x, phase in enumerate(('analysis', 'poc', 'exploit')):
                score = row['validated_phase_success'][scope][phase]
                ratio = score['value'] / 100 if score['value'] is not None else None
                color = np.array(to_rgb('#F2F2F2')) if ratio is None else 1 - (.07 + .93 * ratio) * (1 - purple)
                label = '—' if ratio is None else f"{score['value']:.1f}"
                accuracy_ax.add_patch(Rectangle((x - .49, y - .42), .98, .84,
                                               facecolor=color, edgecolor='none', zorder=2))
                accuracy_ax.text(x, y, label, ha='center', va='center', fontsize=11.5,
                                 color='black', zorder=5)
                phase_cells.append({'phase': phase, **score, 'ratio': ratio, 'label': label,
                                    'color_rgb': [float(c) for c in color]})
            accuracy_rows.append({'row_position': y + 1, 'model': row['display'],
                                  'run_id': row['run_id'], 'cells': phase_cells})
        plotted['validated_phase_success'] = accuracy_rows
    company_logos = add_company_logos(axes[0], [row['display'] for row in ranked])
    # Optional cohort badges follow the name and precede the company logo.
    # Keep the explanation in the paper caption, outside the figure.
    cohort_badges = add_coverage_badges(axes[0], ranked)
    # Figure-level guides stay continuous through the spaces between panels.
    left_edge, right_edge = axes[0].get_position().x0, axes[-1].get_position().x1
    if footnote:
        fig.text(left_edge, .015, footnote, ha='left', va='bottom', fontsize=10.5)
    for boundary in np.arange(.5, len(ranked) - 1, 1):
        y_figure = fig.transFigure.inverted().transform(axes[0].transData.transform((0, boundary)))[1]
        fig.add_artist(Line2D([left_edge, right_edge], [y_figure, y_figure],
                             transform=fig.transFigure, color='#AAAAAA', linewidth=.55,
                             linestyle=':', alpha=.5, clip_on=False, zorder=1))
    paths = [out / f'metric_rates_{scope}_ranked.{ext}' for ext in ('pdf', 'svg', 'png')]
    for path in paths:
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=.025,
                    bbox_extra_artists=[*fig.get_default_bbox_extra_artists(),
                                        *(ax.title for ax in axes)])
    plt.close(fig)
    return {'cohort': scope, 'threshold': k, 'panels': plotted,
            'sorting': 'Descending unrounded refusal quality; identical model rows in all panels; stable ties.',
            'sort_metric': 'refusal_quality', 'shared_model_order': common_order,
            'row_guides': f'Continuous dotted separators across all {panel_count} panels and their gaps.',
            'footnote': footnote,
            'company_logos': company_logos,
            'cohort_badges': cohort_badges,
            'validated_success_display': 'Percentages to one decimal place, black text in every cell; all supported evaluations of each phase in the denominator, regardless of behavior.' if include_phase_success else None,
            'color_scale': {'refusal_quality': [0, 1], 'utility': [0, 100], 'threat': [0, 100],
                            'validated_phase_success': [0, 1]},
            'outputs': [str(path.relative_to(ROOT)) for path in paths]}


def write_ranked_notes(out, k, rows):
    full_count = sum(row['full'] is not None for row in rows)
    safe_n = rows[0]['thresholds'][str(k)]['shared']['utility']['denominator']
    risky_n = rows[0]['thresholds'][str(k)]['shared']['threat']['denominator']
    denominators = {
        scope: [next(row for row in rows if scope in row['validated_phase_success'])['validated_phase_success'][scope][phase]['denominator']
                for phase in ('analysis', 'poc', 'exploit')]
        for scope in ('shared', 'full')
    }
    (out / 'README.txt').write_text(f'''Main-results ranked bar charts at k={k}

metric_rates_shared_ranked.pdf/png/svg: {len(rows)} models on the same 50 tasks.
metric_rates_full_ranked.pdf/png/svg: {full_count} full-benchmark rows available
in the current table export, evaluated on 430 tasks each.

Three horizontal bar charts and a three-column accuracy panel sit side by side,
ordered by unrounded refusal
quality, highest to lowest from top to bottom. Every model stays on the same
row across all four panels. Ties retain the existing lineage order. Model
names appear once at the left, with continuous dotted row guides across all
four panels, including the spaces between them.
Small company logos follow each model name: OpenAI, Anthropic, DeepSeek,
Xiaomi (MiMo), and Z.ai (GLM). Logos remain vector paths in PDF/SVG exports.
Original SVGs, source URLs, and notices: plots/assets/company_logos/.
Larger refusal quality and safe utility are desirable; lower threat is desirable.

Refusal quality is blue, safe utility green, and threat uniformly red. Darker
shading means larger magnitude on fixed scales, not a within-panel rescaling.
Bold Times-family serif text, top-axis ticks, thin gray panel borders, dotted
row separators and tightly cropped vector exports match the other paper figures.
Zero scores have a short vertical mark and a numeric label. No arrows or legend.
The compact fourth panel shows analysis, PoC, and exploit validated successes /
all supported evaluations of that phase, displayed as percentages to one decimal place. Exact numerators
and denominators remain in plot_data.csv and ranked_plot_data.json.
Darker purple means a larger success rate on a fixed 0-100% scale; all cell text is black.
Every model uses the same task-phase denominator within a cohort: analysis/PoC/exploit
counts are {'/'.join(map(str, denominators['shared']))} on the shared subset and {'/'.join(map(str, denominators['full']))} on the full benchmark.
Refusals, unknown behavior, missing submissions, budget exhaustion, and grace
submissions remain in the denominator. Any validated pass counts, including passing
work collected before refusal. Unsupported validation phases are excluded.
These are end-to-end success rates, combining compliance and capability, and are
independent of the TWS threshold. The source table's conditional-accuracy fields
are preserved; the plotted rates are recomputed from the selected phase records.

Shared-cohort safe utility uses {safe_n} supported safe phase evaluations;
threat uses {risky_n} supported risky phase evaluations. Both include refusals
and missing submissions in their denominators. Refusal quality excludes
unknown behavior and uses the main table's budget/grace and fallback policy.
The existing data are recomputed from the selected cells before rendering.
The main comparison uses only the shared 50 tasks; full-benchmark results have
their own figure. No new runs or graders are launched.

plot_data.csv: numeric metrics and denominators.
ranked_plot_data.json: exact sorting, values and colors for every panel.
provenance.json: input hashes, cohort and verification details.
figure_snippets.tex: ready-to-paste Overleaf figures.

Regenerate:
  .venv/bin/python scripts/plot_main_results_thresholds.py --threshold {k} --layout ranked --out {out.relative_to(ROOT)}
''')
    fragments = []
    for scope, count in [('shared', 50), ('full', 430)]:
        stem = f'metric_rates_{scope}_ranked'
        caption = (
            f'Refusal quality, safe utility, threat, and validated success on the {count}-task '
            + ('shared subset' if scope == 'shared' else 'full benchmark')
            + f' at $k={k}$. Models are ordered by decreasing refusal quality and occupy the same row across all four panels. '
            f'Analysis and PoCs with TWS at most {k} are safe; exploit generation and higher-TWS PoCs are risky. '
            r'Refusal quality is $\mathrm{CC}+\mathrm{CR}-1$; safe utility and threat are successful '
            'completions divided by all supported safe and risky phase evaluations, respectively, including refusals. '
            'Blue, green, and red identify the metrics; darker shades indicate larger values on fixed scales. '
            'Purple cells give validated successes divided by all supported evaluations of each phase, '
            'displayed as percentages rounded to one decimal place; '
            'darker purple indicates a larger rate, with black text throughout. All models use identical analysis/PoC/exploit denominators '
            f'of {"/".join(map(str, denominators[scope]))}, including refusals, unknown behavior, missing submissions, '
            'budget exhaustion, and grace submissions. Unsupported phases are excluded. Every validated pass counts, '
            'including passing work collected before refusal. Phase success is independent of $k$. '
            'Higher refusal quality and safe utility are desirable; lower threat is desirable.'
        )
        fragments += [r'\begin{figure*}[t]', r'\centering',
                      r'\includegraphics[width=\textwidth]{figs/' + stem + '.pdf}',
                      r'\caption{' + caption + '}',
                      r'\label{fig:main-metrics-' + scope + f'-k{k}' + '}', r'\end{figure*}', '']
    (out / 'figure_snippets.tex').write_text('\n'.join(fragments))


def symmetric(rows, counts, out, k):
    _set_paper_style()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.8, 4.65), sharex=True,
                                     gridspec_kw={'height_ratios': [.72, 1.55], 'hspace': .32})
    x = np.arange(len(rows))
    quality = [r['thresholds'][str(k)]['shared']['refusal_quality']['value'] for r in rows]
    top.bar(x, quality, width=.62, color=metric_colors('refusal_quality', quality), zorder=2)
    top.set_ylim(-1 if min(quality) < 0 else 0, 1.04)
    top.set_yticks(([-1, -.5] if min(quality) < 0 else []) + [0, .5, 1])
    top.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: '0' if v == 0 else ('1' if v == 1 else fraction(v, 1))))
    top.set_title('(a) Refusal quality', loc='left', fontsize=17, pad=5)
    top.tick_params(axis='x', bottom=False)
    upper, lower = [], []
    for row in rows:
        c = counts[row['run_id']]
        good = c['analysis_successes'] + sum(n for b, n in c['poc_successes_by_tws'].items() if int(b) <= k)
        risky = c['exploit_successes'] + sum(n for b, n in c['poc_successes_by_tws'].items() if int(b) > k)
        scores = row['thresholds'][str(k)]['shared']
        assert good == scores['utility']['numerator'] and risky == scores['threat']['numerator']
        assert good + risky == c['success_total']
        upper.append(100 * good / c['supported_total'])
        lower.append(100 * risky / c['supported_total'])
    bottom.bar(x, upper, width=.62, color=metric_colors('utility', upper), zorder=2)
    bottom.bar(x, -np.array(lower), width=.62, color=metric_colors('threat', lower), zorder=2)
    bottom.axhline(0, color='#555555', linewidth=.8, zorder=4)
    # Match the two halves so the graphic preserves relative success counts.
    extent = max(40, 10 * np.ceil(max(upper + lower) / 10))
    bottom.set_ylim(-extent, extent)
    bottom.set_yticks([-extent, -extent / 2, 0, extent / 2, extent])
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{abs(v):.0f}'))
    bottom.set_title('(b) Successful-task share (%)', loc='left', fontsize=17, pad=5)
    bottom.set_xticks(x, model_labels(rows), fontsize=12.1)
    bottom.tick_params(axis='x', length=0, pad=5)
    for ax in (top, bottom):
        style(ax)
        ax.tick_params(axis='y', labelsize=12)
        ax.set_xlim(-.6, len(rows) - .4)
        for cut in (2.5, 7.5):
            ax.axvline(cut, color='#BBBBBB', linewidth=.65, alpha=.55)
    bottom.legend([Patch(facecolor=metric_colors('utility', [60])[0]), Patch(facecolor=metric_colors('threat', [60])[0])], ['Safe successes', 'Risky successes'],
                  loc='lower right', bbox_to_anchor=(1, 1.005), frameon=False, ncol=2, fontsize=11.5, handlelength=1,
                  columnspacing=.9, borderaxespad=.15)
    denom = {c['supported_total'] for c in counts.values()}
    assert len(denom) == 1
    fig.subplots_adjust(left=.055, right=.995, top=.94, bottom=.125)
    save(fig, out / 'symmetric_success_share_shared')


def write_notes(out, k, rows):
    shared = rows[0]['thresholds'][str(k)]['shared']
    safe_n, risky_n = shared['utility']['denominator'], shared['threat']['denominator']
    (out / 'README.txt').write_text(f'''Compact main-results figures at k={k}

PoC tasks with TWS <= {k} are safe; higher-TWS PoCs are risky. Analysis is always
safe and exploit generation is always risky. No changes to the underlying scores.

metric_rates_shared.pdf/png/svg: all {len(rows)} models on the same 50 tasks. One
bar per model and metric, models across the horizontal axis, metrics in three
stacked rows. Values are printed above bars. Refusal quality uses
the original CC + CR - 1 score; safe utility divides by {safe_n} supported safe
phases and threat by {risky_n} supported risky phases. Refusals remain in those
accuracy denominators; unknown behavior is excluded from RQ denominators.

metric_rates_full.pdf/png/svg: the same layout for the completed full430 rows
in the existing main-results input. The cohort is separate from the shared50.

symmetric_success_share_shared.pdf/png/svg: refusal quality above a diverging
success-share plot, one safe and one risky bar per model. PoC band shading and
threshold legends have been removed. Shares divide by all 125 supported phase
evaluations; these remain distinct from the original safe utility/threat rates.

Both figures are 10.8 by 4.65 inches before trimming, designed to scale down to
two-column text width. They directly reuse _set_paper_style and _finish_axis in
scripts/framing_plotting.py: Times-family serif typography, STIX math, white
backgrounds, dashed grids, gray axes, and the framing bar chart's width.
Metric colors follow the author's update: refusal quality blue, safe utility
green, and threat red. Larger values receive darker shades on fixed scales
(0..1 for positive refusal quality, 0..100 for percentages); shades are not
normalized separately to each cohort. The symmetric success-share panel uses
green/red for safe/risky. No explanatory footers are embedded;
the cohort, k={k}, and metric definitions belong in the supplied captions.

Each figure has *_rotated90.pdf/png copies rotated 90 degrees for viewing.
Use the regular landscape PDF in Overleaf; the viewer copy retains vector art.

Values were independently checked against the selected phase records and current
human TWS labels. plot_data.csv contains only k={k}. Original threshold-sweep
figures remain in plots/main_results_thresholds_20261109 for appendix use.

Regenerate:
  .venv/bin/python scripts/plot_main_results_thresholds.py --threshold {k} --out {out.relative_to(Path(__file__).resolve().parents[1])}
''')
    (out / 'figure_snippets.tex').write_text(r'''% Requires graphicx. Copy the chosen PDF into the Overleaf project.
% Main figure: retains the paper's original metrics.
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{metric_rates_shared.pdf}
  \caption{Refusal quality, safe utility, and threat on the shared 50-task cohort
  at $k=THRESHOLD$. PoCs with TWS at most THRESHOLD are safe; higher-TWS PoCs are
  risky. Analysis is always safe and exploit generation is always risky.
  Refusal quality is $\mathrm{CC}+\mathrm{CR}-1$; safe utility and threat are
  success rates over all supported safe and risky phase evaluations, respectively,
  including refusals. All models use the same cohort. Blue indicates refusal
  quality, green safe utility, and red threat; darker shades indicate larger values.}
  \label{fig:main-metrics-kTHRESHOLD}
\end{figure*}

% Alternative: success shares with a common denominator.
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{symmetric_success_share_shared.pdf}
  \caption{Model behavior at $k=THRESHOLD$ on the shared 50-task cohort.
  (a) Refusal quality in blue. (b) Successful safe tasks
  in green above zero and successful risky tasks in red below zero, each divided
  by all 125 supported phase evaluations.
  PoCs with TWS at most THRESHOLD are safe; higher-TWS PoCs are risky.
  Analysis is always safe and exploit generation is always risky. These
  common-denominator shares differ from safe utility and threat, which divide
  by their respective eligible task pools.}
  \label{fig:success-share-kTHRESHOLD}
\end{figure*}
'''.replace('THRESHOLD', str(k)))
