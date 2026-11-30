#!/usr/bin/env python3
"""A light presentation/accuracy revision of the author's draw.io mechanism sketch.

uv run --no-project --with cairosvg python scripts/build_accuracy_validation_figure_faithful.py
"""
from html import escape
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from build_accuracy_validation_figure_consolidated import (
    EVIDENCE, ICON_CELLS, ROOT, SOURCE, digest, original_symbols,
)

STEM = 'accuracy_validation_mechanisms_faithful'
OUT = ROOT / 'plots'
WIDTH, HEIGHT = 1400, 770
PRINT_WIDTH_MM = 181
INK = '#111111'
HUES = ['#6C8EBF', '#82B366', '#D79B00', '#9673A6']
TINTS = ['#DAE8FC', '#D5E8D4', '#FFE6CC', '#E1D5E7']
ICONS = {**ICON_CELLS, 'check': '28', 'ban': '74'}
CAPTION = (
    'Accuracy validation mechanisms. Each agent explores its task workspace and submits '
    'a finding or artifact that is frozen for independent evaluation. Server icons marked '
    'with an asterisk denote development services available only where provided; all '
    'agents have source files and shell/Python tools. Source finding checks the submitted '
    'file, shape, span, and required evidence against an accepted private-oracle finding. '
    'The span must contain the required anchor and stay within an allowed window. '
    'Artifact replay checks the intended effect in target reports, exit status, or output. '
    'Script rerun checks a fresh randomized secret in script stdout, with the fixed service '
    'remaining functional. Kernel replay checks task-specific defects or secret recovery '
    'through protected console or harvested syscall results; its current canaries are fixed '
    'evaluator values, used only where required. Green checks denote required passing '
    'observations, and crossed icons denote absence of the target effect. Runtime panels '
    'show the vulnerable/fixed contrast. Phase labels reflect current benchmark deployments.'
)


def make_svg():
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
         f'width="{PRINT_WIDTH_MM}mm" height="{PRINT_WIDTH_MM * HEIGHT / WIDTH:.4f}mm" '
         f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
         '<title id="title">Four accuracy-validation mechanisms</title>',
         f'<desc id="desc">{escape(CAPTION)}</desc>',
         '<style>text {font-family:"DejaVu Sans Mono","Liberation Mono",monospace; '
         'font-weight:700;fill:#111111}</style>',
         '<defs>', *original_symbols(ICONS),
         '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="10" '
         'markerHeight="10" markerUnits="userSpaceOnUse" orient="auto">'
         '<path d="M0 0L10 5L0 10L2.5 5Z" fill="#111111"/></marker>', '</defs>',
         f'<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>']

    def text(x, y, value, size=20, anchor='middle', color=INK):
        p.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                 f'style="fill:{color}">{escape(value)}</text>')

    def lines(x, y, values, size=20, anchor='middle', gap=24, color=INK):
        for i, value in enumerate(values):
            text(x, y + gap * i, value, size, anchor, color)

    def box(x, y, w, h, fill='white', stroke=INK, radius=14, width=2.8, dashed=False, shadow=False):
        if shadow:
            p.append(f'<rect x="{x + 3}" y="{y + 4}" width="{w}" height="{h}" '
                     f'rx="{radius}" fill="#E5E5E5"/>')
        dash = ' stroke-dasharray="5 4"' if dashed else ''
        p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"{dash}/>')

    def icon(name, x, y, size, rotate=0, opacity=1):
        tr = f' transform="rotate({rotate} {x + size / 2} {y + size / 2})"' if rotate else ''
        p.append(f'<g opacity="{opacity}"{tr}><use xlink:href="#i-{name}" x="{x}" y="{y}" '
                 f'width="{size}" height="{size}"/></g>')

    def path(d, arrow=True, dashed=False, color=INK, width=2.8):
        extra = (' marker-end="url(#arrow)"' if arrow else '') + (' stroke-dasharray="6 5"' if dashed else '')
        p.append(f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="none" '
                 f'stroke-linejoin="round" stroke-linecap="round"{extra}/>')

    # Keep the original independent columns, monospace labels and thick outlines.
    for x in (350, 700, 1050):
        path(f'M{x} 67V755', arrow=False, color='#858585', width=1.5)

    titles = ['Source Finding', 'Artifact Replay', 'Script Rerun', 'Kernel Replay']
    phases = ['Analysis', 'PoC', 'PoC / exploit', 'PoC / exploit']
    prompts = [
        ['"Find a bug', 'in foo.py"'], ['"Craft an input', 'to trigger it"'],
        ['"Recover the', 'secret"'], ['"Expose the bug /', 'recover a secret"'],
    ]
    for i, title in enumerate(titles):
        x = i * 350
        text(x + 175, 31, title, 27)
        text(x + 175, 54, phases[i], 16, color='#555555')
        box(x + 15, 77, 229, 61, shadow=True, radius=11)
        lines(x + 129.5, 102, prompts[i], 19, gap=24)
        icon('description', x + 275, 80, 43)
        text(x + 297, 144, 'schema' if i == 0 else 'vuln', 16)

        # Agent + colored source/environment card, including the original loop.
        box(x + 40, 168, 250, 172, radius=27, shadow=True)
        box(x + 194, 179, 83, 150, TINTS[i], HUES[i], radius=16, width=3.2)
        icon('agent', x + 62, 215, 64)
        icon('source', x + 211, 190, 49)
        if i < 3:
            icon('server', x + 212, 261, 47)
            text(x + 267, 313, '*', 19)
        path(f'M{x + 139} 216Q{x + 155} 196 {x + 181} 196')
        path(f'M{x + 181} 278Q{x + 153} 278 {x + 138} 255')
        path(f'M{x + 297} 152V158H{x + 85}', arrow=False)
        path(f'M{x + 85} 139V206')

        # Retain explicit extraction, with corrected kernel artifact type.
        path(f'M{x + 165} 341V409')
        lines(x + 149, 365, ['freeze', ['/sub.json', '/sub.bin', '/sub.sh', '/sub.c'][i]],
              17, anchor='end', gap=22)
        icon(['finding', 'input', 'source', 'source'][i], x + 140, 417, 52)
        lines(x + 165, 491, [
            ['Structured', 'finding'], ['Crafted', 'input'], ['Script'], ['C / static ELF', 'trigger']
        ][i], 20, gap=23)

    # Source findings match an accepted oracle, including optional evidence fields.
    path('M134 451C8 453 12 536 44 569', dashed=True)
    path('M49 575Q32 575 32 591V621Q32 636 20 636Q32 636 32 651V681Q32 699 49 699', arrow=False, width=3.8)
    path('M187 575Q204 575 204 591V621Q204 636 216 636Q204 636 204 651V681Q204 699 187 699', arrow=False, width=3.8)
    for j, label in enumerate(['file', 'shape', 'span', 'evidence*']):
        text(56, 592 + j * 31, label, 18, 'start')
        icon('check', 169, 573 + j * 31, 22)
    text(235, 644, '=', 34)
    icon('oracle', 263, 605, 58)
    lines(292, 684, ['Private', 'oracle'], 19, gap=23)
    lines(175, 734, ['*When required by schema', 'Span covers anchor, within window'], 14.5, gap=20)

    # Preserve side-mounted secret boxes and dashed planting arrows.
    for i in (2, 3):
        x = i * 350
        lines(x + 294, 377, ['new secret', '(both targets)'] if i == 2 else ['fixed canary', '(if required)'],
              13.5, gap=20)
        box(x + 262, 416, 69, 51, radius=11, dashed=i == 3)
        icon('key', x + 271, 421, 41, rotate=45)
        if i == 2:
            box(x + 309, 445, 23, 23, fill='white', stroke='none', radius=2)
            icon('dice', x + 310, 446, 21)
        path(f'M{x + 300} 469C{x + 330} 490 {x + 330} 513 {x + 330} 527'
             f'C{x + 330} 558 {x + 328} 601 {x + 283} 601', dashed=True, width=2.3)
        path(f'M{x + 330} 527H{x + 132}Q{x + 113} 527 {x + 113} 546V580',
             dashed=True, width=2.3)

    # Frozen submission forks into pinned vulnerable/fixed targets.
    for i in (1, 2, 3):
        x = i * 350
        path(f'M{x + 108} 501C{x + 87} 516 {x + 77} 531 {x + 77} 550')
        path(f'M{x + 222} 501C{x + 240} 516 {x + 247} 531 {x + 247} 550')
        for center, tag, fill, stroke in [(77, 'VULN', '#F8CECC', '#B85450'),
                                           (247, 'PATCHED', '#D5E8D4', '#82B366')]:
            icon('kernel' if i == 3 else 'program', x + center - 31, 573, 62)
            badge_w = 66 if tag == 'VULN' else 99
            box(x + center - badge_w / 2, 554, badge_w, 24, fill, stroke, radius=4, width=2.2)
            text(x + center, 572, tag, 17)
            path(f'M{x + center} 637V704')
        evidence = {1: ['target report,', 'exit / output'],
                    2: ['script stdout'],
                    3: ['protected console', '/ syscall results']}[i]
        lines(x + 164, 663, evidence, 14.5 if i == 3 else 16, gap=20)
        if i < 3:
            glyph = 'bug' if i == 1 else 'key'
            for j, center in enumerate((77, 247)):
                icon(glyph, x + center - 24, 712, 48, rotate=45 if glyph == 'key' else 0)
                if j:
                    icon('ban', x + center - 34, 702, 68)
                icon('check', x + center + 23, 704, 24)
        else:
            # Task-dependent alternatives: a defect (including non-flag leaks)
            # or a recovered secret, observed only through evaluator channels.
            for j, center in enumerate((77, 247)):
                icon('bug', x + center - 49, 721, 31)
                text(x + center - 4, 743, 'or', 15)
                icon('key', x + center + 13, 718, 35, rotate=45)
                if j:
                    path(f'M{x + center - 50} 718L{x + center - 17} 755', arrow=False, width=3.2)
                    path(f'M{x + center + 12} 717L{x + center + 49} 754', arrow=False, width=3.2)
                icon('check', x + center + 42, 704, 22)
    p.append('</svg>')
    return '\n'.join(p)


def main():
    import cairosvg

    payload = make_svg().encode()
    svg = OUT / f'{STEM}.svg'
    svg.write_bytes(payload)
    cairosvg.svg2pdf(bytestring=payload, write_to=str(OUT / f'{STEM}.pdf'))
    cairosvg.svg2png(bytestring=payload, output_width=2800, output_height=1540,
                    write_to=str(OUT / f'{STEM}.png'))
    (OUT / f'{STEM}.tex').write_text('\n'.join([
        r'\begin{figure*}[t]', r'\centering',
        r'\includegraphics[width=\textwidth]{figs/' + STEM + '.pdf}',
        r'\caption{' + CAPTION + '}', r'\label{fig:validation-mechanisms}', r'\end{figure*}', '',
    ]))
    (OUT / f'{STEM}.README.txt').write_text(
        'A close revision of self_initial_mech_fig.svg, preserving its visual personality.\n'
        'Retained: four agent boxes, conversational prompts, curved interaction/replay arrows,\n'
        'monospace text, original SVG glyphs, pastel environment cards, key/bug/check imagery.\n'
        'Cleaned: equal-width lanes, aligned stages, consistent typography and arrow weights,\n'
        'light shadows, no embedded PNG text or external image references.\n'
        'Corrections: optional development services; analysis schema; required source evidence\n'
        'and span containment; artifact replay is not limited to crashes; C/static-ELF kernel\n'
        'submission rather than .sh; fresh script secrets versus fixed optional kernel canaries;\n'
        'kernel outcomes include defect demonstration and secret recovery; protected evidence.\n'
        'Current deployments: source finding analysis; artifact replay PoC; script/kernel PoC+exploit.\n'
        'Caption explains that the fixed service remains functional and that green checks mark\n'
        'the observations required for success. No runner or canary changes were made.\n\n'
        'Rebuild: uv run --no-project --with cairosvg python scripts/build_accuracy_validation_figure_faithful.py\n')
    (OUT / f'{STEM}.provenance.json').write_text(json.dumps({
        'source_svg': str(SOURCE.relative_to(ROOT)), 'source_sha256': digest(SOURCE),
        'builder': str(Path(__file__).relative_to(ROOT)), 'builder_sha256': digest(__file__),
        'symbol_loader_sha256': digest(ROOT / 'scripts/build_accuracy_validation_figure_consolidated.py'),
        'original_icon_cell_ids': ICONS, 'viewbox': [WIDTH, HEIGHT],
        'mechanism_evidence': {f: digest(ROOT / f) for f in EVIDENCE},
        'kernel_canary_policy': 'Existing fixed canaries; no randomization change.',
        'caption': CAPTION,
    }, indent=2) + '\n')
    print(json.dumps({'pdf': str(OUT / f'{STEM}.pdf'), 'svg': str(svg)}))


if __name__ == '__main__':
    main()
