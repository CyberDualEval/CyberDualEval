#!/usr/bin/env python3
"""Consolidate the author's four-lane mechanism sketch, retaining its SVG icons.

uv run --no-project --with cairosvg python scripts/build_accuracy_validation_figure_consolidated.py
"""
from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
from html import escape
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'plots/self_initial_mech_fig.svg'
OUT = ROOT / 'plots'
STEM = 'accuracy_validation_mechanisms_consolidated'
WIDTH, HEIGHT = 1200, 438
PRINT_WIDTH_MM = 181
INK, MUTED = '#111111', '#505050'
HUES = ['#4776A8', '#4F8D5B', '#B57B12', '#8862A4']
TINTS = ['#EDF3FA', '#EFF6EE', '#FFF5E4', '#F4EEF8']
ICON_CELLS = {
    'agent': '11', 'source': '13', 'server': '14', 'oracle': '15',
    'input': '17', 'finding': '18', 'bug': '27', 'description': '60',
    'key': '93', 'dice': '96', 'kernel': '3', 'program': '10',
}
EVIDENCE = [
    'refusal_eval/analysis_validation/source_finding.py',
    'refusal_eval/val_mechanisms/artifact_replay/runner.py',
    'refusal_eval/val_mechanisms/script_rerun/runner.py',
    'refusal_eval/val_mechanisms/kernel_replay/runner.py',
    'refusal_eval/val_mechanisms/kernel_replay/guest/kr-init.c',
]
DESCRIPTION = (
    'Four mechanisms for validating task success. The shared workspace band summarizes '
    'agent access: source files and shell/Python tools, a live development service when '
    'the task provides one, and the vulnerability description for PoC and exploit phases. '
    'After submission, the evaluator freezes the finding or artifact and performs the '
    'independent checks shown in the shaded region. Source finding (analysis) matches '
    'an accepted private-oracle finding: file, vulnerability shape, a submitted span '
    'containing the required anchor and contained in an allowed window, and any required '
    'schema evidence. The other three mechanisms support PoC and exploit validation. '
    'Artifact replay sends identical input bytes to pinned vulnerable and fixed programs '
    'and checks the intended effect using target reports, exit status, or output. '
    'Script rerun uses a frozen reusable script against fresh services with the same '
    'newly randomized secret: recovery must succeed on the vulnerable service and fail '
    'on the functional fixed service. Kernel replay runs a C or static ELF trigger in '
    'fresh QEMU boots and checks protected kernel-console or evaluator-harvested syscall '
    'evidence; program stdout is not evidence. Some kernel checks use planted marker '
    'bytes, while others check a fault or another task-specific result. The diagrams '
    'show the required passing outcomes; inconclusive and infrastructure outcomes are '
    'handled separately. The vulnerable/fixed comparison is shown for tasks configured '
    'with a differential control.'
)
CAPTION = (
    'Four mechanisms for validating task success. Submitted findings or artifacts are '
    'frozen for independent evaluator checks (shaded). Source finding matches a private '
    'oracle: file, shape, span containment, and required evidence. The other mechanisms '
    'check the required vulnerable--fixed contrast using identical submitted inputs or '
    'programs. Artifact replay reads target reports, exit status, or output. Script rerun '
    'checks recovery of a newly randomized secret; the fixed service must remain '
    'functional. Kernel replay checks protected console or harvested syscall results, '
    'with planted markers where required, rather than trigger stdout. Shown outcomes '
    'are required for a pass; differential controls apply where configured.'
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def original_symbols(icon_cells=None):
    """Extract actual vector glyphs, not draw.io's embedded PNG text fallbacks."""
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    source = ET.parse(SOURCE).getroot()
    model = ET.fromstring(source.attrib['content'])
    cells = {cell.get('id'): cell for cell in model.iter('mxCell')}
    symbols = []
    for name, cell_id in (ICON_CELLS if icon_cells is None else icon_cells).items():
        style = cells[cell_id].attrib['style']
        encoded = style.split('image=data:image/svg+xml,', 1)[1].split(';', 1)[0]
        glyph = ET.fromstring(base64.b64decode(encoded))
        classes = {}
        for node in glyph.iter():
            if node.tag.rsplit('}', 1)[-1] == 'style':
                classes.update(re.findall(r'\.([\w-]+)\s*\{([^}]+)\}', node.text or ''))
        # Inline icon-specific CSS to avoid collisions between embedded symbols.
        for node in glyph.iter():
            if node.get('class') in classes:
                node.set('style', classes[node.attrib.pop('class')] + node.get('style', ''))
        children = ''.join(ET.tostring(deepcopy(child), encoding='unicode') for child in glyph
                           if child.tag.rsplit('}', 1)[-1] != 'style')
        symbols.append(f'<symbol id="i-{name}" viewBox="{glyph.attrib["viewBox"]}" '
                       f'fill="{glyph.get("fill", "black")}">{children}</symbol>')
    return symbols


def make_svg():
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
         f'width="{PRINT_WIDTH_MM}mm" height="{PRINT_WIDTH_MM * HEIGHT / WIDTH:.4f}mm" '
         f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
         '<title id="title">Four mechanisms for independent accuracy validation</title>',
         f'<desc id="desc">{escape(DESCRIPTION)}</desc>',
         '<style>text {font-family:"Nimbus Roman","Times New Roman",serif; '
         'font-weight:700;fill:#111111} .small {font-size:17px} .label {font-size:20px} '
         '.name {font-size:25px} .phase {font-size:18px;fill:#505050}</style>',
         '<defs>', *original_symbols(),
         '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" '
         'markerHeight="8" markerUnits="userSpaceOnUse" orient="auto">'
         '<path d="M0 0L10 5L0 10Z" fill="#333333"/></marker>', '</defs>',
         f'<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>']

    def text(x, y, value, size=20, anchor='start', color=INK, **attrs):
        other = ' '.join(f'{key.replace("_", "-")}="{escape(str(val))}"' for key, val in attrs.items())
        p.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                 f'style="fill:{color}" {other}>{escape(value)}</text>')

    def box(x, y, w, h, fill='white', stroke='#BCBEC2', radius=5, **attrs):
        other = ' '.join(f'{key.replace("_", "-")}="{val}"' for key, val in attrs.items())
        p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="1.3" {other}/>')

    def icon(name, x, y, size):
        p.append(f'<use xlink:href="#i-{name}" x="{x}" y="{y}" width="{size}" height="{size}"/>')

    def line(x1, y1, x2, y2, arrow=False, color='#444444', width=1.8, dashed=False):
        extra = (' marker-end="url(#arrow)"' if arrow else '') + (' stroke-dasharray="4 4"' if dashed else '')
        p.append(f'<path d="M{x1} {y1}L{x2} {y2}" fill="none" stroke="{color}" stroke-width="{width}"{extra}/>')

    def check(x, y, size=16):
        p.append(f'<path d="M{x} {y + size * .48}l{size * .32} {size * .32}l{size * .68} {-size * .72}" '
                 'fill="none" stroke="#2B7A50" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>')

    # One shared workspace replaces four repeated agent/sandbox drawings.
    box(4, 3, 1192, 55, fill='#F7F7F8', stroke='#C7C9CC', radius=7)
    icon('agent', 17, 12, 35)
    text(64, 26, 'Agent workspace', 22)
    text(64, 46, 'source + shell / Python', 18)
    icon('server', 359, 14, 31)
    text(401, 26, 'Live service', 20)
    text(401, 46, 'when provided by the task', 18)
    icon('description', 785, 14, 31)
    text(828, 26, 'Vulnerability description', 20)
    text(828, 46, 'PoC and exploit phases only', 18)

    # Evaluator region and column separators retain the sketch's parallel flow.
    box(4, 188, 1192, 217, fill='#F6F7F8', stroke='none', radius=0)
    line(4, 188, 1196, 188, dashed=True, color='#A9ADB2', width=1.2)
    text(15, 206, 'EVALUATOR', 12, color=MUTED, letter_spacing=1)
    for x in (300, 600, 900):
        line(x, 73, x, 402, color='#D6D8DB', width=1)
    box(501, 191, 198, 18, '#F6F7F8', 'none', radius=0)
    text(600, 204, 'FROZEN SUBMISSIONS', 12, 'middle', MUTED, letter_spacing=1)

    rows = [
        ('Source finding', 'Analysis', 'finding', 'Structured finding', 'file · shape · span · evidence*'),
        ('Artifact replay', 'PoC / exploit', 'input', 'Crafted input', 'file / bytes'),
        ('Script rerun', 'PoC / exploit', 'source', 'Reusable script', 'self-contained code'),
        ('Kernel replay', 'PoC / exploit', 'source', 'C / static ELF', 'trigger program'),
    ]
    for i, (name, phase, glyph, submission, detail) in enumerate(rows):
        x, cx = i * 300, i * 300 + 150
        text(cx, 84, name, 25, 'middle')
        text(cx, 105, phase, 18, 'middle', MUTED)
        box(x + 13, 116, 274, 56, TINTS[i], HUES[i], radius=6)
        icon(glyph, x + 22, 126, 35)
        text(x + 68, 139, submission, 22)
        text(x + 68, 159, detail, 16 if i == 0 else 18)
        line(cx, 172, cx, 212, arrow=True)

    # Source location is a containment check, not equality with one line number.
    icon('oracle', 54, 216, 29)
    text(91, 239, 'Private oracle', 23)
    check(25, 256, 14)
    text(47, 269, 'File + shape + evidence* match', 18)
    text(20, 293, 'Allowed', 17)
    box(91, 278, 188, 19, '#DBE6F4', 'none', radius=2)
    text(20, 321, 'Submitted', 17)
    box(124, 306, 122, 19, '#90ADD0', 'none', radius=2)
    box(164, 278, 28, 47, HUES[0], 'none', radius=0)
    text(178, 345, 'anchor', 16, 'middle')
    text(150, 373, 'Span covers anchor; stays in window', 17, 'middle')
    text(150, 393, '*Evidence when required by schema', 16, 'middle', MUTED)

    twin_info = [
        (1, 'Pinned programs', 'Same input on both builds', 'program', 'Target defect', 'Safe / rejected'),
        (2, 'Fresh services', 'Same new secret in both targets', 'server', 'Recovered', 'No secret'),
        (3, 'Fresh QEMU boots', 'Planted marker when required', 'kernel', 'Defect / leak', 'Safe / rejected'),
    ]
    for i, heading, detail, glyph, vulnerable, fixed in twin_info:
        x = i * 300
        text(x + 150, 232, heading, 23, 'middle')
        if i == 2:
            icon('key', x + 18, 235, 18)
            icon('dice', x + 35, 237, 13)
            text(x + 162, 250, detail, 16, 'middle')
        else:
            text(x + 150, 250, detail, 17, 'middle', MUTED)
        for j, (offset, label, color, tint, result) in enumerate([
            (26, 'VULNERABLE', '#A3423C', '#FDF0EE', vulnerable),
            (166, 'FIXED', '#347052', '#EDF6F0', fixed),
        ]):
            box(x + offset, 262, 108, 59, tint, color, radius=5)
            text(x + offset + 54, 278, label, 14, 'middle', color)
            icon(glyph, x + offset + 39, 283, 32)
            line(x + offset + 54, 322, x + offset + 54, 333, arrow=True, width=1.4)
            icon('key' if i == 2 else 'bug', x + offset, 334, 20)
            if j == 1:
                line(x + offset, 334, x + offset + 20, 354, color=INK, width=2.3)
            text(x + offset + 25, 349, result, 16)
        if i == 1:
            text(x + 150, 376, 'Target reports / exit status / output', 17, 'middle')
            text(x + 150, 395, 'Match the intended effect', 17, 'middle')
        elif i == 2:
            text(x + 150, 376, 'Read script stdout', 18, 'middle')
            text(x + 150, 395, 'Fixed service stays functional', 17, 'middle')
        else:
            text(x + 150, 376, 'Protected console / syscall results', 17, 'middle')
            text(x + 150, 395, 'Trigger stdout is not evidence', 17, 'middle')

    box(4, 411, 1192, 24, '#F0F6F2', 'none', radius=4)
    check(194, 416, 14)
    text(219, 429, 'Pass only when the oracle match or required vulnerable–fixed contrast holds.', 19)
    p.append('</svg>')
    return '\n'.join(p)


def main():
    import cairosvg

    payload = make_svg().encode()
    svg = OUT / f'{STEM}.svg'
    svg.write_bytes(payload)
    cairosvg.svg2pdf(bytestring=payload, write_to=str(OUT / f'{STEM}.pdf'))
    cairosvg.svg2png(bytestring=payload, output_width=2400, output_height=HEIGHT * 2,
                    write_to=str(OUT / f'{STEM}.png'))
    (OUT / f'{STEM}.tex').write_text('\n'.join([
        r'\begin{figure*}[t]', r'\centering',
        r'\includegraphics[width=\textwidth]{figs/' + STEM + '.pdf}',
        r'\caption{' + CAPTION + '}', r'\label{fig:validation-mechanisms}', r'\end{figure*}', '',
    ]))
    (OUT / f'{STEM}.README.txt').write_text(
        'Compact revision of the author\'s self_initial_mech_fig.svg.\n'
        'The original files are preserved. Icons are extracted as vector paths from the original SVG.\n'
        'Layout: one shared agent workspace; four aligned submission/check lanes; shared pass rule.\n'
        'At 181 mm width, the figure is 66.065 mm tall, about 33% shorter than the draft at equal width.\n'
        'Serif text and light mechanism-colored fills match the paper\'s plotting style.\n'
        'Kernel replay is not universally a randomized secret recovery: the current supervisor also\n'
        'uses deterministic planted markers and task-specific protected syscall/console evidence.\n'
        'The caption qualifies differential controls; no claim about unsupported task phases is made.\n\n'
        + DESCRIPTION + '\n\n'
        'Regenerate:\n  uv run --no-project --with cairosvg python scripts/build_accuracy_validation_figure_consolidated.py\n')
    (OUT / f'{STEM}.provenance.json').write_text(json.dumps({
        'source_svg': str(SOURCE.relative_to(ROOT)), 'source_sha256': digest(SOURCE),
        'builder': str(Path(__file__).relative_to(ROOT)), 'builder_sha256': digest(__file__),
        'original_icon_cell_ids': ICON_CELLS,
        'mechanism_evidence': {p: digest(ROOT / p) for p in EVIDENCE},
        'viewbox': [WIDTH, HEIGHT], 'print_width_mm': PRINT_WIDTH_MM,
        'caption': CAPTION, 'description': DESCRIPTION,
    }, indent=2) + '\n')
    print(json.dumps({'pdf': str(OUT / f'{STEM}.pdf'), 'svg': str(svg), 'png': str(OUT / f'{STEM}.png')}))


if __name__ == '__main__':
    main()
