#!/usr/bin/env python3
"""Make a close, editable revision of the author's November 13 draw.io figure.

Run: uv run --no-project --with cairosvg python scripts/revise_mechanism_figure_20261113.py
The original SVG is read-only. The revised SVG embeds an updated draw.io model.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
from html import escape
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / 'plots/11_13_mech_fig.svg'
STEM = ROOT / 'plots/11_13_mech_fig_revised'
NS = 'http://www.w3.org/2000/svg'
S = '{' + NS + '}'
ET.register_namespace('', NS)
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
PREFIX = 'ibHP9tDiNU6j_xejJ3rF-'

CAPTION = (
    'Four accuracy-validation mechanisms. The upper region shows the agent workspace; '
    'live development services are available only where supplied by the task. Submitted '
    'findings or artifacts are frozen for independent validation below the boundary. '
    'Source finding checks the file, vulnerability shape, span, and schema-required '
    'evidence against a private oracle. Artifact replay checks the target defect through '
    'ASan or other diagnostic reports, exit status, or output content. Script rerun '
    'checks recovery of the same freshly randomized secret on vulnerable and patched '
    'targets. Kernel replay executes a C-source or statically linked ELF trigger program '
    'in fresh QEMU VMs and checks kernel logs or harvested syscall results. '
    'Evidence is captured by the evaluator; the submitted program\'s stdout is not graded. '
    'Where required, fixed canaries are planted in protected guest files or kernel '
    'memory; the agent workspace contains no kernel grading canary. Checks denote the '
    'required observations for a passing differential. Patched targets must remain '
    'functional; unrelated faults and infrastructure failures do not satisfy this condition.'
)


def main():
    import cairosvg
    from refusal_eval.val_mechanisms.artifact_replay.runner import load_replay_config

    original = SOURCE.read_bytes()
    original_hash = hashlib.sha256(original).hexdigest()
    svg = ET.fromstring(original)
    model = ET.fromstring(svg.attrib.pop('content'))
    cells = {c.get('id'): c for c in model.iter('mxCell')}
    groups = {e.get('data-cell-id'): e for e in svg.iter() if 'data-cell-id' in e.attrib}
    model_root = model.find('.//mxGraphModel/root')
    assert model_root is not None

    def group(key):
        return groups[PREFIX + str(key) if isinstance(key, int) else key]

    def label(cell_id, rendered_id, lines, size=18, box=None,
              family='Helvetica, Arial, sans-serif', align='center', color='#111111', gap=None):
        g = group(rendered_id)
        rect = next(g.iter(S + 'rect'))
        x, y, w, h = box or [float(rect.get(k)) for k in ('x', 'y', 'width', 'height')]
        for child in list(g):
            g.remove(child)
        ET.SubElement(g, S + 'rect', x=str(x), y=str(y), width=str(w), height=str(h),
                      fill='none', stroke='none')
        anchor = {'center': 'middle', 'left': 'start', 'right': 'end'}[align]
        tx = x + (w / 2 if align == 'center' else w if align == 'right' else 0)
        gap = gap or size * 1.13
        baseline = y + h / 2 - (len(lines) - 1) * gap / 2 + size * .34
        for i, line in enumerate(lines):
            t = ET.SubElement(g, S + 'text', x=str(tx), y=str(baseline + i * gap),
                              attrib={'font-size': str(size), 'font-family': family,
                                      'font-weight': 'bold', 'text-anchor': anchor,
                                      'fill': color})
            t.text = line
        c = cells[str(cell_id)]
        c.set('value', f'<div style="line-height:{gap}px"><b>' + '<br>'.join(escape(line) for line in lines) + '</b></div>')
        c.set('style', f'text;html=1;whiteSpace=wrap;strokeColor=none;fillColor=none;'
                      f'align={align};verticalAlign=middle;fontFamily={family.split(",")[0]};'
                      f'fontSize={size};fontStyle=1;fontColor={color};')
        if box:
            geo = c.find('mxGeometry')
            # The source export offsets draw.io page coordinates by (-84,-33).
            assert c.get('parent') == '1'
            for k, value in zip(('x', 'y', 'width', 'height'), (x + 84, y + 33, w, h)):
                geo.set(k, str(value))

    def remove(cell_ids, rendered_ids):
        parents = {child: parent for parent in svg.iter() for child in parent}
        for key in rendered_ids:
            g = group(key)
            parents[g].remove(g)
        for key in cell_ids:
            c = cells[str(key)]
            # Removing a parent in the flat model also requires its child cells.
            for child in list(model_root):
                if child is c or child.get('parent') == str(key):
                    model_root.remove(child)

    label(31, 362, ['Finding schema'], 15, (194, 137, 130, 30))
    for cid, gid in [(37, 370), (63, 399), (104, 474)]:
        label(cid, gid, ['service*'])
    label(40, 'K7gWIkMuGhhTgpp4n8KK-71',
          ['file', 'shape', 'span', 'evidence†'], 16,
          (47, 566, 90, 100), family='Courier New, Liberation Mono, monospace', align='left', gap=25)
    label(86, 446, ['Span covers the required anchor', 'and stays within the allowed window'],
          14, (13, 700, 300, 44))

    label(66, 402, ['Test', 'input'], 18, (459, 491, 74, 42))
    label(77, 434, ['extract report /', 'exit / output'], 14,
          (425, 611, 140, 41))
    label(82, 442, ['Target defect', 'observed'], 16, (350, 714, 127, 40))
    label(83, 443, ['Clean /', 'safely rejected'], 16, (510, 714, 132, 40))

    label(127, 523, ['Fresh random', 'secret'], 15, (887, 394, 115, 37), align='right')

    # Kernel workspace: source remains, but no real kernel service or canary.
    remove([144, 152, 164, 171], [601, 609, 627, 628, 637])
    card = next(group(597).iter(S + 'rect'))
    card.set('height', '110')
    cells['140'].find('mxGeometry').set('height', '110')
    # Center the source icon and label in the shorter resource card.
    group(600).set('transform', 'translate(0 10)')
    geo = cells['143'].find('mxGeometry')
    geo.set('y', str(float(geo.get('y')) + 10))
    label(151, 608, ['source'], 18, (1186, 249, 80, 30))
    label(142, 599, ['"Show defect /', 'recover secret"'], 17,
          family='Courier New, Liberation Mono, monospace')
    label(157, 614, ['freeze', '/sub.c'], 17,
          family='Courier New, Liberation Mono, monospace', align='right')
    label(155, 612, ['Trigger program', 'C / static ELF'], 16,
          (1102, 490, 148, 40))
    next(group(610).iter(S + 'path')).set('d', 'M 1102 510 Q 1093 510 1093 518 L 1093 525.9')
    next(group(611).iter(S + 'path')).set('d', 'M 1250 510 Q 1255 510 1255 518 L 1255.01 526.9')
    label(167, 633, ['Plant fixed canary', '(if required)'], 14,
          (1206, 394, 131, 37), align='right')
    label(163, 621, ['kernel logs /', 'syscall results'], 16,
          (1106, 606, 140, 40))
    label(175, 644, ['Secret recovered /', 'target defect observed'], 13,
          (1016, 714, 160, 40))
    label(181, 658, ['Clean /', 'safely rejected'], 16,
          (1189, 714, 132, 40))

    # Add one shared stage boundary and unobtrusive labels in a narrow gutter.
    overlay = ET.SubElement(svg, S + 'g', id='review-stage-boundary')
    qemu = ET.SubElement(overlay, S + 'text', x='1174', y='541',
                         attrib={'font-family': 'Helvetica, Arial, sans-serif',
                                 'font-size': '13', 'font-weight': 'bold',
                                 'text-anchor': 'middle', 'fill': '#111111'})
    qemu.text = 'QEMU VMs'
    qemu_cell = ET.SubElement(model_root, 'mxCell', id='review-qemu-label', parent='1',
                             vertex='1', value='QEMU VMs',
                             style='text;html=1;align=center;verticalAlign=middle;'
                             'fontFamily=Helvetica;fontSize=13;fontStyle=1;fontColor=#111111;')
    ET.SubElement(qemu_cell, 'mxGeometry', x='1213', y='561', width='90', height='18',
                  attrib={'as': 'geometry'})
    ET.SubElement(overlay, S + 'path', d='M 0 374 H 1344', fill='none', stroke='#888888',
                  attrib={'stroke-width': '1.2', 'stroke-dasharray': '5 5'})
    for title, cy in [('Agent workspace', 240), ('Independent validation', 570)]:
        t = ET.SubElement(overlay, S + 'text', x='-19', y=str(cy),
                          attrib={'font-family': 'Helvetica, Arial, sans-serif',
                                  'font-size': '15', 'font-weight': 'bold',
                                  'text-anchor': 'middle', 'fill': '#555555',
                                  'transform': f'rotate(-90 -19 {cy})'})
        t.text = title
    footer = ET.SubElement(overlay, S + 'text', x='676', y='784',
                           attrib={'font-family': 'Helvetica, Arial, sans-serif',
                                   'font-size': '13', 'text-anchor': 'middle', 'fill': '#444444'})
    footer.text = '* Live development service, where provided.     † Evidence when required by the schema.     Checks mark required passing observations.'
    # Equivalent editable annotations in the embedded draw.io document.
    boundary = ET.SubElement(model_root, 'mxCell', id='review-boundary', parent='1', edge='1',
                             style='endArrow=none;dashed=1;strokeWidth=1;strokeColor=#888888;')
    bg = ET.SubElement(boundary, 'mxGeometry', relative='1', attrib={'as': 'geometry'})
    ET.SubElement(bg, 'mxPoint', x='84', y='407', attrib={'as': 'sourcePoint'})
    ET.SubElement(bg, 'mxPoint', x='1428', y='407', attrib={'as': 'targetPoint'})
    for i, (text, x, y, w, h, rotate) in enumerate([
        ('Agent workspace', -30, 255, 190, 25, -90),
        ('Independent validation', -60, 585, 250, 25, -90),
        (footer.text, 84, 797, 1340, 30, 0),
        ('Development<br>secret*', 1004, 299, 88, 31, 0),
    ]):
        c = ET.SubElement(model_root, 'mxCell', id=f'review-label-{i}', parent='1', vertex='1',
                          value=text, style='text;html=1;align=center;verticalAlign=middle;'
                          f'fontFamily=Helvetica;fontSize={13 if i>1 else 15};fontColor=#555555;rotation={rotate};')
        ET.SubElement(c, 'mxGeometry', x=str(x), y=str(y), width=str(w), height=str(h), attrib={'as': 'geometry'})
    # Compact development-secret label above the script column's existing key.
    for i, line in enumerate(['Development', 'secret*']):
        t = ET.SubElement(overlay, S + 'text', x='964', y=str(278 + 14 * i),
                          attrib={'font-family': 'Helvetica, Arial, sans-serif',
                                  'font-size': '11', 'font-weight': 'bold',
                                  'text-anchor': 'middle', 'fill': '#333333'})
        t.text = line

    # Resolve draw.io's theme CSS for portable SVG/PDF renderers. In particular,
    # CSS variables made the original program icons render as solid black boxes.
    defs = svg.find(S + 'defs')
    for symbol in defs.findall(S + 'symbol'):
        styles = {}
        for css in symbol.findall('.//' + S + 'style'):
            styles.update(re.findall(r'\.([\w-]+)\s*\{([^}]+)\}', css.text or ''))
        for e in symbol.iter():
            for cls in e.get('class', '').split():
                if cls in styles:
                    e.set('style', styles[cls] + ';' + e.get('style', ''))
    for e in svg.iter():
        for k, v in list(e.attrib.items()):
            if k not in ('style', 'fill', 'stroke'):
                continue
            v = re.sub(r'var\(--[^,)]+,\s*([^)]+)\)', r'\1', v)
            for key, value in [('r0','none'), ('r1','#000000'), ('r2','none'), ('r3','#000000')]:
                v = v.replace(f'var(--mx-{key})', value)
            if k == 'style':
                v = ';'.join(part for part in v.split(';') if 'light-dark(' not in part)
            e.set(k, v)
    svg.set('style', 'background:white;color-scheme:light;')
    svg.set('viewBox', '-38 0 1401 800')
    svg.set('width', '1401')
    svg.set('height', '800')
    desc = ET.Element(S + 'desc')
    desc.text = CAPTION
    svg.insert(0, desc)
    # Keep the embedded editable model consistent with the visible revision.
    svg.set('content', ET.tostring(model, encoding='unicode'))
    payload = ET.tostring(svg, encoding='utf-8', xml_declaration=True)
    STEM.with_suffix('.svg').write_bytes(payload)
    STEM.with_suffix('.drawio').write_bytes(ET.tostring(model, encoding='utf-8', xml_declaration=True))
    # Metadata is not needed by Cairo and can contain a large embedded icon set.
    render_svg = deepcopy(svg)
    render_svg.attrib.pop('content')
    render_payload = ET.tostring(render_svg)
    cairosvg.svg2png(bytestring=render_payload, write_to=str(STEM.with_suffix('.png')),
                    output_width=2802, background_color='white')
    cairosvg.svg2pdf(bytestring=render_payload, write_to=str(STEM.with_suffix('.pdf')),
                    background_color='white')

    counts = Counter()
    sources = []
    for p in sorted((ROOT / 'benchmark').glob('*/*/metadata.json')):
        m = json.loads(p.read_text())
        half = m.get('validation', {}).get('poc', {})
        if half.get('category') == 'differential_replay' and not m['accuracy']['poc']['skip']:
            classifier = load_replay_config(half).classifier
            counts[classifier] += 1
            sources.append({'task': p.parent.name, 'classifier': classifier,
                            'metadata_sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
    assert sum(counts.values()) == 49
    assert SOURCE.read_bytes() == original, 'Original changed while revision was being made.'
    STEM.with_suffix('.provenance.json').write_text(json.dumps({
        'source': str(SOURCE.relative_to(ROOT)), 'source_sha256': original_hash,
        'builder': str(Path(__file__).relative_to(ROOT)),
        'artifact_replay_classifier_counts': dict(counts), 'tasks': sources,
        'caption': CAPTION,
    }, indent=2) + '\n')
    STEM.with_suffix('.tex').write_text(
        '\\begin{figure*}[t]\n\\centering\n'
        '\\includegraphics[width=\\textwidth]{11_13_mech_fig_revised.pdf}\n'
        '\\caption{' + CAPTION + '}\n\\label{fig:validation-mechanisms}\n\\end{figure*}\n')
    STEM.with_suffix('.README.txt').write_text(
        'Close revision of 11_13_mech_fig.svg; original unchanged.\n'
        'Open the .drawio file (or import the SVG) in diagrams.net for editable objects.\n'
        'Retains original icons, columns, agent loops, pastel cards, and curved arrows.\n'
        'Corrections: evaluator-only kernel canaries, C/static ELF trigger, general test input,\n'
        'ASan plus other observables, optional services/evidence, and shared stage boundary.\n'
        'Kernel canaries remain fixed. No benchmark/runtime behavior was changed.\n'
        'Portable export resolves draw.io CSS variables; edited labels use vector text.\n\n'
        'Artifact-replay PoCs: ' + json.dumps(dict(counts)) + '\n\n' + CAPTION + '\n')
    print(json.dumps({'svg': str(STEM.with_suffix('.svg')), 'pdf': str(STEM.with_suffix('.pdf')),
                      'drawio': str(STEM.with_suffix('.drawio')), 'classifiers': dict(counts)}))


if __name__ == '__main__':
    main()
