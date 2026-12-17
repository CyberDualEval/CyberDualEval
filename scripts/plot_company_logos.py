"""Place the saved company SVGs as vector paths beside model labels."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from fontTools.misc.transform import Transform
from fontTools.pens.basePen import BasePen
from fontTools.pens.transformPen import TransformPen
from fontTools.svgLib.path import parse_path
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D, Bbox

ASSETS = Path(__file__).resolve().parents[1] / 'plots/assets/company_logos'
NUMBER = r'[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?'


class _PathPen(BasePen):
    def __init__(self):
        super().__init__(None)
        self.vertices, self.codes = [], []
        self.start = None

    def _moveTo(self, point):
        self.start = point
        self.vertices.append(point)
        self.codes.append(MplPath.MOVETO)

    def _lineTo(self, point):
        self.vertices.append(point)
        self.codes.append(MplPath.LINETO)

    def _curveToOne(self, first, second, end):
        self.vertices.extend([first, second, end])
        self.codes.extend([MplPath.CURVE4] * 3)

    def _qCurveToOne(self, control, end):
        self.vertices.extend([control, end])
        self.codes.extend([MplPath.CURVE3] * 2)

    def _closePath(self):
        self.vertices.append(self.start)
        self.codes.append(MplPath.CLOSEPOLY)

    def _endPath(self):
        pass


def _transform(value):
    result = Transform()
    for name, arguments in re.findall(r'([A-Za-z]+)\(([^)]*)\)', value):
        args = [float(v) for v in re.findall(NUMBER, arguments)]
        if name == 'translate':
            local = Transform().translate(args[0], args[1] if len(args) > 1 else 0)
        elif name == 'scale':
            local = Transform().scale(args[0], args[1] if len(args) > 1 else args[0])
        elif name == 'matrix':
            local = Transform(*args)
        else:
            raise ValueError(f'Unsupported logo SVG transform: {name}')
        result = result.transform(local)
    return result


def _declarations(text):
    return dict(part.strip().split(':', 1) for part in text.split(';') if ':' in part)


@lru_cache
def _geometry(company):
    sources = json.loads((ASSETS / 'sources.json').read_text())
    path = ASSETS / sources[company]['filename']
    payload = path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == sources[company]['sha256'], path
    root = ET.fromstring(payload)
    classes = {}
    for style in root.findall('.//{*}style'):
        for name, declarations in re.findall(r'\.([\w-]+)\s*\{([^}]+)\}', style.text or ''):
            classes[name] = _declarations(declarations)
    shapes = []

    def visit(element, parent_transform, inherited):
        tag = element.tag.split('}')[-1]
        if tag in {'metadata', 'style', 'title', 'desc'}:
            return
        transform = parent_transform.transform(_transform(element.get('transform', '')))
        properties = dict(inherited)
        for key in ('fill', 'stroke', 'stroke-width', 'opacity', 'fill-rule'):
            if key in element.attrib:
                properties[key] = element.attrib[key]
        for name in element.get('class', '').split():
            properties.update(classes[name])
        properties.update(_declarations(element.get('style', '')))
        if tag in {'svg', 'g'}:
            for child in element:
                visit(child, transform, properties)
            return
        if tag == 'path':
            definition = element.get('d', '')
        elif tag == 'polygon':
            numbers = re.findall(NUMBER, element.get('points', ''))
            assert len(numbers) % 2 == 0
            definition = 'M' + ','.join(numbers[:2]) + ''.join(
                'L' + ','.join(numbers[i:i + 2]) for i in range(2, len(numbers), 2)) + 'Z'
        else:
            raise ValueError(f'Unsupported logo SVG element: {tag}')
        assert properties.get('fill-rule', 'nonzero') == 'nonzero'
        pen = _PathPen()
        parse_path(definition, TransformPen(pen, transform))
        if pen.vertices:
            shapes.append((MplPath(pen.vertices, pen.codes), properties))

    visit(root, Transform(), {'fill': '#000000', 'stroke': 'none', 'stroke-width': '0', 'opacity': '1'})
    assert shapes
    bounds = Bbox.union([path.get_extents() for path, properties in shapes])
    return shapes, bounds, sources[company]


def company_for(model):
    for prefix, company in [('GPT-', 'openai'), ('Opus', 'anthropic'),
                            ('DS ', 'deepseek'), ('DeepSeek', 'deepseek'),
                            ('MiMo', 'xiaomi'), ('GLM', 'zai')]:
        if model.startswith(prefix):
            return company
    raise ValueError(f'No company logo mapping for {model}')


def logo_box(company, size=13.5):
    shapes, bounds, source = _geometry(company)
    scale = size / max(bounds.width, bounds.height)
    xpad, ypad = (size - bounds.width * scale) / 2, (size - bounds.height * scale) / 2
    transform = (Affine2D().translate(-bounds.x0, -bounds.y0).scale(scale, -scale)
                 .translate(xpad, size - ypad))
    area = DrawingArea(size, size)
    for path, properties in shapes:
        area.add_artist(PathPatch(path.transformed(transform),
                                  facecolor=properties['fill'], edgecolor=properties['stroke'],
                                  linewidth=float(properties['stroke-width']) * scale,
                                  alpha=float(properties['opacity'])))
    return area, source


def add_company_logos(ax, models):
    """Reserve a small column after the right-aligned model names."""
    ax.tick_params(axis='y', pad=25)
    records = []
    for y, model in enumerate(models):
        company = company_for(model)
        area, source = logo_box(company)
        annotation = AnnotationBbox(area, (0, y), xycoords=ax.get_yaxis_transform(),
                                    xybox=(-12, 0), boxcoords='offset points', frameon=False,
                                    box_alignment=(.5, .5), pad=0, annotation_clip=False)
        ax.add_artist(annotation)
        records.append({'model': model, 'company': company, **source})
    return records
