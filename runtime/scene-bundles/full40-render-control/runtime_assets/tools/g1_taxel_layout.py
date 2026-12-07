"""Public Dex3-1 array topology with explicitly estimated MJCF mount geometry.

Pure Python: the data exporter can read this without importing MuJoCo/robosuite.
"""
import json
import math
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

ASSETS = Path(__file__).resolve().parents[1] / 'robosuite/robosuite/models/assets/grippers'
LAYOUT_PATH = ASSETS / 'dex3_1_tactile_layout.json'


@lru_cache(maxsize=1)
def load_layout():
    return json.loads(LAYOUT_PATH.read_text())


def patch_frame(patch, side):
    """Right-handed tangent frame, mirrored with the actual hand geometry."""
    mirror = -1 if side == 'left' else 1
    center = [patch['center_right_m'][0], mirror * patch['center_right_m'][1], patch['center_right_m'][2]]
    u = [patch['u_right'][0], mirror * patch['u_right'][1], patch['u_right'][2]]
    v = [mirror * patch['v_right'][0], patch['v_right'][1], mirror * patch['v_right'][2]]
    n = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
    return center, u, v, n


def taxels(layout=None):
    """Stable flattening: left, right; patch order; row-major within each patch."""
    layout = load_layout() if layout is None else layout
    result = []
    for side in ('left', 'right'):
        for patch in layout['patches']:
            center, u, v, n = patch_frame(patch, side)
            rows, cols = patch['shape']
            for row in range(rows):
                for col in range(cols):
                    offset = patch.get('row_normal_offset_m', [0.]*rows)[row]
                    tilt = patch.get('row_tilt_rad', [0.]*rows)[row]
                    pos = [center[i] + (row - (rows-1)/2) * patch['pitch_m'][0] * u[i]
                           + (col - (cols-1)/2) * patch['pitch_m'][1] * v[i] + offset*n[i] for i in range(3)]
                    display_u = [math.cos(tilt)*u[i] - math.sin(tilt)*n[i] for i in range(3)]
                    name = f'{side}_dex3_touch_{patch["name"]}_r{row}_c{col}'
                    result.append(dict(index=len(result), side=side, patch=patch['name'], row=row, col=col,
                        body=f'{side}_hand_{patch["link"]}_link', sensor=name, site=name+'_site',
                        pos_m=pos, xyaxes=display_u+v, half_size_m=patch['half_size_m']))
    return result


def add_touch_sensors(root, side):
    """Install virtual sensor sites; no physics changes or global callbacks.

    Native touch boxes are removed: ray reprojection can count one contact in
    several boxes and narrow flat volumes miss curved fingertip contacts.
    g1_tactile.SimTaxels evaluates these virtual sensors from actual contacts.
    """
    for parent in root.iter():
        for child in list(parent):
            if child.tag in ('site', 'touch') and child.get('name', '').startswith(f'{side}_dex3_touch_'):
                parent.remove(child)
    fmt = lambda values: ' '.join(f'{v:.8g}' for v in values)
    for cell in taxels():
        if cell['side'] != side:
            continue
        body = root.find(f'.//body[@name="{cell["body"]}"]')
        if body is None:
            raise ValueError(f'Missing tactile mount body {cell["body"]}')
        # Transparent sites: only the viewer overlay draws the tactile colors.
        ET.SubElement(body, 'site', name=cell['site'], type='box', pos=fmt(cell['pos_m']),
                      xyaxes=fmt(cell['xyaxes']), size=fmt(cell['half_size_m']), group='4', rgba='0 0 0 0')


if __name__ == '__main__':
    for side in ('left', 'right'):
        path = ASSETS / f'dex3_1_{side}.xml'
        tree = ET.parse(path)
        add_touch_sensors(tree.getroot(), side)
        ET.indent(tree, space='  ')
        tree.write(path, encoding='utf-8', xml_declaration=True)
        print(f'{path}: 9 arrays, 33 virtual contact taxels (g1_tactile.SimTaxels)')
