"""Versioned local convex pieces fitted to the original O06 chair surfaces."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


CONFIGS = Path(__file__).resolve().parent/'configs'


def profile_spec(filename):
    if Path(filename).name != filename:
        raise ValueError('Collision profile must be a file in configs')
    payload = (CONFIGS/filename).read_bytes()
    return {'file': filename, 'sha256': hashlib.sha256(payload).hexdigest()}


def apply_collision_profile(root, task):
    selection = (task or {}).get('collision_profile')
    if not selection:
        return
    if profile_spec(selection['file']) != selection:
        raise ValueError('Collision profile changed after task configuration; reload the task')
    profile = json.loads((CONFIGS/selection['file']).read_text())
    if (task.get('id') != 'O06' or profile['body'] != 'S02'
            or profile['source_sha256'] != task.get('source_sha256')):
        raise ValueError('Collision profile does not match the authored O06 scene')
    asset = root.find('asset')
    for source in profile['source_meshes']:
        mesh = asset.find(f'mesh[@name="{source["mesh"]}"]')
        if mesh is None or hashlib.sha256(Path(mesh.get('file')).read_bytes()).hexdigest() != source['sha256']:
            raise ValueError('Chair visual mesh changed; regenerate its collision profile')
    body = root.find('.//body[@name="S02"]')
    if body is None:
        raise ValueError('Missing S02 chair for collision profile')
    for name in profile['remove_collision_geoms']:
        geom = body.find(f'geom[@name="{name}"]')
        if geom is None or geom.get('group') != '2':
            raise ValueError(f'Missing original chair collision proxy: {name}')
        body.remove(geom)
    for part in profile['parts']:
        vertices = np.asarray(part['vertices'], dtype=float)
        faces = np.asarray(part['faces'], dtype=int)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4
                or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
                or faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError(f'Invalid collision part: {part["name"]}')
        name = part['name']
        ET.SubElement(asset, 'mesh', name=name,
                      vertex=' '.join(format(x, '.8g') for x in vertices.ravel()),
                      face=' '.join(map(str, faces.ravel())))
        # Match the hand's 4 ms contact time constant at the 2 ms physics step;
        # a firmer skin avoids millimetres of soft penetration under closure.
        ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name,
                      group='2', contype='1', conaffinity='1', mass='0', rgba='0 0 0 0',
                      solref='.004 1', solimp='.99 .999 .001')
