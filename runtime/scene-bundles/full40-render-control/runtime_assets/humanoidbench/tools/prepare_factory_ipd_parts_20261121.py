"""Prepare licensed, unaltered IPD CAD surfaces and compound convex physics.

Run with .venv/bin/python after installing the pinned optional CAD dependencies
in tools/factory_cad_requirements.txt. The Blender authoring recipe consumes the
resulting JSON; it does not invent or rebuild the industrial part surfaces.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import trimesh
import coacd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'source/external/ipd'
OUT = ROOT/'asset_library/factory_ipd_parts'
OUT.mkdir(parents=True, exist_ok=True)
CONFIG = {
    8: {'name': 'hubbed_chain_sprocket', 'scale': 1.4,
        'rotation': [[1, 0, 0], [0, 0, -1], [0, 1, 0]], 'mass': .90},
    11: {'name': 'pneumatic_manifold', 'scale': 1.,
         'rotation': [[0, 0, 1], [1, 0, 0], [0, 1, 0]], 'mass': .92},
    20: {'name': 'bridge_mounting_bracket', 'scale': 1.,
         'rotation': [[1, 0, 0], [0, -1, 0], [0, 0, -1]], 'mass': .15},
}
PARAMETERS = {'threshold': .04, 'preprocess_mode': 'auto',
              'preprocess_resolution': 60, 'resolution': 3000,
              'mcts_nodes': 20, 'mcts_iterations': 100, 'mcts_max_depth': 3,
              'max_convex_hull': 80, 'merge': True, 'seed': 0}
selected = [int(v) for v in sys.argv[1:]] or list(CONFIG)
for number in selected:
    cfg = CONFIG[number]
    path = SOURCE/f'obj_{number:06d}.ply'
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    mesh = trimesh.load(path, process=False)
    # Surface positions are unchanged. Welding coincident CAD vertices is used
    # only by collision decomposition; the visual mesh retains its source data.
    vertices = np.asarray(mesh.vertices).copy()
    faces = np.asarray(mesh.faces).copy()
    collision = mesh.copy()
    collision.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=3)
    collision.fix_normals()
    hulls = coacd.run_coacd(coacd.Mesh(collision.vertices, collision.faces), **PARAMETERS)
    rotation = np.array(cfg['rotation'], dtype=float)
    factor = .001*cfg['scale']
    transformed = (vertices@rotation.T)*factor
    translation = np.array([-(transformed[:, 0].min()+transformed[:, 0].max())/2,
                            -(transformed[:, 1].min()+transformed[:, 1].max())/2,
                            -transformed[:, 2].min()])
    transformed += translation
    result = {'object_number': number, 'name': cfg['name'],
              'source_file': str(path.relative_to(ROOT)), 'source_sha256': source_hash,
              'source_units_mm_to_m': .001, 'uniform_scale': cfg['scale'],
              'flat_rotation_matrix': cfg['rotation'], 'flat_translation_m': translation.tolist(),
              'flat_dimensions_m': np.ptp(transformed, axis=0).tolist(),
              'flat_thickness_m': float(np.ptp(transformed[:, 2])), 'mass_kg': cfg['mass'],
              'vertices': transformed.tolist(), 'faces': faces.tolist(),
              'collision_method': 'CoACD 1.0.14 compound convex decomposition',
              'collision_parameters': PARAMETERS,
              'collision_input_watertight': bool(collision.is_watertight),
              'convex_hulls': [{'vertices': ((v@rotation.T)*factor+translation).tolist(),
                               'faces': f.tolist()} for v, f in hulls]}
    output = OUT/f'ipd_{number:06d}.json'
    output.write_text(json.dumps(result, separators=(',', ':')))
    print(number, 'prepared', len(hulls), 'convex hulls', result['flat_dimensions_m'], flush=True)

index = {'dataset': 'Intrinsic IPD', 'provenance': 'source/external/ipd/provenance.json',
         'license': 'CC-BY-4.0', 'optional_dependencies': 'tools/factory_cad_requirements.txt',
         'objects': {}}
for number in CONFIG:
    path = OUT/f'ipd_{number:06d}.json'
    if not path.exists():
        continue
    obj = json.loads(path.read_text())
    record = {k: v for k, v in obj.items() if k not in ('vertices', 'faces', 'convex_hulls')}
    record['convex_hulls'] = len(obj['convex_hulls'])
    record['asset_file'] = str(path.relative_to(ROOT))
    record['collision_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    index['objects'][str(number)] = record
(OUT/'index.json').write_text(json.dumps(index, indent=2))
