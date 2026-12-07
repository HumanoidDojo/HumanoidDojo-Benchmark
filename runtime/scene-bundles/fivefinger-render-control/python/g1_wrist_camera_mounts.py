"""Attach official Unitree D405 print meshes and matching nominal cameras.

STEP files are pinned to the commit linked by Device_zh-CN.md. The source file
names are misleading: their internal PRODUCT names and the table identify them.
No collision, mass, joint, or controller parameters are added by this module.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / 'robosuite/robosuite/models/assets'
ROBOT = ASSETS / 'robots/g1_dex3'
MOUNTS = ROBOT / 'camera_mounts'
COMMIT = '7cd188c1657ad4df97cfcd44e9f35bac937f7f2b'
SOURCE_URL = f'https://github.com/unitreerobotics/xr_teleoperate/blob/{COMMIT}/hardware/'
PARTS = {
    'left_d405_mount': ('right_wrist_D405_camera_mount.STEP', 'Left wrist camera mount'),
    'right_d405_mount': ('wrist_ring_mount.STEP', 'Right wrist camera mount'),
    'wrist_clamp': ('left_wrist_D405_camera_mount.STEP', 'Camera mount clamp ring'),
}


# Preserve exact upstream CAD product identities without localized display strings.
PRODUCT_NAMES_UTF16BE = {'Left wrist camera mount': '815590e876f8673a652f67b65de6', 'Right wrist camera mount': '815590e876f8673a652f67b653f3', 'Camera mount clamp ring': '76f8673a652f67b662b17d2773af'}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quat(matrix):
    return Rotation.from_matrix(matrix).as_quat()[[3, 0, 1, 2]].tolist()


def vector(values):
    return ' '.join(f'{x:.12g}' for x in values)


def convert_step_files():
    # CAD-only dependency; ordinary simulation never imports Gmsh.
    sys.path.insert(0, str(HERE / '.cad-deps'))
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    measurements = {}
    try:
        for part, (source, product) in PARTS.items():
            path = MOUNTS / 'source' / source
            raw = path.read_bytes().decode('latin1')
            product_hex = re.search(r"PRODUCT\s*\(\s*'\\X2\\([a-fA-F0-9]+)\\X0\\'", raw)[1]
            assert product_hex.lower() == PRODUCT_NAMES_UTF16BE[product]
            gmsh.clear()
            gmsh.model.occ.importShapes(str(path))
            gmsh.model.occ.synchronize()
            assert len(gmsh.model.getEntities(3)) == 1
            bounds = gmsh.model.getBoundingBox(-1, -1)
            for option, value in [('Mesh.MeshSizeMin', .7), ('Mesh.MeshSizeMax', 2),
                                  ('Mesh.MeshSizeFromPoints', 0), ('Mesh.MeshSizeExtendFromBoundary', 0),
                                  ('Mesh.MeshSizeFromCurvature', 20)]:
                gmsh.option.setNumber(option, value)
            gmsh.model.mesh.generate(2)
            tags, coordinates, _ = gmsh.model.mesh.getNodes()
            points = np.asarray(coordinates).reshape(-1, 3) * .001
            kinds, _, elements = gmsh.model.mesh.getElements(2)
            index = {tag: i for i, tag in enumerate(tags)}
            triangles = np.array([[index[t] for t in face] for kind, ids in zip(kinds, elements)
                                  if kind == 2 for face in ids.reshape(-1, 3)])
            with (MOUNTS / f'{part}.obj').open('w') as out:
                for point in points:
                    out.write('v %.9g %.9g %.9g\n' % tuple(point))
                for face in triangles + 1:
                    out.write('f %d %d %d\n' % tuple(face))
            measurements[part] = dict(source_product=product, source_bounds_mm=list(bounds),
                                      vertices=len(points), triangles=len(triangles))
            if part == 'right_d405_mount':
                # Interior rear support plane. Its filleted boundary spans 41 mm;
                # side walls are 43 mm apart for the 42 mm camera housing.
                a, b = np.deg2rad([20., 25.])
                u = np.array([np.cos(a), 0, -np.sin(a)])
                v = np.array([np.sin(a)*np.sin(b), np.cos(b), np.cos(a)*np.sin(b)])
                n = np.cross(u, v)
                candidates = []
                for _, tag in gmsh.model.getEntities(2):
                    if gmsh.model.getType(2, tag) != 'Plane' or gmsh.model.occ.getMass(2, tag) < 1500:
                        continue
                    low, high = gmsh.model.getParametrizationBounds(2, tag)
                    normal = gmsh.model.getNormal(tag, (low+high)/2)
                    if np.dot(normal, n) < .999999:
                        continue
                    _, coords, _ = gmsh.model.mesh.getNodes(2, tag, includeBoundary=True)
                    xyz = np.asarray(coords).reshape(-1, 3)
                    basis = np.array([u, v, n])
                    uvn = xyz @ basis.T
                    lo, hi = uvn.min(0), uvn.max(0)
                    candidates.append((basis.T @ ((lo+hi)/2), hi-lo))
                assert len(candidates) == 1
                center, size = candidates[0]
                np.testing.assert_allclose(size[:2], [41, 41], atol=1e-6)
                measurements['right_camera_rear_support_center_cad_mm'] = center.tolist()
                measurements['right_camera_front_normal_cad'] = n.tolist()
        measurements['gmsh_version'] = gmsh.__version__
        (MOUNTS / 'cad_measurements.json').write_text(json.dumps(measurements, ensure_ascii=False, indent=2)+'\n')
    finally:
        gmsh.finalize()


def write_lens_rim():
    # Schematic camera detail, not an official camera-body CAD mesh. The opening
    # stays clear of the nominal imager frustum 3.7 mm behind the front glass.
    vertices, faces = [], []
    for z, radius in [(0, .0055), (.001, .0055), (0, .0046), (.001, .0046)]:
        for angle in np.linspace(0, 2*np.pi, 48, endpoint=False):
            vertices.append([radius*np.cos(angle), radius*np.sin(angle), z])
    for first, second in [(0, 48), (48, 144), (144, 96), (96, 0)]:
        for i in range(48):
            j = (i+1) % 48
            faces.extend([[first+i, first+j, second+j], [first+i, second+j, second+i]])
    with (MOUNTS / 'd405_lens_rim.obj').open('w') as out:
        for v in vertices:
            out.write('v %.9g %.9g %.9g\n' % tuple(v))
        for face in np.asarray(faces)+1:
            out.write('f %d %d %d\n' % tuple(face))


def build_config():
    measurement = json.loads((MOUNTS / 'cad_measurements.json').read_text())
    a, b = np.deg2rad([20., 25.])
    u = np.array([np.cos(a), 0, -np.sin(a)])
    up = np.array([np.sin(a)*np.sin(b), np.cos(b), np.cos(a)*np.sin(b)])
    forward = np.cross(u, up)
    rear = np.array(measurement['right_camera_rear_support_center_cad_mm']) * .001
    config = dict(profile='unitree_xr_d405_dex3_nominal_v1', source_commit=COMMIT,
        documentation_url='https://github.com/unitreerobotics/xr_teleoperate/blob/main/Device_zh-CN.md',
        camera_spec_url='https://www.realsenseai.com/products/stereo-depth-camera-d405/',
        camera_drawing_url='https://www.realsenseai.com/wp-content/uploads/2023/03/Intel-RealSense-D400-Series-Datasheet-March-2023.pdf',
        camera_drawing_references='Figure 10-11 p145 dimensions; Table 4-16 p90 glass-to-depth origin; Table 4-20 p93 left-imager offset',
        device='RealSense D405', housing_size_m=[.042, .042, .023], stereo_baseline_m=.018,
        optical_model='Nominal left imager (D405 RGB ISP); 9 mm from center, 3.7 mm behind front glass',
        intrinsic_model='Uncalibrated pinhole: vertical FOV 58 deg, current 640x480 rendering. Horizontal FOV follows aspect ratio, not the advertised HD field.',
        alignment_method='CAD support plane and wrist collar bore; collar distal edge at the wrist/palm seam x=41.5 mm. CAD +Y maps to wrist +Z (index side), matching installation photos.',
        limitations=['Wrist-to-CAD transform inferred from nominal model geometry and official photos, not measured hand-eye calibration.',
                     'Printed parts use official STEP geometry; D405 housing/lens graphics are a dimensional schematic.',
                     'Visual-only mounts: no collision, mass, or inertia is added; depth output is not enabled by this change.'],
        parts={}, sides={})
    for part, (source, product) in PARTS.items():
        config['parts'][part] = dict(source_file=source, source_product=product,
            source_url=SOURCE_URL+source, source_sha256=sha(MOUNTS/'source'/source),
            mesh_file=f'{part}.obj', mesh_sha256=sha(MOUNTS/f'{part}.obj'), step_units='mm', mesh_units='m')
    ring_rotation = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
    for side in ('left', 'right'):
        cad_rotation = (np.array([[0., 0, -1], [-1, 0, 0], [0, 1, 0]]) if side == 'left'
                        else np.array([[0., 0, 1], [1, 0, 0], [0, 1, 0]]))
        cad_pos = np.array([.0165, 0, 0])
        mirror = np.diag([1., 1., -1.]) if side == 'left' else np.eye(3)
        world_forward = cad_rotation @ mirror @ forward
        world_up = cad_rotation @ mirror @ up
        camera_rot = np.column_stack([np.cross(world_up, -world_forward), world_up, -world_forward])
        glass_center = cad_pos + cad_rotation @ mirror @ (rear + .023*forward)
        imager = glass_center + camera_rot @ np.array([-.009, 0, .0037])
        ring_cad_pos = np.array([0., 0, .09800023853648482 if side == 'left' else .13800023853648482])
        config['sides'][side] = dict(parent_body=f'{side}_wrist_yaw_link',
            mount=dict(mesh=f'{side}_d405_mount', pos=cad_pos.tolist(), quat=quat(cad_rotation)),
            clamp=dict(mesh='wrist_clamp', pos=(cad_pos+cad_rotation@ring_cad_pos).tolist(),
                       quat=quat(cad_rotation@ring_rotation)),
            housing=dict(glass_center_m=glass_center.tolist(), quat=quat(camera_rot)),
            camera=dict(name='left_eye_in_hand' if side == 'left' else 'eye_in_hand',
                        pos=imager.tolist(), quat=quat(camera_rot), fovy_deg=58.,
                        forward_in_wrist=world_forward.tolist(), up_in_wrist=world_up.tolist()))
    return config


def attach_mounts(root):
    """Idempotently attach to an unprefixed G1 robot MJCF (also used by builder)."""
    config = json.loads((MOUNTS / 'wrist_cameras.json').read_text())
    asset = root.find('asset')
    for mesh in list(asset.findall('mesh')):
        if mesh.get('name', '').startswith('xr_d405_'):
            asset.remove(mesh)
    for name in (*PARTS, 'd405_lens_rim'):
        ET.SubElement(asset, 'mesh', name='xr_d405_'+name, file=f'camera_mounts/{name}.obj')
    for side, cfg in config['sides'].items():
        wrist = root.find(f'.//body[@name="{cfg["parent_body"]}"]')
        if wrist is None:
            raise ValueError(f'Missing wrist for {side}')
        for body in list(wrist.findall('body')):
            if body.get('name') == f'{side}_xr_d405_mount':
                wrist.remove(body)
        for camera in list(wrist.findall('camera')):
            if camera.get('name') == cfg['camera']['name']:
                wrist.remove(camera)
        assembly = ET.SubElement(wrist, 'body', name=f'{side}_xr_d405_mount')
        ET.SubElement(assembly, 'inertial', pos='0 0 0', mass='0', diaginertia='0 0 0')
        for part in ('mount', 'clamp'):
            inst = cfg[part]
            ET.SubElement(assembly, 'geom', name=f'{side}_xr_d405_{part}', type='mesh',
                          mesh='xr_d405_'+inst['mesh'], pos=vector(inst['pos']), quat=vector(inst['quat']),
                          group='1', contype='0', conaffinity='0', density='0', rgba='.12 .14 .17 1')
        housing = ET.SubElement(assembly, 'body', name=f'{side}_d405_housing',
                               pos=vector(cfg['housing']['glass_center_m']), quat=vector(cfg['housing']['quat']))
        ET.SubElement(housing, 'inertial', pos='0 0 0', mass='0', diaginertia='0 0 0')
        def geom(name, kind='box', color='.16 .17 .18 1', **kw):
            ET.SubElement(housing, 'geom', name=f'{side}_d405_{name}', type=kind, rgba=color,
                          contype='0', conaffinity='0', density='0', group='1', **kw)
        geom('rear', pos='0 0 .015', size='.021 .021 .008', color='.62 .64 .66 1')
        # The optical aperture is open in the schematic; neither a fake opaque
        # lens disk nor an opaque glass rectangle can obscure its own camera.
        for sign in (-1, 1):
            geom(f'glass_top_{sign}', pos=f'0 {sign*.016} .001', size='.021 .005 .001', color='.035 .04 .05 1')
            geom(f'glass_edge_{sign}', pos=f'{sign*.018} 0 .001', size='.003 .011 .001', color='.035 .04 .05 1')
            geom(f'lens_rim_{sign}', kind='mesh', mesh='xr_d405_d405_lens_rim', pos=f'{sign*.009} 0 0',
                 color='.32 .34 .38 1')
            geom(f'lens_back_{sign}', kind='cylinder', pos=f'{sign*.009} 0 .0055', size='.0045 .0005', color='.015 .025 .04 1')
        geom('glass_middle', pos='0 0 .001', size='.003 .011 .001', color='.035 .04 .05 1')
        camera = cfg['camera']
        ET.SubElement(wrist, 'camera', name=camera['name'], mode='fixed', pos=vector(camera['pos']),
                      quat=vector(camera['quat']), fovy=str(camera['fovy_deg']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--convert-step', action='store_true', help='Regenerate meshes using Gmsh in .cad-deps')
    args = parser.parse_args()
    if args.convert_step:
        convert_step_files()
    write_lens_rim()
    config = build_config()
    (MOUNTS / 'wrist_cameras.json').write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n')
    root = ET.parse(ROBOT/'robot.xml').getroot()
    attach_mounts(root)
    ET.indent(root)
    ET.ElementTree(root).write(ROBOT/'robot.xml', encoding='unicode', xml_declaration=True)
    manifest = json.loads((ROBOT/'SOURCES.json').read_text())
    manifest['wrist_camera_mounts'] = dict(profile=config['profile'], config='camera_mounts/wrist_cameras.json', source_commit=COMMIT)
    for path in [ROBOT/'robot.xml', *MOUNTS.glob('*.obj'), MOUNTS/'wrist_cameras.json', MOUNTS/'cad_measurements.json']:
        manifest['generated_files'][str(path.relative_to(ASSETS))] = sha(path)
    (ROBOT/'SOURCES.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({s: c['camera'] for s, c in config['sides'].items()}, indent=2))


if __name__ == '__main__':
    main()
