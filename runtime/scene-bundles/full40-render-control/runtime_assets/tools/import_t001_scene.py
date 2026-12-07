"""Import the six T001 MJCF variants, without executing bundled Python files.

Only the scene XML, referenced assets, metadata, previews and attribution are
installed. Historic expert rollouts and the bundled second G1 are not loaded.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import xml.etree.ElementTree as ET
import zipfile

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
DEST = HERE.parent / 'robocasa/robocasa/models/assets/scenes/imported/t001'
VARIANTS = [f'L{layout:02d}_{style}' for layout in (1, 2)
            for style in ('warm_wood', 'light_neutral', 'industrial')]


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def normalize(source, target):
    """Canonical radians + explicit inertias/defaults for robosuite merging.

Robosuite normally drops MJCF's unnamed defaults and infers mass from group 0
only. Materializing the original compiled values prevents that from changing
the imported scene's physics. Geometry groups are remapped for its viewer.
"""
    original = ET.parse(source).getroot()
    compatibility_bodies = []
    for body in original.findall('./worldbody//body'):
        geoms = body.findall('.//geom')
        if (geoms and all(g.get('mass') == '0' for g in geoms)
                and body.find('inertial') is None and not body.findall('.//joint')
                and not body.findall('.//freejoint')):
            # MuJoCo 3.3.1 rejects some purely visual, welded mesh bodies with
            # zero inferred mass. Explicit tiny inertias add no moving DOF.
            ET.SubElement(body, 'inertial', pos='0 0 0', mass='0.000001',
                          diaginertia='0.00000001 0.00000001 0.00000001')
            compatibility_bodies.append(body.attrib['name'])
    compatibility = target.with_name('compatibility.xml')
    ET.ElementTree(original).write(compatibility, encoding='unicode')
    model = mujoco.MjModel.from_xml_path(str(compatibility))
    # Keep the source decimal coordinates. mj_saveLastXML rounds values and
    # can measurably change the response at the doors' zero-clearance seams.
    root = original
    compiler = root.find('compiler')
    if compiler.get('angle', 'degree') == 'degree':
        for element in root.iter():
            for key in ('euler', 'axisangle'):
                if key not in element.attrib: continue
                values = np.fromstring(element.attrib[key], sep=' ')
                if key == 'euler': values = np.deg2rad(values)
                else: values[-1] = np.deg2rad(values[-1])
                element.set(key, ' '.join(format(v, '.17g') for v in values))
            if element.tag == 'joint' and element.get('type', 'hinge') == 'hinge':
                for key in ('range', 'ref', 'springref'):
                    if key in element.attrib:
                        values = np.deg2rad(np.fromstring(element.attrib[key], sep=' '))
                        element.set(key, ' '.join(format(v, '.17g') for v in values))
    compiler.set('angle', 'radian')
    # Capture inherited contact settings before MujocoXML strips defaults.
    geom_fields = ('friction', 'solref', 'solimp', 'contype', 'conaffinity',
                   'condim', 'priority', 'margin', 'gap', 'solmix')
    for geom in root.findall('./worldbody//geom'):
        idx = model.geom(geom.attrib['name']).id
        for key in geom_fields:
            value = np.asarray(getattr(model, 'geom_'+key)[idx])
            geom.set(key, ' '.join(format(v, '.17g') for v in value.reshape(-1)))
        group = int(model.geom_group[idx])
        # Source group 2 is collision-only; 3/5 are walls/ceiling hidden only
        # in its cutaway previews. All real surfaces must show in G1 cameras.
        geom.set('group', '0' if group == 2 else '1')
    for body in root.findall('./worldbody//body'):
        idx = model.body(body.attrib['name']).id
        if model.body_mass[idx] <= 0:
            continue
        inertial = body.find('inertial')
        if inertial is None:
            inertial = ET.Element('inertial'); body.insert(0, inertial)
        inertial.attrib.clear()
        for key, value in [('pos', model.body_ipos[idx]), ('quat', model.body_iquat[idx]),
                           ('mass', [model.body_mass[idx]]), ('diaginertia', model.body_inertia[idx])]:
            inertial.set(key, ' '.join(format(v, '.17g') for v in value))
    # An empty default is enough: all source defaults were geom attributes.
    default = root.find('default')
    if default is not None:
        if any(child.tag != 'geom' for child in default):
            raise ValueError('Unexpected source defaults; importer needs an explicit conversion')
        root.remove(default)
    root.find('compiler').set('inertiagrouprange', '0 0')
    # Floor contacts should also be recognized by the existing contact audit.
    root.find('./worldbody/geom[@name="floor"]').set('name', 't001_floor_collision')
    ET.indent(root)
    ET.ElementTree(root).write(target, encoding='unicode')
    converted = mujoco.MjModel.from_xml_path(str(target))
    for name in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'jnt_range',
                 'dof_damping', 'dof_frictionloss', 'geom_friction', 'geom_solref', 'geom_solimp'):
        np.testing.assert_allclose(getattr(converted, name), getattr(model, name), atol=2e-6, rtol=2e-6,
                                   err_msg=name)
    return dict(bodies=model.nbody, geoms=model.ngeom, joints=model.njnt,
                free_bodies=int(np.sum(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)),
                fixed_visual_body_compatibility_inertias=compatibility_bodies,
                dynamic_body_physical_parameters_preserved=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--destination', type=Path, default=DEST)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    manifest = dict(archive=str(args.archive.resolve()), archive_sha256=sha256(args.archive),
                    mujoco_version=mujoco.__version__, variants={}, files={})
    with zipfile.ZipFile(args.archive) as archive:
        for variant in VARIANTS:
            prefix = f'T001/{variant}/'
            root = ET.fromstring(archive.read(prefix+'scene.xml'))
            selected = {'scene.xml', 'layout.json', 'scene_g1.xml', 'robot_source.json',
                        'validation.json', 'expert_plan.json', 'floorplan.png', 'preview.png',
                        'interior.png', 'LICENSE_Unitree.txt'}
            selected.update(asset.attrib['file'] for asset in root.findall('./asset/*') if 'file' in asset.attrib)
            for relative in sorted(selected):
                parts = PurePosixPath(relative)
                if parts.is_absolute() or '..' in parts.parts:
                    raise ValueError(f'Asset path must stay in the variant: {relative}')
                path = args.destination / variant / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                data = archive.read(prefix+relative)
                if path.exists() and path.read_bytes() != data:
                    raise FileExistsError(f'Refusing to replace changed source asset: {path}')
                path.write_bytes(data)
                manifest['files'][str(path.relative_to(args.destination))] = hashlib.sha256(data).hexdigest()
            target = args.destination / variant / 'robocasa.xml'
            manifest['variants'][variant] = normalize(target.with_name('scene.xml'), target)
            manifest['files'][str(target.relative_to(args.destination))] = sha256(target)
            manifest['files'][str(target.with_name('compatibility.xml').relative_to(args.destination))] = sha256(target.with_name('compatibility.xml'))
            print('Imported', variant, manifest['variants'][variant], flush=True)
        # Latest exported attribution bundles are present inside historic runs.
        # Preserve them as data; none of the expert scripts are executed.
        for layout in ('L01_warm_wood', 'L02_warm_wood'):
            prefix = f'T001/{layout}/experts/'
            candidates = sorted({name.split('/scene/licenses/')[0] for name in archive.namelist()
                                 if name.startswith(prefix) and '/scene/licenses/' in name})
            if not candidates: continue
            license_prefix = candidates[-1]+'/scene/licenses/'
            for name in archive.namelist():
                if not name.startswith(license_prefix) or name.endswith('/'): continue
                relative = PurePosixPath(name[len(license_prefix):])
                if relative.is_absolute() or '..' in relative.parts: raise ValueError(name)
                path = args.destination / 'licenses' / layout / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                data = archive.read(name); path.write_bytes(data)
                manifest['files'][str(path.relative_to(args.destination))] = hashlib.sha256(data).hexdigest()
    (args.destination/'import_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
    print('Manifest:', args.destination/'import_manifest.json')


if __name__ == '__main__':
    main()
