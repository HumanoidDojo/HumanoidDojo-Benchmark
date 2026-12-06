"""Install the portable reference apartment as a RoboCasa scene.

The archive is treated as data. Bundled Python files are preserved, never run.
Original package files remain byte-for-byte intact beside robocasa.xml.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import xml.etree.ElementTree as ET
import zipfile

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
IMPORT_ROOT = HERE.parent / 'robocasa/robocasa/models/assets/scenes/imported'
PACKAGES = {
    'reference_apartment_tasks_portable_20261018': 'reference_apartment_tasks_20261018',
    'realism_refinement_v2_portable_20261020': 'realism_refinement_v2_20261020',
    'realism_refinement_v2_rigid_portable_20261020': 'realism_refinement_v2_rigid_20261020',
}
PACKAGE = 'realism_refinement_v2_rigid_portable_20261020'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def numbers(value):
    return ' '.join(format(float(item), '.17g') for item in np.asarray(value).reshape(-1))


def read_package(archive_path, package=PACKAGE):
    """Validate archive names and original hashes before writing anything."""
    files = {}
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            member = PurePosixPath(info.filename)
            if (member.is_absolute() or '..' in member.parts or '\\' in info.filename
                    or not member.parts or member.parts[0] != package):
                raise ValueError(f'Unexpected or escaping archive path: {info.filename}')
            if info.is_dir():
                continue
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f'Archive symlinks are not allowed: {info.filename}')
            relative = str(PurePosixPath(*member.parts[1:]))
            if relative in files or relative == '.':
                raise ValueError(f'Duplicate or empty package path: {info.filename}')
            files[relative] = archive.read(info)
    manifest = json.loads(files['MANIFEST.json'])
    for relative, expected in manifest['files'].items():
        if relative not in files:
            raise ValueError(f'Missing original manifest file: {relative}')
        if hashlib.sha256(files[relative]).hexdigest() != expected['sha256']:
            raise ValueError(f'Original manifest hash mismatch: {relative}')
        if len(files[relative]) != expected['bytes']:
            raise ValueError(f'Original manifest size mismatch: {relative}')
    for name in ('scene.xml', 'scene_g1.xml'):
        root = ET.fromstring(files[name])
        for element in root.iter():
            reference = element.get('file')
            if reference is None:
                continue
            path = PurePosixPath(reference)
            if path.is_absolute() or '..' in path.parts or '\\' in reference or reference not in files:
                raise ValueError(f'Missing or nonportable XML asset: {reference}')
    tasks = json.loads(files['tasks.json'])
    expected_tasks = (['A02', 'A03', 'A05'] if package == PACKAGE else
                      ['A01', 'A02', 'A03', 'A04', 'A05'])
    if [task['id'] for task in tasks] != expected_tasks:
        raise ValueError('Unexpected reference apartment tasks')
    return files


def normalize(source, target):
    """Preserve authored physics when robosuite merges into its radian world.

    MujocoXML removes unnamed defaults, and the robosuite world infers inertia
    only from group 0. Materialize the source contact settings and compiled
    inertias before remapping visual/collision groups. Keep flexcomp elements
    intact so MuJoCo generates their original deformable bodies and topology.
    """
    original = mujoco.MjModel.from_xml_path(str(source))
    root = ET.parse(source).getroot()
    compiler = root.find('compiler')
    if compiler is None:
        compiler = ET.Element('compiler')
        root.insert(0, compiler)
    if compiler.get('angle', 'degree') == 'degree':
        for element in root.iter():
            for key in ('euler', 'axisangle'):
                if key not in element.attrib:
                    continue
                values = np.fromstring(element.attrib[key], sep=' ')
                if key == 'euler':
                    values = np.deg2rad(values)
                else:
                    values[-1] = np.deg2rad(values[-1])
                element.set(key, numbers(values))
            if element.tag == 'joint' and element.get('type', 'hinge') == 'hinge':
                for key in ('range', 'ref', 'springref'):
                    if key in element.attrib:
                        element.set(key, numbers(np.deg2rad(np.fromstring(element.attrib[key], sep=' '))))
    compiler.set('angle', 'radian')
    compiler.set('inertiagrouprange', '0 0')
    geom_fields = ('friction', 'solref', 'solimp', 'contype', 'conaffinity',
                   'condim', 'priority', 'margin', 'gap', 'solmix')
    integer_fields = {'contype', 'conaffinity', 'condim', 'priority'}
    source_groups = {}
    for geom in root.findall('./worldbody//geom'):
        name = geom.attrib['name']
        idx = original.geom(name).id
        for key in geom_fields:
            value = np.asarray(getattr(original, 'geom_' + key)[idx])
            geom.set(key, str(int(value)) if key in integer_fields else numbers(value))
        group = int(original.geom_group[idx])
        source_groups[name] = group
        geom.set('group', '0' if group == 2 else '1')
    explicit_inertias = 0
    for body in root.findall('./worldbody//body'):
        idx = original.body(body.attrib['name']).id
        if original.body_mass[idx] <= 0:
            continue
        inertial = body.find('inertial')
        if inertial is None:
            inertial = ET.Element('inertial')
            body.insert(0, inertial)
        inertial.attrib.clear()
        for key, value in [('pos', original.body_ipos[idx]), ('quat', original.body_iquat[idx]),
                           ('mass', original.body_mass[idx]), ('diaginertia', original.body_inertia[idx])]:
            inertial.set(key, numbers(value))
        explicit_inertias += 1
    default = root.find('default')
    if default is not None:
        if len(default) != 1 or default[0].tag != 'geom' or default[0].get('class') is not None:
            raise ValueError('Source defaults changed; importer requires explicit review')
        root.remove(default)
    ET.indent(root)
    ET.ElementTree(root).write(target, encoding='unicode')
    converted = mujoco.MjModel.from_xml_path(str(target))
    checks = compare_models(original, converted)
    # MuJoCo's direct flexcomp metadata is kept, rather than a rounded saved XML.
    for source_flex, output_flex in zip(ET.parse(source).getroot().iter('flexcomp'), root.iter('flexcomp')):
        if ET.tostring(source_flex).strip() != ET.tostring(output_flex).strip():
            # ET.indent changes whitespace only; compare elements structurally.
            def structure(element):
                return element.tag, element.attrib, [structure(child) for child in element]
            if structure(source_flex) != structure(output_flex):
                raise AssertionError('Source flexcomp definition changed')
    return dict(
        source='scene.xml', output='robocasa.xml',
        compiler_angle='radian', compiler_inertiagrouprange='0 0',
        geom_defaults_materialized=list(geom_fields), explicit_body_inertias=explicit_inertias,
        geom_group_mapping={'0': 1, '1': 1, '2': 0, '3': 1, '4': 1, '5': 1},
        source_geom_groups=source_groups,
        geom_group_reason='Source group 2 is collision-only; every visible surface is group 1 for RoboCasa camera rendering.',
        flexcomp_definitions_preserved=True, contact_and_equality_preserved=True,
        counts={name: int(getattr(original, name)) for name in ('nq', 'nv', 'nbody', 'ngeom', 'njnt', 'nflex', 'nflexvert', 'nflexelem', 'neq', 'nu')},
        numerical_checks=checks,
        bundled_robot='Original scene_g1.xml retained as data; RoboCasa uses its own robot with scene.xml environment.',
    )


def compare_models(original, converted):
    """Check actual compiled physical parameters, including generated cloth."""
    for name in ('nq', 'nv', 'nbody', 'ngeom', 'njnt', 'nflex', 'nflexvert', 'nflexelem', 'neq', 'nu'):
        if getattr(original, name) != getattr(converted, name):
            raise AssertionError(f'Compiled count changed: {name}')
    arrays = (
        'body_parentid', 'body_pos', 'body_quat', 'body_mass', 'body_inertia', 'body_ipos', 'body_iquat',
        'geom_bodyid', 'geom_type', 'geom_size', 'geom_pos', 'geom_quat', 'geom_contype', 'geom_conaffinity',
        'geom_condim', 'geom_priority', 'geom_friction', 'geom_solref', 'geom_solimp', 'geom_margin', 'geom_gap', 'geom_solmix',
        'jnt_type', 'jnt_bodyid', 'jnt_pos', 'jnt_axis', 'jnt_range', 'jnt_limited', 'jnt_stiffness',
        'dof_damping', 'dof_frictionloss', 'dof_armature', 'qpos0', 'qpos_spring',
        'eq_type', 'eq_obj1id', 'eq_obj2id', 'eq_data', 'eq_solref', 'eq_solimp',
    )
    # Include all available compiled flex arrays across supported MuJoCo versions.
    arrays += tuple(name for name in dir(original) if name.startswith('flex_')
                    and isinstance(getattr(original, name), np.ndarray))
    errors = {}
    for name in arrays:
        left, right = getattr(original, name), getattr(converted, name)
        np.testing.assert_allclose(right, left, atol=1e-10, rtol=1e-10, err_msg=name)
        errors[name] = float(np.max(np.abs(np.asarray(right, dtype=float) - left))) if left.size else 0.0
    # The start state and unconstrained kinematics must also stay equivalent.
    original_data, converted_data = mujoco.MjData(original), mujoco.MjData(converted)
    mujoco.mj_forward(original, original_data)
    mujoco.mj_forward(converted, converted_data)
    for name in ('xpos', 'xquat', 'geom_xpos', 'geom_xmat', 'flexvert_xpos'):
        left, right = getattr(original_data, name), getattr(converted_data, name)
        np.testing.assert_allclose(right, left, atol=1e-10, rtol=1e-10, err_msg=name)
        errors[name] = float(np.max(np.abs(right - left))) if left.size else 0.0
    return dict(passed=True, atol=1e-10, rtol=1e-10, max_abs_error_by_array=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    package = args.archive.stem
    if package not in PACKAGES:
        parser.error(f'Unsupported apartment archive: {package}')
    files = read_package(args.archive, package)
    destination = (args.destination or IMPORT_ROOT / PACKAGES[package]).resolve()
    # Never replace an original package asset that someone edited locally.
    for relative, data in files.items():
        path = destination / relative
        if not path.resolve().is_relative_to(destination):
            raise ValueError(f'Destination path escapes import directory: {relative}')
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f'Refusing to replace changed original: {path}')
    destination.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for relative, data in files.items():
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        hashes[relative] = hashlib.sha256(data).hexdigest()
    normalization = normalize(destination / 'scene.xml', destination / 'robocasa.xml')
    generated_hashes = {'robocasa.xml': sha256(destination / 'robocasa.xml')}
    manifest = dict(
        schema='robocasa-reference-apartment-import-v1',
        archive=str(args.archive.resolve()), archive_sha256=sha256(args.archive),
        mujoco_version=mujoco.__version__, source_package=package,
        source_file_count=len(files), source_files=hashes,
        original_package_manifest_hash_checked=True,
        generated_files=generated_hashes, files={**hashes, **generated_hashes},
        normalization=normalization,
        task_execution_verified=False, qualified_expert_trajectories=0,
    )
    manifest_path = destination / 'import_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(destination=str(destination), source_files=len(files),
                          normalization_counts=normalization['counts'],
                          numerical_checks_passed=True, manifest=str(manifest_path)), indent=2))


if __name__ == '__main__':
    main()
