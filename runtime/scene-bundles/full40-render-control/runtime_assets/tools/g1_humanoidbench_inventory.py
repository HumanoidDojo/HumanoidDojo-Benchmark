"""Two-piece source-tray layout for the new factory part-picking tasks.

Use the existing MuJoCo/USD decluttering path, preserving source body IDs for
recording and rendering. Original assets and older datasets stay unchanged.
"""
from functools import lru_cache
import xml.etree.ElementTree as ET


@lru_cache(maxsize=4)
def _parts(path, modified_ns):
    groups = {}
    for body in ET.parse(path).findall('.//body'):
        fields = body.get('name', '').split('_')
        if len(fields) == 4 and fields[:2] == ['F31', 'part']:
            tray, index = int(fields[2]), int(fields[3])
            groups.setdefault(tray, []).append((index, body.get('name')))
    return {tray: sorted(parts) for tray, parts in groups.items()}


@lru_cache(maxsize=4)
def _bin5_poses(path, modified_ns):
    return {body.get('name'): dict(
                position=list(map(float, body.get('pos', '0 0 0').split())),
                quaternion=list(map(float, body.get('quat', '1 0 0 0').split())))
            for body in ET.parse(path).findall('.//body')
            if body.get('name', '').startswith('F31_part_5_') or body.get('name') == 'F31_bin_5'}


def configure(scene, row):
    if scene != 'factory' or row['id'] not in ('I01', 'I02', 'I03'):
        return
    from humanoidbench.env import ROOT
    path = ROOT/'scenes/factory/scene_g1.xml'
    groups = _parts(str(path), path.stat().st_mtime_ns)
    kept = {f'F31_bin_{tray}': [name for _, name in parts[:2]]
            for tray, parts in groups.items()}
    removed = {name for parts in groups.values() for _, name in parts[2:]}
    if any(len(names) != 2 for names in kept.values()) or len(kept) != 6:
        raise ValueError('Two-piece inventory expects six source trays with at least two parts each')
    if removed.intersection(row['objects']):
        raise ValueError('Two-piece inventory would remove a required task object')
    row['disabled_free_bodies'] = sorted(set(row.get('disabled_free_bodies', ())) | removed)
    row['reset'] = {name: pose for name, pose in row['reset'].items() if name not in removed}
    row['scoring_candidates'] = [name for name in row.get('scoring_candidates', ()) if name not in removed]
    row['source_inventory'] = dict(version='two-per-tray-dynamic-v2', retained=kept,
                                   all_retained_dynamic=True,
                                   removed=sorted(removed), source_sha256=row['source_sha256'])

    # Roll the manifolds around their long (local X) axis. The body origin is
    # on the old bottom face: compensate the origin so the lowest surface
    # stays in place, rather than rotating into the tray floor.
    from scipy.spatial.transform import Rotation
    import numpy as np
    roll = Rotation.from_euler('x', 180, degrees=True)
    yaw = Rotation.from_euler('z', 90, degrees=True)
    offset = np.array([0., 0., .05691062])
    authored_poses = _bin5_poses(str(path), path.stat().st_mtime_ns)
    tray = row['reset'].get('F31_bin_5', authored_poses['F31_bin_5'])
    tray_rotation = Rotation.from_quat(np.asarray(tray['quaternion'])[[1, 2, 3, 0]])
    # Transverse long axes: candidate 0 sits by the west/G1-facing inner
    # wall (tray -Y). Candidate 1 sits 11.2 cm further into the tray.
    # Inner wall -0.28674851 + part half-depth 0.028575 + 1 mm clearance.
    depth_offsets = (-.25717351, -.14517351)
    for name, depth in zip(kept['F31_bin_5'], depth_offsets):
        pose = row['reset'].get(name, authored_poses[name])
        rotation = Rotation.from_quat(np.asarray(pose['quaternion'])[[1, 2, 3, 0]])
        position = np.asarray(pose['position']) + rotation.apply(offset)
        position[:2] = (np.asarray(tray['position']) + tray_rotation.apply([0., depth, 0.]))[:2]
        row['reset'][name] = dict(pose,
            position=position.tolist(),
            quaternion=(rotation * yaw * roll).as_quat()[[3, 0, 1, 2]].tolist())
    row['source_inventory']['bin5_orientation'] = dict(
        local_roll_deg=180, local_yaw_deg=90, origin_offset_local_m=offset.tolist(),
        description='wide bottom face up; bottom height retained')
    row['source_inventory']['bin5_arrangement'] = dict(
        layout='transverse-near-g1-wall-and-inward', centre_spacing_m=.112,
        tray_local_x_m=[0., 0.], tray_local_y_m=list(depth_offsets),
        nominal_wall_clearance_m=.001)


def filter_regions(row):
    removed = set(row.get('source_inventory', {}).get('removed', ()))
    if not removed:
        return
    retained = {name for names in row['source_inventory']['retained'].values() for name in names}
    # The decluttering pass needs the original free joint before removing it.
    # Every retained piece is interactable, even outside the task work region.
    if 'visual_only_bodies' in row:
        row['visual_only_bodies'] = [name for name in row['visual_only_bodies']
                                   if name not in removed | retained]
    row['fixed_free_bodies'] = [name for name in row.get('fixed_free_bodies', ()) if name not in retained]
    profile = row['physics_profile']
    if 'active_props' in profile:
        profile['active_props'] = sorted((set(profile['active_props']) - removed) | retained)
    if 'visual_only_bodies' in row:
        profile['visual_only_props'] = list(row['visual_only_bodies'])
    if 'fixed_background_props' in profile:
        profile['fixed_background_props'] = [name for name in profile['fixed_background_props']
                                             if name not in retained]
    profile['movable_inventory_props'] = sorted(retained)
    profile['removed_inventory_props'] = sorted(removed)
