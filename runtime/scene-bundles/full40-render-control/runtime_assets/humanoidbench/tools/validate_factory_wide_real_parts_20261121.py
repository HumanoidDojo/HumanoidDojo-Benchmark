"""Measure all 42 flat parts, six shallow trays, and 24 shared-receiver drops.

Real CAD visual meshes and compound convex collisions are checked separately.
This tests physical assets and clearance, not autonomous robot policy success.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
import numpy as np
os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/receiver_support_drawer_gap_20261121/factory'
CURRENT = ROOT/'artifacts/task_expansion_20261121/factory'
OUT.mkdir(parents=True, exist_ok=True)
CURRENT.mkdir(parents=True, exist_ok=True)
authoring = json.loads((OUT/'authoring.json').read_text())
source = hashlib.sha256((ROOT/'source/blender_master/factory.blend').read_bytes()).hexdigest()
assert source == authoring['source_sha256']
m = mujoco.MjModel.from_xml_path(str(ROOT/'scenes/factory/scene.xml'))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)


def bounds(bid, frame=None, visual=False):
    points = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != bid or m.geom_group[g] != (1 if visual else 2):
            continue
        rotation = d.geom_xmat[g].reshape(3, 3)
        position = d.geom_xpos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            vertices = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
            ps = vertices@rotation.T+position
        else:
            size = m.geom_size[g].copy()
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                size = np.array([size[0], size[0], size[1]])
            ps = np.array(np.meshgrid(*[[-1, 1]]*3)).T.reshape(-1, 3)*size
            ps = ps@rotation.T+position
        if frame is not None:
            ps = (ps-d.xpos[frame])@d.xmat[frame].reshape(3, 3)
        points.extend(ps)
    return np.min(points, axis=0), np.max(points, axis=0)


def speed(bid):
    value = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, bid, value, 0)
    return float(np.linalg.norm(value[3:])), float(np.linalg.norm(value[:3]))


def tray_geometry(bid):
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_group[g] == 2]
    walls = [g for g in geoms if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
             and m.geom_size[g, 2] > .02 and min(m.geom_size[g, :2]) < .003
             and max(m.geom_size[g, :2]) > .12]
    floors = [g for g in geoms if m.geom_size[g, 2] < .006 and min(m.geom_size[g, :2]) > .15]
    assert len(walls) == 4 and len(floors) == 1, (m.body(bid).name, walls, floors)
    rim = min(float(d.geom_xpos[g, 2]+m.geom_size[g, 2]) for g in walls)
    floor = float(d.geom_xpos[floors[0], 2]+m.geom_size[floors[0], 2])
    return floor, rim


def supporting_contacts(bid, support):
    rows = []
    for i, contact in enumerate(d.contact):
        if {int(m.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)} != {bid, support}:
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, force)
        if force[0] > .001:
            rows.append({'normal_force_n': float(force[0]),
                         'normal_z_abs': abs(float(contact.frame[2])),
                         'penetration_m': max(0., float(-contact.dist))})
    return rows


initial = {}
for station in authoring['stations']:
    source_bin = m.body(station['source']).id
    floor, rim = tray_geometry(source_bin)
    depth = rim-floor
    assert abs(depth-station['bin_effective_depth_m']) < .00001
    assert abs(depth/station['flat_thickness_m']-2) < .001
    for name in station['pieces']:
        bid = m.body(name).id
        lo, hi = bounds(bid, source_bin, visual=True)
        assert abs((hi[2]-lo[2])-station['flat_thickness_m']) < .0001
        assert abs(lo[2]-.0065) < .0001
        initial[name] = {'position': d.xpos[bid].copy(), 'visual_bottom_local_z_m': float(lo[2]),
                         'visual_flat_thickness_m': float(hi[2]-lo[2]),
                         'depth_below_rim_m': float(rim-(d.xpos[source_bin, 2]+hi[2]))}
cart = m.body('F32_cart').id
cart_start = d.xpos[cart].copy()
cart_path = []
for i in range(2500):
    mujoco.mj_step(m, d)
    if (i+1) % 250 == 0:
        cart_path.append({'time_s': float(d.time), 'position': d.xpos[cart].tolist(), 'velocity': speed(cart)})
rows = []
for station in authoring['stations']:
    b = m.body(station['source']).id
    floor, rim = tray_geometry(b)
    pieces = []
    for name in station['pieces']:
        bid = m.body(name).id
        lo, hi = bounds(bid, b, visual=True)
        clo, chi = bounds(bid, b)
        v, w = speed(bid)
        assert v < .02 and w < .15, (name, v, w)
        assert lo[0] > -.171 and hi[0] < .171 and lo[1] > -.286 and hi[1] < .286, (name, lo, hi)
        assert abs(lo[2]-.006) < .002 and hi[2]-lo[2] < station['flat_thickness_m']+.003, (name, lo, hi)
        support = supporting_contacts(bid, b)
        assert support and any(c['normal_z_abs'] > .8 for c in support), (name, 'no real base support')
        assert not any(c['normal_z_abs'] < .5 and c['normal_force_n'] > .1 for c in support), (name, 'wall clamping')
        pieces.append({'id': name, **{k: val for k, val in initial[name].items() if k != 'position'},
                       'settled_visual_bottom_local_z_m': float(lo[2]),
                       'settled_visual_thickness_m': float(hi[2]-lo[2]),
                       'settled_depth_below_rim_m': float(rim-(d.xpos[b, 2]+hi[2])),
                       'linear_speed_m_s': v, 'angular_speed_rad_s': w,
                       'displacement_m': float(np.linalg.norm(d.xpos[bid]-initial[name]['position'])),
                       'real_base_support_contacts': support, 'contained': True, 'single_flat_layer': True})
    rows.append({'type': station['type'], 'source': station['source'], 'count': len(pieces),
                 'flat_thickness_m': station['flat_thickness_m'], 'measured_effective_depth_m': rim-floor,
                 'depth_to_thickness_ratio': (rim-floor)/station['flat_thickness_m'], 'pieces': pieces})
assert sum(row['count'] for row in rows) == 42
cart_drift = d.xpos[cart]-cart_start
assert np.linalg.norm(cart_drift) < .02
assert not any(w.number for w in d.warning)

images = []
if '--skip-render' not in sys.argv:
    renderer = mujoco.Renderer(m, height=1000, width=1400)
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[1] = 1
    option.sitegroup[:] = 0
    for name, target, distance, azimuth, elevation in [
        ('factory_wide_flat_station_mujoco.png', [7.95, 1.95, .55], 3.8, 15, -65),
        ('factory_real_cad_left_bins_mujoco.png', [8.66, 2.37, .80], 1.9, 0, -72),
        ('factory_single_shallow_receiver_mujoco.png', [7., 2.45, .65], 2.6, 0, -64),
    ]:
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = target
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
        renderer.update_scene(d, camera=camera, scene_option=option)
        path = OUT/name
        Image.fromarray(renderer.render()).save(path)
        images.append({'image': str(path.relative_to(ROOT)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'source_sha256': source, 'physics': 'MuJoCo', 'sim_time_s': float(d.time),
                       'camera': {'lookat': target, 'distance': distance, 'azimuth': azimuth, 'elevation': elevation}})
        shutil.copy2(path, CURRENT/name)
    renderer.close()
    (OUT/'mujoco_renders.json').write_text(json.dumps(images, indent=2))
    shutil.copy2(OUT/'mujoco_renders.json', CURRENT/'mujoco_renders.json')
    shutil.copy2(OUT/'factory_wide_flat_station_mujoco.png', CURRENT/'mujoco_parts_station.png')
    print('Mujoco renders ready', source, flush=True)

drops = []
for station in authoring['tasks']:
    for name in station['pieces']:
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        bid, target = m.body(name).id, m.body('F32_bin').id
        lo, _ = bounds(bid, visual=True)
        offset = lo[2]-d.xpos[bid, 2]
        qa = m.jnt_qposadr[m.body_jntadr[bid]]
        d.qpos[qa:qa+3] = d.xpos[target]+[0, 0, .006-offset+.015]
        mujoco.mj_forward(m, d)
        for _ in range(1000):
            mujoco.mj_step(m, d)
        lo, hi = bounds(bid, target, visual=True)
        collision_lo, collision_hi = bounds(bid, target)
        rim_local = authoring['shared_target']['local_max'][2]
        v, w = speed(bid)
        assert lo[0] > -.171 and hi[0] < .171 and lo[1] > -.286 and hi[1] < .286 and abs(lo[2]-.006) < .002, (name, lo, hi)
        assert hi[2] <= rim_local+.0001 and collision_hi[2] <= rim_local+.0001, (name, 'above real rim', hi, collision_hi)
        assert v < .02 and w < .15, (name, v, w)
        support = supporting_contacts(bid, target)
        assert support and any(c['normal_z_abs'] > .8 for c in support)
        drops.append({'part': name, 'target': 'F32_bin', 'contained': True,
                      'bottom_local_z_m': float(lo[2]), 'linear_speed_m_s': v, 'angular_speed_rad_s': w,
                      'visual_top_local_z_m': float(hi[2]), 'collision_top_local_z_m': float(collision_hi[2]),
                      'real_rim_local_z_m': rim_local,
                      'minimum_rim_clearance_m': float(rim_local-max(hi[2], collision_hi[2])),
                      'full_part_AABB_below_real_rim': True,
                      'real_receiver_contact': True})
    print('Receiver drops passed', station['task'], len(station['pieces']), flush=True)
assert len(drops) == 24 and not any(w.number for w in d.warning)
report = {'all_passed': True, 'scope': __doc__.strip(), 'source_sha256': source,
          'source_parts_total': 42, 'accepted_candidate_total': 24,
          'cad_index': authoring['cad_index'], 'cad_provenance': authoring['cad_provenance'],
          'source_bins': rows, 'all_parts_single_flat_layer': True,
          'bin_depth_rule': 'Effective internal floor-to-rim depth = twice the flat part thickness',
          'receiver_drop_checks': drops, 'cart_5s_drift_m': cart_drift.tolist(),
          'cart_5s_path': cart_path, 'warnings': [], 'policy_execution': False}
clearance_path = OUT/'clearance_validation.json'
if clearance_path.exists():
    clearance = json.loads(clearance_path.read_text())
    if clearance.get('source_sha256') == source and clearance.get('all_passed'):
        report['door_sweep'] = clearance['door_sweep']
        report['clearance'] = {k: clearance[k] for k in ['task_starts', 'cart_corridors', 'I06_doorway_path']}
for path in [OUT/'physical_validation.json', CURRENT/'physical_validation.json', CURRENT/'physics_validation.json']:
    path.write_text(json.dumps(report, indent=2))
shutil.copy2(OUT/'authoring.json', CURRENT/'authoring.json')
print(json.dumps({'all_passed': True, 'source_parts': 42, 'receiver_drop_checks': len(drops), 'source_sha256': source}), flush=True)
