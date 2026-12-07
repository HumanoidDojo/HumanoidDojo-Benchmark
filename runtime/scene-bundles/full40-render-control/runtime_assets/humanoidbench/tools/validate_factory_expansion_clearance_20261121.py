"""Check the added factory props against old starts and swept cart corridors.

This checks geometric clearance only; it is not a completed robot policy trial.
"""
from pathlib import Path
import sys
import json
import hashlib
import shutil
import numpy as np
import mujoco
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from humanoidbench.env import SceneEnv
from humanoidbench.layout import pose_body, descendants
from humanoidbench.execution.plans import program
OUT = ROOT / 'artifacts/task_expansion_20261121/factory'
NEW_OUT = ROOT / 'artifacts/receiver_support_drawer_gap_20261121/factory'
NEW_OUT.mkdir(parents=True, exist_ok=True)
source_hash = hashlib.sha256((ROOT/'source/blender_master/factory.blend').read_bytes()).hexdigest()

def added(bid, model):
    return model.body(bid).name.startswith(('F31_', 'F32_'))

def interference(env, watched):
    m, d = env.model, env.data
    bad = []
    for ct in d.contact:
        if ct.dist >= -.002:
            continue
        bs = [int(m.geom_bodyid[g]) for g in (ct.geom1, ct.geom2)]
        if any(added(b, m) for b in bs) and any(b in watched for b in bs):
            bad.append({'bodies': [m.body(b).name for b in bs], 'depth_m': float(-ct.dist)})
    return bad

starts = []
for num in range(1, 14):
    task = f'I{num:02d}'
    with SceneEnv('factory', task=task, robot=True) as env:
        robot = {i for i in range(env.model.nbody) if env.model.body(i).name.startswith('g1_')}
        bad = interference(env, robot)
        assert not bad, (task, bad)
        starts.append({'task': task, 'robot_xy': env.data.xpos[env.model.body('g1_pelvis').id, :2].tolist(), 'added_prop_penetrations_over_2mm': bad})

sweeps = []
for task, name in [('I08', 'F06'), ('I09', 'F05')]:
    with SceneEnv('factory', task=task, robot=True) as env:
        m, d = env.model, env.data
        step = next(p for p in program('factory', task)['steps'] if p['kind'] == 'push')
        goal = np.array(step['goal_xy'])
        b = m.body(name).id
        start, quat = d.xpos[b].copy(), d.xquat[b].copy()
        direction = goal - start[:2]
        direction /= np.linalg.norm(direction)
        yaw = float(np.arctan2(direction[1], direction[0]))
        pelvis = m.body('g1_pelvis').id
        qa = m.jnt_qposadr[m.body_jntadr[pelvis]]
        watched = descendants(m, b) | {i for i in range(m.nbody) if m.body(i).name.startswith('g1_')}
        for t in np.linspace(0, 1, 31):
            pos = start.copy()
            pos[:2] = start[:2]*(1-t) + goal*t
            pose_body(env, name, {'position': pos.tolist(), 'quaternion': quat.tolist()})
            d.qpos[qa:qa+2] = pos[:2] - direction*1.15
            d.qpos[qa+3:qa+7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
            mujoco.mj_forward(m, d)
            bad = interference(env, watched)
            assert not bad, (task, float(t), bad)
        sweeps.append({'task': task, 'cart': name, 'start': start.tolist(), 'goal': goal.tolist(), 'samples': 31, 'added_prop_penetrations_over_2mm': []})
with SceneEnv('factory', task='I06', robot=True) as env:
    m, d = env.model, env.data
    qa = m.jnt_qposadr[m.body_jntadr[m.body('g1_pelvis').id]]
    d.qpos[m.jnt_qposadr[m.joint('F07_hinge_joint').id]] = np.deg2rad(92)
    watched = {i for i in range(m.nbody) if m.body(i).name.startswith('g1_')}
    start = d.qpos[qa:qa+2].copy()
    destination = np.array([10.8, 6.9])
    for fraction in np.linspace(0, 1, 31):
        d.qpos[qa:qa+2] = start*(1-fraction)+destination*fraction
        d.qpos[qa+3:qa+7] = [2**-.5, 0, 0, 2**-.5]
        mujoco.mj_forward(m, d)
        assert not interference(env, watched), ('I06 doorway', fraction)
    doorway = {'start': start.tolist(), 'end': destination.tolist(),
               'door_open_deg': 92, 'samples': 31, 'new_prop_intersections_over_2mm': []}

m = mujoco.MjModel.from_xml_path(str(ROOT/'scenes/factory/scene.xml'))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
door_bodies = descendants(m, m.body('F07_hinge').id)
door_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in door_bodies and m.geom_group[g] == 2]
new_bodies = {b for b in range(m.nbody) if added(b, m)} | {m.body('F30__parts_rack').id}
obstacle_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in new_bodies and m.geom_group[g] == 2]
qa = m.jnt_qposadr[m.body_jntadr[m.body('F07_hinge').id]]
minimum = {'distance_m': 20.}
segment = np.zeros(6)
for degrees in np.linspace(0, 92, 181):
    d.qpos[qa] = np.deg2rad(degrees)
    mujoco.mj_forward(m, d)
    for dg in door_geoms:
        for og in obstacle_geoms:
            distance = float(mujoco.mj_geomDistance(m, d, dg, og, 20., segment))
            if distance < minimum['distance_m']:
                minimum = {'distance_m': distance, 'angle_deg': float(degrees),
                           'door_geom': m.geom(dg).name, 'obstacle_geom': m.geom(og).name,
                           'obstacle_body': m.body(m.geom_bodyid[og]).name,
                           'closest_points': segment.tolist()}
assert minimum['distance_m'] > .5, minimum
report = {'scope': __doc__.strip(), 'all_passed': True, 'source_sha256': source_hash,
          'task_starts': starts, 'cart_corridors': sweeps, 'I06_doorway_path': doorway,
          'door_sweep': {'angles': 181, 'range_deg': [0, 92], 'exact_geom_distance': minimum}}
(OUT / 'clearance_validation.json').write_text(json.dumps(report, indent=2))
shutil.copy2(OUT/'clearance_validation.json', NEW_OUT/'clearance_validation.json')
print(json.dumps({'all_passed': True, 'task_starts': len(starts), 'cart_corridors': len(sweeps), 'report': str(OUT / 'clearance_validation.json')}))
