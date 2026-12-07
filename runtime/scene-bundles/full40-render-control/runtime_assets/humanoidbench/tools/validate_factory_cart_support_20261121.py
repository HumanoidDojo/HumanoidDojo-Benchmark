"""Measure final factory cart support, passive drift, and pushability.

Also check the saved native USD's bounded passive wheel drives against the same
authoring manifest. This never runs Isaac or modifies any scene assets.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import mujoco
from pxr import Usd, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/receiver_support_drawer_gap_20261121/factory'
CURRENT = ROOT/'artifacts/task_expansion_20261121/factory'
OUT.mkdir(parents=True, exist_ok=True)
CURRENT.mkdir(parents=True, exist_ok=True)
source = hashlib.sha256((ROOT/'source/blender_master/factory.blend').read_bytes()).hexdigest()
m = mujoco.MjModel.from_xml_path(str(ROOT/'scenes/factory/scene.xml'))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
cart = m.body('F32_cart').id


def contacts():
    rows = []
    for i, ct in enumerate(d.contact):
        names = [m.body(m.geom_bodyid[g]).name for g in (ct.geom1, ct.geom2)]
        if not any(n.startswith('F32_cart') or n == 'F32_bin' for n in names):
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, force)
        rows.append({'bodies': names, 'penetration_m': max(0., float(-ct.dist)),
                     'position': ct.pos.tolist(), 'normal_force_n': float(force[0])})
    return rows


def velocity():
    value = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, cart, value, 0)
    return {'linear_m_s': float(np.linalg.norm(value[3:])),
            'angular_rad_s': float(np.linalg.norm(value[:3]))}


initial = contacts()
assert not any(all(n.startswith('F32_') for n in row['bodies']) for row in initial)
start = d.xpos[cart].copy()
path = []
for step in range(2500):
    mujoco.mj_step(m, d)
    if (step+1) % 250 == 0:
        path.append({'time_s': float(d.time), 'position': d.xpos[cart].tolist(), **velocity()})
idle = contacts()
assert len(idle) == 4 and all('Architecture' in row['bodies'] for row in idle), idle
assert all(any('wheel' in n for n in row['bodies']) for row in idle), idle
drift = d.xpos[cart]-start
assert np.linalg.norm(drift) < .02 and velocity()['linear_m_s'] < .02
support = {'source_sha256': source, 'all_passed': True,
           'initial_contacts': initial, 'settled_contacts': idle,
           'idle_duration_s': float(d.time), 'idle_drift_m': drift.tolist(),
           'idle_velocity': velocity(), 'idle_path': path,
           'internal_assembly_collision_contacts': [],
           'maximum_settled_penetration_m': max(row['penetration_m'] for row in idle),
           'total_support_normal_force_n': sum(row['normal_force_n'] for row in idle)}
push_start = d.xpos[cart].copy()
d.xfrc_applied[cart, 0] = 20.
for _ in range(500):
    mujoco.mj_step(m, d)
displacement = d.xpos[cart]-push_start
assert displacement[0] > .10, displacement
assert not any(w.number for w in d.warning)
push = {'source_sha256': source, 'all_passed': True, 'force_n': [20, 0, 0],
        'duration_s': 1., 'after_idle_settle_s': 5.,
        'displacement_m': displacement.tolist(), 'velocity': velocity(),
        'speed_mps': velocity()['linear_m_s'],
        'cart_free_joint': bool(m.jnt_type[m.body_jntadr[cart]] == mujoco.mjtJoint.mjJNT_FREE),
        'warnings': []}

folder = ROOT/'isaac_assets/factory'
manifest = json.loads((folder/'authoring_manifest.json').read_text())
interactions = json.loads((folder/'native_interactions.json').read_text())
assert manifest['source_sha256'] == interactions['source_sha256'] == source
records = {b['id']: b for b in manifest['bodies']}
stage = Usd.Stage.Open(str(folder/'native.usdc'))
rows = interactions['wheel_friction_approximation']['joints']
for row in rows:
    drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(row['joint']), 'angular')
    authored = float(records[row['body']]['joints'][0]['frictionloss'])
    assert drive.GetTypeAttr().Get() == 'force'
    assert drive.GetStiffnessAttr().Get() == drive.GetTargetVelocityAttr().Get() == 0.
    assert drive.GetDampingAttr().Get() == 1.
    assert np.isclose(drive.GetMaxForceAttr().Get(), authored)
    assert row['source_frictionloss_nm'] == row['max_torque_nm'] == authored
schema = {'all_passed': True, 'source_sha256': source,
          'native_sha256': hashlib.sha256((folder/'native.usdc').read_bytes()).hexdigest(),
          'wheel_drives': len(rows),
          'new_cart_drives': sum(r['body'].startswith('F32_cart') for r in rows),
          'schema_documentation': interactions['wheel_friction_approximation']['schema_documentation'],
          'exact_manifest_caps': True,
          'approximation': interactions['wheel_friction_approximation']['description']}
for name, value in [('cart_support_validation.json', support), ('cart_pushability.json', push),
                    ('wheel_drive_schema_validation.json', schema)]:
    for folder in (OUT, CURRENT):
        (folder/name).write_text(json.dumps(value, indent=2))
print(json.dumps({'all_passed': True, 'idle_drift_m': drift.tolist(),
                  'push_displacement_m': displacement.tolist(),
                  'wheel_drives': len(rows), 'source_sha256': source}))
