"""Real Dex3-1 hand dynamics and virtual tactile probes, without a robot policy."""
import copy
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from g1_humanoidbench_bridge import BODY_NAMES, HAND_NAMES, SonicAdapter
from g1_sonic_pico import analog_finger_data
from g1_tactile import SimTaxels

ROOT = Path('/home/wbc/projects/humanoidbench')
SONIC = Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')


def fixture():
    source = ROOT/'scenes/reference_apartment/scene_g1.xml'
    original = ET.parse(source).getroot()
    root = ET.Element('mujoco', model='isolated_Dex3_1_wrist_fixture')
    root.append(copy.deepcopy(original.find('compiler')))
    ET.SubElement(root, 'option', timestep='.002', integrator='implicitfast', gravity='0 0 0')
    for default in original.findall('default'):
        root.append(copy.deepcopy(default))
    asset, world, actuators = (ET.SubElement(root, name) for name in ('asset', 'worldbody', 'actuator'))
    contacts = ET.SubElement(root, 'contact')
    mesh_names = set()
    for side, y in [('left', -.25), ('right', .25)]:
        body = copy.deepcopy(original.find(f'.//body[@name="g1_{side}_wrist_yaw_link"]'))
        body.set('pos', f'0 {y} 1')
        body.set('quat', '1 0 0 0')
        for joint in body.findall('joint'):
            body.remove(joint)
        # A fixed wrist becomes welded to world, which disables MuJoCo's
        # automatic parent/child collision filter. Restore the exclusions that
        # the articulated live robot already has, without changing its meshes.
        for finger in ('thumb', 'index', 'middle'):
            ET.SubElement(contacts, 'exclude', body1=f'g1_{side}_wrist_yaw_link',
                          body2=f'g1_{side}_hand_{finger}_0_link')
        mesh_names.update(g.get('mesh') for g in body.iter('geom') if g.get('mesh'))
        world.append(body)
    for mesh in original.findall('asset/mesh'):
        if mesh.get('name') in mesh_names:
            mesh = copy.deepcopy(mesh)
            mesh.set('file', str((source.parent/mesh.get('file')).resolve()))
            asset.append(mesh)
    # Inert dummy body motors retain the exact 43-motor transport interface;
    # actual hand roots are fixed independently above, with real finger meshes.
    pelvis = ET.SubElement(world, 'body', name='g1_pelvis', pos='0 0 3')
    ET.SubElement(pelvis, 'freejoint', name='g1_floating_base_joint')
    ET.SubElement(pelvis, 'inertial', pos='0 0 0', mass='1', diaginertia='.01 .01 .01')
    torso = ET.SubElement(pelvis, 'body', name='g1_torso_link')
    ET.SubElement(torso, 'inertial', pos='0 0 0', mass='.1', diaginertia='.01 .01 .01')
    parent = pelvis
    for name in BODY_NAMES:
        parent = ET.SubElement(parent, 'body', name='stub_'+name)
        ET.SubElement(parent, 'inertial', pos='0 0 0', mass='.1', diaginertia='.01 .01 .01')
        ET.SubElement(parent, 'joint', name='g1_'+name, axis='0 0 1', range='-180 180')
        ET.SubElement(actuators, 'motor', name='g1_'+name, joint='g1_'+name)
    for motor in original.findall('actuator/motor'):
        if motor.get('joint') in {'g1_'+name for name in HAND_NAMES}:
            actuators.append(copy.deepcopy(motor))
    probe = ET.SubElement(world, 'body', name='probe', pos='0 0 2')
    ET.SubElement(probe, 'freejoint', name='probe_joint')
    ET.SubElement(probe, 'geom', name='probe', type='sphere', size='.003', mass='.1', friction='0 0 0')
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def hand_targets(closure):
    sys.path.insert(0, str(SONIC))
    from gear_sonic.utils.teleop.solver.hand.g1_gripper_ik_solver import G1GripperInverseKinematicsSolver
    return np.r_[*[G1GripperInverseKinematicsSolver(side)({'position': analog_finger_data(side, 0, closure)})
                  for side in ('left', 'right')]]


def rollout(zero_hand_dynamics=False):
    model = fixture()
    data = mujoco.MjData(model)
    adapter = SonicAdapter(type('Env', (), {'model': model, 'data': data})(), SONIC)
    if zero_hand_dynamics:
        model.dof_damping[adapter.va[29:]] = 0
        model.dof_armature[adapter.va[29:]] = 0
        model.dof_frictionloss[adapter.va[29:]] = 0
    data.time = 1.1
    command = np.zeros(219)
    motors = command[:215].reshape(43, 5)
    motors[:29, 2:4] = [40, 2]
    records = []
    for i in range(2000):
        t = i*model.opt.timestep
        requested = hand_targets(1 if .3 <= t < 2.1 else 0)
        motors[29:, 0] = requested
        adapter.apply_command(command)
        mujoco.mj_step(model, data)
        records.append((t, data.qpos[adapter.qa[29:]].copy(), data.qvel[adapter.va[29:]].copy(), requested.copy()))
    tail = [x for x in records if x[0] >= 3.6]
    closed = [x for x in records if 1.8 <= x[0] <= 2.05]
    return dict(open_tail_velocity_rms=float(np.sqrt(np.mean([x[2]**2 for x in tail]))),
                open_tail_error_rms=float(np.sqrt(np.mean([(x[1]-x[3])**2 for x in tail]))),
                closed_mean_q=np.mean([x[1] for x in closed], axis=0).tolist(),
                closed_target=hand_targets(1).tolist())


def tactile_probes():
    model = fixture()
    data = mujoco.MjData(model)
    sampler = SimTaxels(model, data, virtual_mounts=True)
    assert sampler.valid.sum() == 66 and np.all(sampler.sites < 0)
    probe = model.geom('probe').id
    qa = model.jnt_qposadr[model.joint('probe_joint').id]
    results = []
    for index, cell in enumerate(sampler.cells):
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        body = sampler.virtual_bodies[index]
        expected_mesh = 'g1_'+cell['body']
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body and model.geom_contype[g]]
        # Palm shares its body with the wrist shell. Match its mesh explicitly.
        if cell['body'].endswith('_palm_link'):
            geoms = [g for g in geoms if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                     and model.mesh(int(model.geom_dataid[g])).name == expected_mesh]
        assert len(geoms) == 1, (cell['sensor'], geoms)
        gid = geoms[0]
        pos, rot, _ = sampler.display_pose(index)
        normal = rot[:, 2]
        origin = pos+normal*.08
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            distance = mujoco.mj_rayMesh(model, data, gid, origin, -normal)
        else:
            distance = mujoco.mju_rayGeom(data.geom_xpos[gid], data.geom_xmat[gid], model.geom_size[gid],
                                        origin, -normal, int(model.geom_type[gid]))
        assert distance >= 0, ('No collision surface under virtual taxel', cell['sensor'])
        model.geom_contype[:] = model.geom_conaffinity[:] = 0
        model.geom_contype[[gid, probe]] = model.geom_conaffinity[[gid, probe]] = 1
        data.qpos[qa:qa+3] = origin-normal*distance+normal*(.003-.0004)
        mujoco.mj_forward(model, data)
        before = [x.copy() for x in (data.qpos, data.qvel, data.ctrl, data.qacc)]
        forces, valid = sampler.sample()
        for old, current in zip(before, (data.qpos, data.qvel, data.ctrl, data.qacc)):
            np.testing.assert_array_equal(old, current)
        active = np.flatnonzero(forces > 1e-8).tolist()
        assert active == [index], (cell['sensor'], active)
        results.append(dict(sensor=cell['sensor'], force_N=float(forces[index])))
        # Restore the original contact masks for selecting the next finger.
        model.geom_contype[:] = model.geom_conaffinity[:] = 1
        for g in range(model.ngeom):
            if model.geom_group[g] == 1:
                model.geom_contype[g] = model.geom_conaffinity[g] = 0
    return results


def main():
    targets = [hand_targets(x) for x in [0, .25, .5, 1]]
    assert np.allclose(targets[0], 0) and np.max(np.abs(targets[-1])) >= 1
    np.testing.assert_allclose(targets[1], targets[-1]*.25)
    before = rollout(True)
    after = rollout(False)
    assert after['open_tail_velocity_rms'] < 1, after
    assert after['open_tail_error_rms'] < .05, after
    assert after['open_tail_velocity_rms'] < before['open_tail_velocity_rms']*.1, (before, after)
    probes = tactile_probes()
    report = dict(status='passed', fixture='isolated real Dex3-1 finger joints/meshes, fixed wrists, zero gravity',
                  scope='hand servo/trigger and contact sampling; not a whole-body grasp success test',
                  before=before, after=after, analog_grip_response=True, tactile_probes=probes,
                  source_assets_unchanged=True)
    output = Path(__file__).parent/'g1-humanoidbench-dex3-validation.json'
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'tactile_probes'}, indent=2))
    print('Actual contact probes passed:', len(probes))


if __name__ == '__main__':
    main()
