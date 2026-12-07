"""Independent I10 friction tests with real compiled bilateral G1 geometry.

Force-controlled opposing jaws use unscaled production palm or elbow meshes.
The free carton is supported only by MuJoCo contact and gravity. This tests
contact capacity; the fixture is not an articulated robot or teleop policy.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path('/home/wbc/BenchMark/robocasa-tools')
SOURCE = ROOT / 'scenes/factory/scene_g1.xml'
DEFAULT_OUT = ROOT / 'artifacts/i10_box_friction_20261125'
sys.path[:0] = [str(ROOT), str(TOOLS)]
TABLE_Z = .25
DT = .002


def text(values):
    return ' '.join(format(float(value), '.15g') for value in values)


def smooth(t, start, duration):
    value = float(np.clip((t - start) / duration, 0., 1.))
    return value * value * (3. - 2. * value)


def effective_solver(model, a, b):
    if model.geom_priority[a] != model.geom_priority[b]:
        winner = a if model.geom_priority[a] > model.geom_priority[b] else b
        friction = model.geom_friction[winner]
        solref, solimp = model.geom_solref[winner], model.geom_solimp[winner]
        condim = model.geom_condim[winner]
    else:
        friction = np.maximum(model.geom_friction[a], model.geom_friction[b])
        first, second = float(model.geom_solmix[a]), float(model.geom_solmix[b])
        weight = (.5 if first < mujoco.mjMINVAL and second < mujoco.mjMINVAL
                  else 0. if first < mujoco.mjMINVAL else 1. if second < mujoco.mjMINVAL
                  else first / (first + second))
        solref = (weight * model.geom_solref[a] + (1 - weight) * model.geom_solref[b]
                  if model.geom_solref[a, 0] > 0 and model.geom_solref[b, 0] > 0
                  else np.minimum(model.geom_solref[a], model.geom_solref[b]))
        solimp = weight * model.geom_solimp[a] + (1 - weight) * model.geom_solimp[b]
        condim = max(model.geom_condim[a], model.geom_condim[b])
    return {'friction': [friction[0], friction[0], friction[1], friction[2], friction[2]],
            'solref': solref.tolist(), 'solimp': solimp.tolist(), 'condim': int(condim),
            'margin': float(max(model.geom_margin[a], model.geom_margin[b])),
            'gap': float(max(model.geom_gap[a], model.geom_gap[b]))}


def production_audit(env, sonic_root):
    """Compile a baseline through the same runtime with only this profile off."""
    from humanoidbench.env import SceneEnv
    from g1_humanoidbench_tasks import configure
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    from g1_humanoidbench_bridge import SonicAdapter
    from g1_humanoidbench_i10_box_contact import PAIR_PREFIX, configure_task
    other = SceneEnv('factory', robot=True, task='I10')
    try:
        configure(other)
        other.task.pop('i10_box_contact')
        attach_camera_mounts(other)
        adapter = SonicAdapter(other, sonic_root)
        adapter.initialize()
        old, new = other.model, env.model
        for field in ('nq', 'nv', 'nu', 'njnt', 'nbody', 'ngeom', 'nmesh', 'neq'):
            assert getattr(old, field) == getattr(new, field), field
        arrays = ('body_pos', 'body_quat', 'body_mass', 'body_ipos', 'body_inertia', 'body_iquat',
                  'jnt_type', 'jnt_bodyid', 'jnt_qposadr', 'jnt_dofadr', 'jnt_pos', 'jnt_axis',
                  'jnt_range', 'jnt_limited', 'dof_armature', 'dof_damping', 'dof_frictionloss',
                  'geom_type', 'geom_bodyid', 'geom_dataid', 'geom_pos', 'geom_quat', 'geom_size',
                  'geom_contype', 'geom_conaffinity', 'geom_condim', 'geom_friction', 'geom_priority',
                  'geom_margin', 'geom_gap', 'geom_solref', 'geom_solimp', 'geom_solmix',
                  'mesh_vert', 'mesh_face', 'qpos0')
        for field in arrays:
            np.testing.assert_array_equal(getattr(old, field), getattr(new, field), err_msg=field)
        np.testing.assert_array_equal(other.data.qpos, env.data.qpos)
        np.testing.assert_array_equal(other.data.qvel, env.data.qvel)
        np.testing.assert_array_equal(other.data.ctrl, env.data.ctrl)
        existing = {old.pair(i).name: i for i in range(old.npair)}
        for name, index in existing.items():
            match = new.pair(name).id
            for field in ('geom1', 'geom2', 'dim', 'friction', 'solref', 'solimp', 'margin', 'gap'):
                np.testing.assert_array_equal(getattr(old, 'pair_' + field)[index],
                                              getattr(new, 'pair_' + field)[match])
        added = [i for i in range(new.npair) if new.pair(i).name.startswith(PAIR_PREFIX)]
        assert len(added) == 30 and new.npair == old.npair + len(added)
        rows = []
        box = new.geom('factory_c358').id
        for pair in added:
            assert box in (new.pair_geom1[pair], new.pair_geom2[pair])
            arm = int(new.pair_geom2[pair] if new.pair_geom1[pair] == box else new.pair_geom1[pair])
            baseline = effective_solver(new, arm, box)
            np.testing.assert_array_equal(new.pair_friction[pair], [3., 3., .015, .002, .002])
            assert new.pair_dim[pair] == 6
            np.testing.assert_array_equal(new.pair_solref[pair], baseline['solref'])
            np.testing.assert_array_equal(new.pair_solimp[pair], baseline['solimp'])
            assert new.pair_margin[pair] == baseline['margin'] and new.pair_gap[pair] == baseline['gap']
            rows.append({'pair': new.pair(pair).name, 'robot_body': new.body(int(new.geom_bodyid[arm])).name,
                         'robot_geom': new.geom(arm).name, 'friction_5': new.pair_friction[pair].tolist(),
                         'baseline_effective_contact': baseline})
        catalog = json.loads((ROOT / 'tasks/catalog40.json').read_text())['tasks']
        scopes = []
        for row in catalog:
            for scene in row['scenes']:
                task = {'id': row['id'], 'objects': list(row['objects'])}
                configure_task(scene, task)
                assert ('i10_box_contact' in task) == (scene == 'factory' and row['id'] == 'I10')
                scopes.append([scene, row['id']])
        return {'state_dimensions_unchanged': {key: int(getattr(new, key))
                    for key in ('nq', 'nv', 'nu', 'njnt', 'nbody', 'ngeom', 'nmesh', 'neq')},
                'identical_geometry_dynamics_and_general_contact_arrays': list(arrays),
                'initial_state_and_controls_unchanged': True,
                'unchanged_existing_pair_count': old.npair, 'added_I10_pairs': rows,
                'other_task_configuration_scopes_checked': scopes,
                'environment_contacts_not_overridden': ['floor', 'pallet', 'cart', 'conveyor'],
                'baseline_adapter_profile_disabled': True}
    finally:
        other.close()


def native_solver_audit():
    """Compare actual native contact records, including post-adapter edits."""
    from g1_humanoidbench_i10_box_contact import apply_mujoco, configure_task, sync_solver_parameters
    minimum = float(mujoco.mjMINVAL)
    cases = [
        ('higher_robot_priority', (0, 2), (1., 1.), ([.01, 1.], [.006, .8])),
        ('higher_carton_priority', (3, 0), (.3, .7), ([.01, 1.], [.006, .8])),
        ('weighted_positive', (0, 0), (.3, .7), ([.01, 1.], [.006, .8])),
        ('two_direct_references', (0, 0), (.3, .7), ([-1000., -50.], [-2000., -40.])),
        ('mixed_direct_reference', (0, 0), (.3, .7), ([.01, 1.], [-2000., -40.])),
        ('zero_mixing_weights', (0, 0), (0., 0.), ([.01, 1.], [.006, .8])),
        ('first_below_minimum', (0, 0), (minimum / 2, 1.), ([.01, 1.], [.006, .8])),
        ('second_below_minimum', (0, 0), (1., minimum / 2), ([.01, 1.], [.006, .8])),
        ('at_minimum_weights', (0, 0), (minimum, 2 * minimum), ([.01, 1.], [.006, .8])),
    ]
    rows = []
    for name, priorities, mixing, references in cases:
        root = ET.fromstring('''<mujoco><option gravity="0 0 0"/><worldbody>
          <body name="F11" pos="0 0 .1"><freejoint/>
            <geom name="factory_c358" type="box" size=".1 .1 .1" mass="1" condim="6"/>
          </body>
          <body name="g1_left_hand_test" pos="-.199 0 .1">
            <geom name="left_arm" type="box" size=".1 .1 .1" condim="6"/>
          </body>
          <body name="g1_right_hand_test" pos="2 0 .1">
            <geom name="right_arm" type="box" size=".1 .1 .1" condim="6"/>
          </body></worldbody></mujoco>''')
        for geom_name, index in (('factory_c358', 0), ('left_arm', 1)):
            geom = root.find(f'.//geom[@name="{geom_name}"]')
            geom.attrib.update(priority=str(priorities[index]), solmix=str(mixing[index]),
                solref=text(references[index]), margin=str([.003, .004][index]),
                gap=str([.001, .002][index]),
                solimp=('.8 .9 .002 .3 1' if index == 0 else '.9 .98 .001 .7 3'))
        native = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        task = {'id': 'I10', 'objects': ['F11']}
        configure_task('factory', task)
        apply_mujoco(root, task)
        explicit = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        for phase in ('xml_compilation', 'post_adapter_sync'):
            if phase == 'post_adapter_sync':
                for model in (native, explicit):
                    model.geom_priority[model.geom('left_arm').id] += 1
                    model.geom_solref[model.geom('left_arm').id] = [.004, 1.]
                sync_solver_parameters(explicit, task)
            data = []
            for model in (native, explicit):
                d = mujoco.MjData(model)
                mujoco.mj_forward(model, d)
                pair = {model.geom('factory_c358').id, model.geom('left_arm').id}
                contacts = [contact for contact in d.contact if {contact.geom1, contact.geom2} == pair]
                assert contacts, (name, phase)
                data.append([{'solref': contact.solref.copy(), 'solimp': contact.solimp.copy(),
                              'solreffriction': contact.solreffriction.copy(),
                              'includemargin': float(contact.includemargin)} for contact in contacts])
            assert len(data[0]) == len(data[1])
            for a, b in zip(*data):
                for field in ('solref', 'solimp', 'solreffriction', 'includemargin'):
                    np.testing.assert_array_equal(a[field], b[field], err_msg=f'{name}/{phase}/{field}')
            rows.append({'case': name, 'phase': phase, 'native_contact_count': len(data[0]),
                         'native_and_explicit_solver_records_identical': True,
                         'solref': data[0][0]['solref'].tolist(), 'solimp': data[0][0]['solimp'].tolist(),
                         'includemargin': data[0][0]['includemargin']})
    return rows


def robot_geom(model, side, part):
    mesh_name = f'g1_{side}_{part}_link'
    matches = [index for index in range(model.ngeom)
               if model.geom_contype[index] and model.geom_type[index] == mujoco.mjtGeom.mjGEOM_MESH
               and model.mesh(int(model.geom_dataid[index])).name == mesh_name]
    assert len(matches) == 1, (mesh_name, matches)
    return matches[0]


def geometry_bounds(model, geom):
    mesh = int(model.geom_dataid[geom])
    vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    points = vertices @ rotation.reshape(3, 3).T + model.geom_pos[geom]
    return points.min(0), points.max(0)


def fixture(model, part, variant):
    source = ET.parse(SOURCE).getroot()
    carton = source.find('.//body[@name="F11"]')
    box_geom = carton.find('geom[@name="factory_c358"]')
    root = ET.fromstring('''<mujoco model="i10_real_g1_contact_fixture">
      <compiler angle="radian"/>
      <option/>
      <default><geom friction=".8 .015 .002" condim="6" solref=".008 1"
          solimp=".95 .99 .001 .5 2"/></default>
      <asset/>
      <worldbody>
        <geom name="table" type="box" pos="0 0 .20" size="1 1 .05"/>
        <body name="carrier" gravcomp="1">
          <inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
          <joint name="carrier_x" type="slide" axis="1 0 0" damping="10" armature=".001"/>
          <joint name="carrier_z" type="slide" axis="0 0 1" damping="10" armature=".001"/>
        </body>
      </worldbody>
      <contact/>
      <actuator>
        <position name="carrier_x_servo" joint="carrier_x" kp="20000" kv="250"/>
        <position name="carrier_z_servo" joint="carrier_z" kp="20000" kv="250"/>
      </actuator>
    </mujoco>''')
    root.find('option').attrib.update(source.find('option').attrib)
    center_z = TABLE_Z + float(box_geom.get('pos').split()[2])
    root.find('.//body[@name="carrier"]').set('pos', f'0 0 {center_z}')
    box = ET.SubElement(root.find('worldbody'), 'body', name='F11', pos=f'0 0 {TABLE_Z}')
    for child in (carton.find('joint'), carton.find('inertial'), box_geom):
        box.append(copy.deepcopy(child))
    box.find('geom').set('name', 'production_carton')
    provenance = []
    for side, sign in (('left', 1), ('right', -1)):
        parts = [('elbow', -.09), ('hand_palm', .09)] if part == 'embrace' else [(part, 0.)]
        max_extent = max((geometry_bounds(model, robot_geom(model, side, subpart))[1][1]
                         - geometry_bounds(model, robot_geom(model, side, subpart))[0][1]) / 2
                         for subpart, _ in parts)
        jaw = ET.SubElement(root.find('.//body[@name="carrier"]'), 'body',
                            name='jaw_' + side, gravcomp='1',
                            pos=text([0, -sign * (.15 + max_extent + .012), 0]))
        ET.SubElement(jaw, 'inertial', pos='0 0 0', mass='.1', diaginertia='.001 .001 .001')
        ET.SubElement(jaw, 'joint', name='close_' + side, type='slide',
                      axis=text([0, sign, 0]), damping='2', armature='.001',
                      limited='true', range='-.05 .08')
        ET.SubElement(root.find('actuator'), 'motor', name='squeeze_' + side, joint='close_' + side)
        for subpart, x_offset in parts:
            geom = robot_geom(model, side, subpart)
            mesh_name = model.mesh(int(model.geom_dataid[geom])).name
            authored = next(g for g in source.findall('.//geom')
                            if g.get('mesh') == mesh_name and g.get('contype', '1') != '0')
            mesh = copy.deepcopy(source.find(f'./asset/mesh[@name="{mesh_name}"]'))
            root.find('asset').append(mesh)
            lo, hi = geometry_bounds(model, geom)
            center, extent = (lo + hi) / 2, (hi - lo) / 2
            # In the embrace fixture the actual palm and elbow surfaces are
            # placed along one tangent plane, 18 cm apart. This represents
            # distributed arm/hand contact without claiming articulated IK.
            shift = np.array([x_offset, sign * (max_extent - extent[1]), 0.])
            pad_name = 'pad_' + side + '_' + subpart
            pad = copy.deepcopy(authored)
            pad.set('name', pad_name)
            pad.set('pos', text(np.fromstring(authored.get('pos', '0 0 0'), sep=' ') - center + shift))
            pad.set('mass', '0')
            jaw.append(pad)
            properties = effective_solver(model, geom, model.geom('factory_c358').id)
            if variant == 'new':
                matches = [index for index in range(model.npair)
                           if {int(model.pair_geom1[index]), int(model.pair_geom2[index])}
                           == {geom, model.geom('factory_c358').id}]
                assert len(matches) == 1, (side, part, matches)
                pair = matches[0]
                properties = {key: getattr(model, 'pair_' + key)[pair].tolist()
                              for key in ('friction', 'solref', 'solimp')}
                properties.update(condim=int(model.pair_dim[pair]), margin=float(model.pair_margin[pair]),
                                  gap=float(model.pair_gap[pair]))
            ET.SubElement(root.find('contact'), 'pair', name='fixture_' + side + '_' + subpart,
                          geom1=pad_name, geom2='production_carton', **{
                              key: text(value) if isinstance(value, (list, tuple)) else str(value)
                              for key, value in properties.items()})
            provenance.append({'side': side, 'production_geom': model.geom(geom).name,
                               'mesh': mesh_name, 'mesh_sha256': hashlib.sha256(Path(mesh.get('file')).read_bytes()).hexdigest(),
                               'original_body_local_bounds_m': [lo.tolist(), hi.tolist()],
                               'recenter_translation_m': (-center).tolist(), 'fixture_translation_m': shift.tolist(),
                               'scale_changed': False, 'contact': properties})
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert m.neq == 0 and m.nq == 11 and m.nv == 10
    assert m.body_mass[m.body('F11').id] == model.body_mass[model.body('F11').id]
    np.testing.assert_allclose(m.geom_size[m.geom('production_carton').id], model.geom_size[model.geom('factory_c358').id])
    for side in ('left', 'right'):
        for subpart, _ in ([('elbow', -.09), ('hand_palm', .09)] if part == 'embrace' else [(part, 0.)]):
            original = robot_geom(model, side, subpart)
            pad = m.geom('pad_' + side + '_' + subpart).id
            old_mesh, new_mesh = int(model.geom_dataid[original]), int(m.geom_dataid[pad])
            old_vertices = model.mesh_vert[model.mesh_vertadr[old_mesh]:model.mesh_vertadr[old_mesh] + model.mesh_vertnum[old_mesh]]
            new_vertices = m.mesh_vert[m.mesh_vertadr[new_mesh]:m.mesh_vertadr[new_mesh] + m.mesh_vertnum[new_mesh]]
            np.testing.assert_array_equal(old_vertices, new_vertices)
            old_lo, old_hi = geometry_bounds(model, original)
            new_lo, new_hi = geometry_bounds(m, pad)
            np.testing.assert_allclose(old_hi - old_lo, new_hi - new_lo, atol=1e-10, rtol=0)
    return m, d, provenance


def run(model, part, variant, force):
    m, d, provenance = fixture(model, part, variant)
    box, carrier = m.body('F11').id, m.body('carrier').id
    cargo_geom, table_geom = m.geom('production_carton').id, m.geom('table').id
    pads = {index: ('left' if m.geom(index).name.startswith('pad_left_') else 'right')
            for index in range(m.ngeom) if m.geom(index).name.startswith('pad_')}
    initial_offset = d.xipos[box] - d.xpos[carrier]
    samples = []
    for step in range(round(7.2 / DT)):
        t = float(d.time)
        force_command = 0. if t < .3 else (force if t < 5.3 else -6.)
        d.ctrl[:] = [.25 * smooth(t, 2.8, 1.2), .20 * smooth(t, 1.4, 1.2), force_command, force_command]
        mujoco.mj_step(m, d)
        assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
        assert not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied)
        if step % 5:
            continue
        normal, support, penetration, vertical = dict(left=0., right=0.), False, 0., 0.
        for index, contact in enumerate(d.contact):
            if cargo_geom not in (contact.geom1, contact.geom2):
                continue
            other = contact.geom2 if contact.geom1 == cargo_geom else contact.geom1
            contact_force = np.zeros(6)
            mujoco.mj_contactForce(m, d, index, contact_force)
            penetration = max(penetration, -float(contact.dist))
            if other == table_geom:
                support |= contact_force[0] > .01
            if other in pads:
                normal[pads[other]] += max(0., float(contact_force[0]))
                world_force = contact.frame.reshape(3, 3).T @ contact_force[:3]
                vertical += float(world_force[2]) * (1. if contact.geom2 == cargo_geom else -1.)
        bottom = d.geom_xpos[cargo_geom, 2] - np.abs(d.geom_xmat[cargo_geom].reshape(3, 3)[2]) @ m.geom_size[cargo_geom]
        offset = d.xipos[box] - d.xpos[carrier]
        samples.append({'t_s': float(d.time), 'box_position_m': d.xipos[box].tolist(),
                        'vertical_slip_m': float(initial_offset[2] - offset[2]),
                        'bottom_clearance_m': float(bottom - TABLE_Z), 'normal_n': normal,
                        'jaw_vertical_contact_force_n': vertical, 'table_supported': bool(support),
                        'penetration_m': penetration})
    carry = [s for s in samples if 2.65 <= s['t_s'] <= 5.25]
    before_lift = [s for s in samples if 1.1 <= s['t_s'] <= 1.35]
    settled = [s for s in samples if s['t_s'] >= 6.7]
    released = [s for s in samples if s['t_s'] >= 6.0]
    near_release = min(samples, key=lambda s: abs(s['t_s'] - 5.29))
    result = {'geometry': part, 'variant': variant, 'squeeze_per_side_n': force,
              'carton_mass_kg': float(m.body_mass[box]), 'production_geometry': provenance,
              'held_during_lift_translate_hold': bool(all(s['vertical_slip_m'] < .025
                  and not s['table_supported'] and s['bottom_clearance_m'] > .12 for s in carry)),
              'released_to_table': bool(all(sum(s['normal_n'].values()) < .01 for s in released)
                  and all(s['table_supported'] for s in settled)),
              'release_drop_m': near_release['box_position_m'][2] - samples[-1]['box_position_m'][2],
              'max_carry_vertical_slip_m': max(s['vertical_slip_m'] for s in carry),
              'min_carry_bottom_clearance_m': min(s['bottom_clearance_m'] for s in carry),
              'mean_pre_lift_normal_n': {side: float(np.mean([s['normal_n'][side] for s in before_lift]))
                                         for side in ('left', 'right')},
              'mean_carry_normal_n': {side: float(np.mean([s['normal_n'][side] for s in carry]))
                                     for side in ('left', 'right')},
              'mean_carry_vertical_contact_force_n': float(np.mean([s['jaw_vertical_contact_force_n'] for s in carry])),
              'max_penetration_m': max(s['penetration_m'] for s in samples),
              'direct_cargo_forces': False, 'equality_constraints': m.neq,
              'warnings': {str(i): int(w.number) for i, w in enumerate(d.warning) if w.number}}
    return result, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    unchanged_sources = [SOURCE, ROOT / 'source/blender_master/factory.blend',
                         ROOT / 'scenes/factory/task40_authoring.json',
                         ROOT / 'isaac_assets/factory/native.usdc', ROOT / 'isaac_assets/factory/dual_render.usdc']
    hashes_before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in unchanged_sources}
    from humanoidbench.env import SceneEnv
    from g1_humanoidbench_tasks import configure
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    from g1_humanoidbench_bridge import SonicAdapter
    env = SceneEnv('factory', robot=True, task='I10')
    try:
        configure(env)
        attach_camera_mounts(env)
        sonic_root = Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')
        adapter = SonicAdapter(env, sonic_root)
        adapter.initialize()
        audit = production_audit(env, sonic_root)
        cases, traces = [], []
        for part in ('hand_palm', 'elbow', 'embrace'):
            for force in (2., 3., 6.):
                for variant in ('baseline', 'new'):
                    result, samples = run(env.model, part, variant, force)
                    cases.append(result)
                    traces.append({'case': {key: result[key] for key in ('geometry', 'variant', 'squeeze_per_side_n')},
                                   'samples': samples})
                    print(json.dumps({key: result[key] for key in ('geometry', 'variant', 'squeeze_per_side_n',
                        'held_during_lift_translate_hold', 'released_to_table', 'max_carry_vertical_slip_m')}), flush=True)
        solver_audit = native_solver_audit()
        report = {'scope': __doc__, 'mujoco_version': mujoco.__version__, 'elapsed_s': time.monotonic() - started,
                  'cases': cases, 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  'validator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  'production_adapter_provenance': adapter.provenance, 'production_audit': audit,
                  'native_solver_audit': solver_audit,
                  'sequence_s': {'settle': [0., .3], 'force_close': [.3, 1.4], 'lift': [1.4, 2.6],
                                 'translate': [2.8, 4.], 'hold': [4., 5.3], 'release_and_settle': [5.3, 7.2]},
                  'lift_m': .20, 'translation_m': .25, 'timestep_s': DT}
        report['acceptance_fixture'] = 'embrace: actual elbow and palm meshes 18 cm apart per side, tangent-plane aligned'
        report['diagnostic_fixtures'] = 'single palm and single elbow expose point-contact pitching and creep; all outcomes retained'
        report['status'] = 'passed' if (all(r['held_during_lift_translate_hold'] and r['released_to_table']
            and r['release_drop_m'] > .15 and not r['warnings'] for r in cases
            if r['variant'] == 'new' and r['geometry'] == 'embrace')
            and all(r['held_during_lift_translate_hold'] for r in cases
                    if r['variant'] == 'baseline' and r['geometry'] == 'embrace' and r['squeeze_per_side_n'] == 6.)
            and all(not r['held_during_lift_translate_hold'] for r in cases
                    if r['variant'] == 'baseline' and r['geometry'] == 'embrace' and r['squeeze_per_side_n'] in (2., 3.))
            and all(r['released_to_table'] and not r['warnings'] for r in cases)) else 'failed'
        assert hashes_before == {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in unchanged_sources}
        report['source_files_unchanged'] = hashes_before
        (args.output_dir / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        (args.output_dir / 'trace.json').write_text(json.dumps(traces, separators=(',', ':')))
        print(json.dumps({'status': report['status'], 'elapsed_s': report['elapsed_s']}), flush=True)
        raise SystemExit(0 if report['status'] == 'passed' else 1)
    finally:
        env.close()


if __name__ == '__main__':
    main()
