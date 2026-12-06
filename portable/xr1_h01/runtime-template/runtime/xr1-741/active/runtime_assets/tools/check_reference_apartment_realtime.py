"""Offline checks for the apartment task cloth profile; never starts DDS/PICO.

Run from the robocasa directory using the project's robocasa Python environment.
The full cloth profile is compiled and compared, but never stepped here. Timing
below is scene-only rigid physics, not a live SONIC throughput guarantee.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import mujoco
import numpy as np
import robocasa

from check_reference_apartment_scene import (
    assert_array, check_source_preservation, check_task_definitions,
    render_cameras, snapshot,
)
from g1_sonic_demo import initialize_pose


def make(task='A05', profile=None):
    kwargs = {} if profile is None else {'cloth_physics': profile}
    env = robocasa.make('G1ReferenceApartmentScene', layout_ids=102, style_ids=103,
        task_id=task, seed=0, has_renderer=False, has_offscreen_renderer=False,
        use_camera_obs=False, initialization_noise=None, control_freq=50, **kwargs)
    env.reset()
    env.hard_reset = False
    initialize_pose(env, 0.)
    return env


def model_data(env):
    return env.sim.model._model, env.sim.data._data


def compare_rigid(full, task):
    """Every non-cloth body, joint, contact geometry and robot actuator stays."""
    cloth_bodies = set(map(int, full.flex_vertbodyid)) - {0}
    body_count = joint_count = 0
    for i in range(1, full.nbody):
        name = full.body(i).name
        if i in cloth_bodies:
            continue
        other = task.body(name).id
        for attr in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat',
                     'body_pos', 'body_quat', 'body_gravcomp'):
            assert_array(getattr(task, attr)[other], getattr(full, attr)[i], name+': '+attr)
        assert full.body_jntnum[i] == task.body_jntnum[other]
        body_count += 1
        for local in range(full.body_jntnum[i]):
            fj, tj = int(full.body_jntadr[i]+local), int(task.body_jntadr[other]+local)
            assert full.joint(fj).name == task.joint(tj).name
            for attr in ('jnt_type', 'jnt_range', 'jnt_pos', 'jnt_axis', 'jnt_limited',
                         'jnt_stiffness', 'jnt_solref', 'jnt_solimp', 'jnt_margin'):
                assert_array(getattr(task, attr)[tj], getattr(full, attr)[fj], name+': '+attr)
            width = {mujoco.mjtJoint.mjJNT_FREE: 6, mujoco.mjtJoint.mjJNT_BALL: 3}.get(full.jnt_type[fj], 1)
            fa, ta = int(full.jnt_dofadr[fj]), int(task.jnt_dofadr[tj])
            for attr in ('dof_armature', 'dof_damping', 'dof_frictionloss'):
                assert_array(getattr(task, attr)[ta:ta+width], getattr(full, attr)[fa:fa+width], name+': '+attr)
            joint_count += 1
    assert full.ngeom == task.ngeom
    for i in range(full.ngeom):
        name = full.geom(i).name
        other = task.geom(name).id
        for attr in ('geom_type', 'geom_size', 'geom_pos', 'geom_quat', 'geom_group',
                     'geom_contype', 'geom_condim', 'geom_friction',
                     'geom_solref', 'geom_solimp', 'geom_solmix', 'geom_margin',
                     'geom_gap', 'geom_priority', 'geom_rgba'):
            assert_array(getattr(task, attr)[other], getattr(full, attr)[i], name+': '+attr)
        expected_affinity = (0 if task.body_weldid[task.geom_bodyid[other]] == 0
                             and full.geom_contype[i] == full.geom_conaffinity[i] == 1
                             else full.geom_conaffinity[i])
        assert task.geom_conaffinity[other] == expected_affinity, name
    assert full.nu == task.nu == 43
    for i in range(full.nu):
        assert full.actuator(i).name == task.actuator(i).name
        assert full.joint(int(full.actuator_trnid[i, 0])).name == task.joint(int(task.actuator_trnid[i, 0])).name
        for attr in ('actuator_gear', 'actuator_ctrlrange', 'actuator_forcerange',
                     'actuator_ctrllimited', 'actuator_forcelimited', 'actuator_gainprm',
                     'actuator_biasprm', 'actuator_dynprm'):
            assert_array(getattr(task, attr)[i], getattr(full, attr)[i], 'actuator '+attr)
    for attr in ('timestep', 'integrator', 'solver', 'iterations', 'jacobian',
                 'gravity', 'cone', 'impratio', 'tolerance', 'ls_iterations',
                 'ls_tolerance', 'noslip_iterations', 'noslip_tolerance',
                 'disableflags', 'enableflags'):
        assert_array(getattr(task.opt, attr), getattr(full.opt, attr), 'task physics option '+attr, atol=1e-10)
    assert task.neq == 1
    fe, te = full.equality('task_bin_linkage').id, task.equality('task_bin_linkage').id
    for attr in ('eq_type', 'eq_active0', 'eq_solref', 'eq_solimp', 'eq_data'):
        assert_array(getattr(task, attr)[te], getattr(full, attr)[fe], 'passive bin linkage '+attr)
    for attr in ('eq_obj1id', 'eq_obj2id'):
        assert full.joint(int(getattr(full, attr)[fe])).name == task.joint(int(getattr(task, attr)[te])).name
    return {'bodies_checked': body_count, 'joints_checked': joint_count,
            'geometries_checked': int(full.ngeom), 'native_actuators_checked': 43,
            'solver_options_unchanged': True, 'passive_bin_linkage_unchanged': True}


def compare_flex(full, full_data, task, task_data):
    assert full.nflex == task.nflex == 0
    assert full.nv == task.nv
    assert full.nq == task.nq
    np.testing.assert_array_equal(full.tex_data, task.tex_data)
    return {'deformable_objects': 0, 'profile_dofs_identical': True}


def check_pair_permissions(before, after):
    """Check all geom/flex pairs, including robot, objects and active textiles."""
    fixed = np.concatenate((after.body_weldid[after.geom_bodyid] == 0, np.array([
        np.all(after.body_weldid[after.flex_vertbodyid[
            after.flex_vertadr[i]:after.flex_vertadr[i]+after.flex_vertnum[i]
        ]] == 0) for i in range(after.nflex)
    ], dtype=bool)))
    old_type = np.concatenate((before.geom_contype, before.flex_contype))
    old_affinity = np.concatenate((before.geom_conaffinity, before.flex_conaffinity))
    new_type = np.concatenate((after.geom_contype, after.flex_contype))
    new_affinity = np.concatenate((after.geom_conaffinity, after.flex_conaffinity))
    old_pairs = ((old_type[:, None] & old_affinity[None, :]) |
                 (old_affinity[:, None] & old_type[None, :])) != 0
    new_pairs = ((new_type[:, None] & new_affinity[None, :]) |
                 (new_affinity[:, None] & new_type[None, :])) != 0
    np.testing.assert_array_equal(old_pairs[~fixed], new_pairs[~fixed])
    changed = old_pairs != new_pairs
    assert not np.any(changed & ~(fixed[:, None] & fixed[None, :]))
    assert np.any(changed)
    return {'all_movable_pair_permissions_preserved': True,
            'tested_pair_matrix_shape': list(changed.shape),
            'only_fixed_fixed_permissions_removed': True}


def check_reset(env, initial):
    model, data = model_data(env)
    mujoco.mj_integratePos(model, data.qpos, np.full(model.nv, .01), .1)
    for name in initial:
        if name != 'qpos':
            getattr(data, name)[:] = .1
    data.time = 1.
    env.reset()
    initialize_pose(env, 0.)
    for name, value in initial.items():
        assert_array(getattr(data, name), value, 'soft reset '+name, atol=1e-10)
    assert data.time == 0.


def pin_source(source_path, *, filter_fixed=False):
    """Compile source scene in memory with the same pinning, no new source files."""
    root = ET.parse(source_path).getroot()
    for element in root.iter():
        if element.get('file'):
            element.set('file', str(source_path.parent/element.get('file')))
    for flex in root.iter('flexcomp'):
        count = len(flex.get('point').split())//3
        for pin in list(flex.findall('pin')):
            flex.remove(pin)
        ET.SubElement(flex, 'pin', id=' '.join(map(str, range(count))))
    root.find('option').set('jacobian', 'sparse')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    assert model.nu == 0 and np.all(model.flex_rigid)
    if filter_fixed:
        fixed = model.body_weldid[model.geom_bodyid] == 0
        selected = fixed & (model.geom_contype == 1) & (model.geom_conaffinity == 1)
        model.geom_conaffinity[selected] = 0
        model.flex_conaffinity[:] = 0
        for body in range(model.nbody):
            start, count = int(model.body_geomadr[body]), int(model.body_geomnum[body])
            if count:
                model.body_conaffinity[body] = np.bitwise_or.reduce(model.geom_conaffinity[start:start+count])
    return model


def physics_check(source_path):
    original = pin_source(source_path)
    original_data = mujoco.MjData(original)
    mujoco.mj_forward(original, original_data)
    model = pin_source(source_path, filter_fixed=True)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial_contacts = {'before': int(original_data.ncon), 'after': int(data.ncon)}
    assert model.opt.timestep == .002
    cloth_initial = data.flexvert_xpos.copy()
    toy = model.body('task_toy').id
    start = data.xpos[toy].copy()
    cycles_ms = []
    free_bodies = [int(model.jnt_bodyid[i]) for i in range(model.njnt)
                   if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
    starts = data.xpos[free_bodies].copy()
    for _ in range(250):
        before = time.perf_counter()
        mujoco.mj_step(model, data, nstep=10)
        cycles_ms.append((time.perf_counter()-before)*1000)
        mujoco.mj_step(original, original_data, nstep=10)
        np.testing.assert_array_equal(data.qpos, original_data.qpos)
        np.testing.assert_array_equal(data.qvel, original_data.qvel)
        assert data.nefc == original_data.nefc
        assert not np.any(data.warning.number), data.warning.number
        assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    max_drift = float(np.linalg.norm(data.xpos[free_bodies]-starts, axis=1).max())
    assert max_drift < .10, ('initial props did not settle near source pose', max_drift)
    assert_array(data.flexvert_xpos, cloth_initial, 'pinned cloth after 5 seconds', atol=1e-10)
    settled = data.xpos[toy].copy()
    contacts = set()
    force = np.array([-3., 0., 0.])
    data.xfrc_applied[toy, :3] = force
    original_data.xfrc_applied[toy, :3] = force
    for step in range(1100):
        if step == 100:
            pushed = data.xpos[toy].copy()
            data.xfrc_applied[:] = 0.
            original_data.xfrc_applied[:] = 0.
        mujoco.mj_step(model, data)
        mujoco.mj_step(original, original_data)
        np.testing.assert_array_equal(data.qpos, original_data.qpos)
        np.testing.assert_array_equal(data.qvel, original_data.qvel)
        for contact in data.contact:
            ids = [int(g) for g in contact.geom]
            if min(ids) < 0:
                continue
            bodies = [int(model.geom_bodyid[g]) for g in ids]
            if toy in bodies:
                contacts.add(model.geom(ids[1-bodies.index(toy)]).name)
        assert not np.any(data.warning.number), data.warning.number
        assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    final = data.xpos[toy].copy()
    pushed_distance = float(np.linalg.norm(pushed[:2]-settled[:2]))
    drop = float(settled[2]-final[2])
    assert pushed_distance > .03, pushed_distance
    assert drop > .2, (settled.tolist(), final.tolist(), drop)
    assert any('floor' in name or 'tile_' in name for name in contacts), contacts
    assert_array(data.flexvert_xpos, cloth_initial, 'pinned cloth after push', atol=1e-10)
    return {'scene_only_no_robot': True, 'settling_simulation_s': 5.,
            'max_free_body_settling_displacement_m': max_drift,
            'physics_10_substeps_ms': {'mean': float(np.mean(cycles_ms)), 'p95': float(np.percentile(cycles_ms, 95)), 'max': float(max(cycles_ms))},
            'toy_initial_xyz': start.tolist(), 'toy_settled_xyz': settled.tolist(),
            'toy_force_N': force.tolist(), 'force_duration_s': .2,
            'toy_pushed_xy_distance_m': pushed_distance, 'toy_final_xyz': final.tolist(),
            'toy_drop_m': drop, 'toy_contacts': sorted(contacts),
            'pinned_cloth_unchanged': True, 'numeric_warnings': data.warning.number.tolist(),
            'unfiltered_and_filtered_trajectories_bitwise_identical': True,
            'initial_contacts': initial_contacts,
            'final_contacts': {'before': int(original_data.ncon), 'after': int(data.ncon)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent/'reference-apartment-realtime-test')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {'status': 'failed', 'external_dds_started': False, 'task_completion_tested': False,
              'limitations': ['No live SONIC/PICO test in this script.', 'Active cloth profiles are checked by compilation, not a long stability run.', 'Scene-only timings exclude robot control, rendering and stream publishing.']}
    full = task = None
    try:
        print('Compile default full and task A05 profiles', flush=True)
        full, task = make(), make(profile='task')
        fm, fd = model_data(full)
        tm, td = model_data(task)
        assert full.cloth_physics == 'full'
        assets = full.scene_path.parent
        originals = {name: hashlib.sha256((assets/name).read_bytes()).hexdigest() for name in ('scene.xml', 'robocasa.xml')}
        source = mujoco.MjModel.from_xml_path(str(assets/'scene.xml'))
        report['full_source_preservation'] = check_source_preservation(source, source, fm)
        report['rigid_physics_preservation'] = compare_rigid(fm, tm)
        report['flex_geometry_preservation'] = compare_flex(fm, fd, tm, td)
        report['collision_pair_permissions'] = check_pair_permissions(fm, tm)
        report['runtime_profile'] = task.scene_provenance['cloth_physics']
        report['dofs'] = {'full': int(fm.nv), 'task_A05': int(tm.nv), 'removed': int(fm.nv-tm.nv)}
        report['task_references'] = check_task_definitions(task.task_definitions, tm)
        output = args.output_dir/'A05'
        output.mkdir()
        report['A05_render_ms'] = render_cameras(task, output, overview=False)
        initial = snapshot(td)
        initial_profile = json.loads(json.dumps(task.scene_provenance['cloth_physics']))
        check_reset(task, initial)
        assert task.scene_provenance['cloth_physics'] == initial_profile
        report['soft_reset_restores_complete_state'] = True
        report['soft_reset_preserves_filter_provenance'] = True
        full.close(); full = None
        task.close(); task = None
        rebuilt = make(profile='task')
        try:
            for name, value in initial.items():
                assert_array(getattr(model_data(rebuilt)[1], name), value, 'same-seed rebuild '+name, atol=1e-10)
            report['same_seed_rebuild_restores_complete_state'] = True
        finally:
            rebuilt.close()
        report['task_mapping'] = {}
        for task_id, active in [('A02', None), ('A03', None), ('A05', None)]:
            print('Compile task mapping', task_id, flush=True)
            env = make(task_id, profile='task')
            try:
                model, _ = model_data(env)
                names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, i)
                         for i in range(model.nflex) if not model.flex_rigid[i]]
                assert names == ([active] if active else []), (task_id, names)
                assert model.nv == report['dofs']['task_A05'] + ({'task_clothes': 380, 'task_towel': 481}[active]*3 if active else 0)
                check_task_definitions(env.task_definitions, model)
                pair_check = check_pair_permissions(fm, model)
                report['task_mapping'][task_id] = {'active_cloth': names, 'nv': int(model.nv),
                    'grasp_vertices_valid': True, 'collision_pair_permissions': pair_check}
            finally:
                env.close()
        print('Check pinned source stability and toy contacts', flush=True)
        report['scene_physics'] = physics_check(assets/'scene.xml')
        assert originals == {name: hashlib.sha256((assets/name).read_bytes()).hexdigest() for name in originals}
        report['source_files_unchanged'] = originals
        report['status'] = 'passed'
        print('PASS', args.output_dir, flush=True)
    except BaseException as exc:
        report['error'] = str(exc)
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        if full is not None:
            full.close()
        if task is not None:
            task.close()
        (args.output_dir/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
