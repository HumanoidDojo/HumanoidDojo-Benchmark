"""Check the imported apartment, native G1, cameras and resets without DDS/PICO.

This is an import / short simulation smoke check, not a task completion or
walking-policy evaluation. The current rigid source has no deformable cloth.
"""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import mujoco
import numpy as np
from PIL import Image
import robocasa
from robocasa.models.scenes.scene_registry import unpack_layout_ids, unpack_style_ids
from g1_sonic_demo import initialize_pose
from g1_tactile import SimTactile


ENVIRONMENT = 'G1ReferenceApartmentScene'
LAYOUT, STYLE = 102, 103


def flex_id(model, name):
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
    assert index >= 0, ('Missing flex', name)
    return index


def flex_name(model, index):
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, index)


def make(task_id='A05'):
    env = robocasa.make(ENVIRONMENT, layout_ids=LAYOUT, style_ids=STYLE,
        task_id=task_id, seed=0, has_renderer=False, has_offscreen_renderer=False,
        use_camera_obs=False, initialization_noise=None, control_freq=50)
    env.reset()
    env.hard_reset = False
    initialize_pose(env, 0.)
    return env


def assert_array(actual, expected, label, *, atol=3e-6):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=3e-6,
                               err_msg=label)


def body_map(source, model):
    """Source flex-generated bodies are named; their slide joints may be unnamed."""
    mapping = {0: 0}
    for index in range(1, source.nbody):
        name = source.body(index).name
        assert name, ('Unnamed source body', index)
        mapping[index] = model.body(name).id
    return mapping


def geom_map(source, model):
    result = {}
    for index in range(source.ngeom):
        name = source.geom(index).name
        assert name, ('Unnamed source geometry', index)
        try:
            result[index] = model.geom(name).id
        except KeyError:
            # Arena reserves the literal name floor for robosuite's floor API.
            assert name == 'floor', name
            candidates = [i for i in range(model.ngeom)
                          if (model.geom(i).name or '').endswith('floor_collision')]
            assert len(candidates) == 1, candidates
            result[index] = candidates[0]
    return result


def check_source_preservation(source, scene, model):
    """Compare compiled physics, including every generated cloth vertex body."""
    assert scene.nu == 0 and model.nu == 43
    assert source.nflex == scene.nflex == model.nflex == 0
    for attr in ('timestep', 'integrator', 'solver', 'iterations', 'gravity',
                 'cone', 'impratio', 'tolerance', 'ls_iterations', 'ls_tolerance',
                 'noslip_iterations', 'noslip_tolerance', 'disableflags', 'enableflags'):
        assert_array(getattr(model.opt, attr), getattr(source.opt, attr),
                     'source physics option: '+attr, atol=1e-10)
    assert model.opt.jacobian == mujoco.mjtJacobian.mjJAC_SPARSE
    bm, gm = body_map(source, model), geom_map(source, model)
    jm = {}
    for source_body, destination_body in bm.items():
        if source_body == 0:
            continue
        for attr in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat',
                     'body_pos', 'body_quat', 'body_gravcomp'):
            assert_array(getattr(model, attr)[destination_body],
                         getattr(source, attr)[source_body],
                         f'{source.body(source_body).name}: {attr}')
        assert model.body_jntnum[destination_body] == source.body_jntnum[source_body]
        for local in range(source.body_jntnum[source_body]):
            sj = int(source.body_jntadr[source_body] + local)
            dj = int(model.body_jntadr[destination_body] + local)
            jm[sj] = dj
            for attr in ('jnt_type', 'jnt_pos', 'jnt_axis', 'jnt_range',
                         'jnt_limited', 'jnt_stiffness', 'jnt_solref',
                         'jnt_solimp', 'jnt_margin'):
                assert_array(getattr(model, attr)[dj], getattr(source, attr)[sj],
                             f'joint {sj}: {attr}')
            width = 6 if source.jnt_type[sj] == mujoco.mjtJoint.mjJNT_FREE else (
                3 if source.jnt_type[sj] == mujoco.mjtJoint.mjJNT_BALL else 1)
            sv, dv = source.jnt_dofadr[sj], model.jnt_dofadr[dj]
            for attr in ('dof_armature', 'dof_damping', 'dof_frictionloss'):
                assert_array(getattr(model, attr)[dv:dv+width],
                             getattr(source, attr)[sv:sv+width], f'joint {sj}: {attr}')
    for sg, dg in gm.items():
        for attr in ('geom_type', 'geom_size', 'geom_pos', 'geom_quat',
                     'geom_contype', 'geom_conaffinity', 'geom_condim',
                     'geom_friction', 'geom_solref', 'geom_solimp',
                     'geom_solmix', 'geom_margin', 'geom_gap', 'geom_priority'):
            assert_array(getattr(model, attr)[dg], getattr(source, attr)[sg],
                         f'{source.geom(sg).name}: {attr}')
        # Visibility groups do not select physics after source inertias have
        # been made explicit. All source visual walls remain in sensor views.
        expected_group = 0 if source.geom_group[sg] == 2 else 1
        assert model.geom_group[dg] == expected_group, source.geom(sg).name
    flexes = {}
    per_flex = ('dim', 'vertnum', 'edgenum', 'elemnum', 'radius', 'stiffness',
                'damping', 'edgestiffness', 'edgedamping', 'edgeequality',
                'contype', 'conaffinity', 'condim', 'friction', 'solref',
                'solimp', 'margin', 'gap', 'priority', 'solmix', 'internal',
                'selfcollide', 'rigid', 'flatskin', 'activelayers', 'centered')
    for sf in range(source.nflex):
        name = flex_name(source, sf)
        df = flex_id(model, name)
        for attr in per_flex:
            assert_array(getattr(model, 'flex_'+attr)[df],
                         getattr(source, 'flex_'+attr)[sf], name+': '+attr)
        sa, da = source.flex_vertadr[sf], model.flex_vertadr[df]
        count = int(source.flex_vertnum[sf])
        for attr in ('flex_vert', 'flex_vert0'):
            assert_array(getattr(model, attr)[da:da+count],
                         getattr(source, attr)[sa:sa+count], name+': '+attr)
        assert_array(model.flex_vertbodyid[da:da+count],
                     [bm[int(i)] for i in source.flex_vertbodyid[sa:sa+count]],
                     name+': vertex body mapping', atol=0.)
        flexes[name] = count
    assert flexes == {}, flexes
    # Both flex arrays have the same order; edge/triangle topology stays intact.
    for attr in ('flex_edge', 'flex_elem', 'flex_elemlayer', 'flex_texcoord'):
        assert_array(getattr(model, attr), getattr(source, attr), attr)
    assert source.neq == scene.neq == model.neq
    for se in range(source.neq):
        name = source.equality(se).name
        de = model.equality(name).id if name else se
        for attr in ('eq_type', 'eq_active0', 'eq_solref', 'eq_solimp', 'eq_data'):
            assert_array(getattr(model, attr)[de], getattr(source, attr)[se],
                         f'equality {name}: {attr}')
        if source.eq_type[se] == mujoco.mjtEq.mjEQ_JOINT:
            assert model.eq_obj1id[de] == jm[int(source.eq_obj1id[se])]
            assert model.eq_obj2id[de] == jm[int(source.eq_obj2id[se])]
        else:
            assert source.eq_type[se] == mujoco.mjtEq.mjEQ_FLEX
            sf = int(source.eq_obj1id[se])
            assert model.eq_obj1id[de] == flex_id(model, flex_name(source, sf))
            assert model.eq_obj2id[de] == source.eq_obj2id[se] == -1
    linkage = model.equality('task_bin_linkage').id
    assert model.joint(int(model.eq_obj1id[linkage])).name == 'task_bin_lid_joint'
    assert model.joint(int(model.eq_obj2id[linkage])).name == 'task_bin_pedal_joint'
    assert_array(model.eq_data[linkage, :5], [0., 3.2, 0., 0., 0.], 'passive bin ratio')
    for actuator in range(model.nu):
        joint = int(model.actuator_trnid[actuator, 0])
        assert (model.joint(joint).name or '').startswith(('robot0_', 'gripper0_')), model.actuator(actuator).name
    native_roots = [j for j in range(model.njnt)
                    if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                    and (model.joint(j).name or '').startswith('robot0_')]
    assert len(native_roots) == 1 and model.njnt == source.njnt + 44
    assert not any((model.body(i).name or '').startswith('g1_') for i in range(model.nbody))
    return dict(source_bodies_checked=len(bm)-1, source_joints_checked=len(jm),
                source_geometries_checked=len(gm), flex_vertices=flexes,
                equality_count=int(source.neq), passive_bin_linkage_preserved=True,
                actuators=int(model.nu), native_g1_count=1,
                source_physics_options_preserved_with_sparse_jacobian=True,
                source_geometry_shape_contacts_body_inertias_and_joints_preserved=True)


def check_task_definitions(tasks, model):
    assert [task['id'] for task in tasks] == ['A02', 'A03', 'A05']
    for task in tasks:
        name = task['object']
        if name in ('task_clothes', 'task_towel'):
            flex = flex_id(model, name)
        else:
            model.body(name)
        model.body(task['source'])
        model.body(task['destination'])
        for stage in task['stages']:
            if 'joint' in stage:
                model.joint(stage['joint'])
            for key in ('site', 'grasp_site'):
                if key in stage:
                    model.site(stage[key])
            if 'grasp_vertex' in stage:
                assert 0 <= stage['grasp_vertex'] < model.flex_vertnum[flex]
        region = np.asarray(task['success']['region'])
        assert region.shape == (6,) and np.isfinite(region).all()
        assert np.all(region[3:] > region[:3])
    by_id = {task['id']: task for task in tasks}
    assert by_id['A03']['success']['mandatory_g1_foot_contact']
    assert by_id['A03']['success']['requires_foot_contact_during_release']
    assert model.nflex == 0
    for removed in ('task_clothes', 'task_towel'):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, removed) == -1
    return dict(task_count=len(tasks), references_and_grasp_vertices_valid=True,
                task_completion_tested=False)


def penetration_audit(model, data):
    result = []
    for contact in data.contact:
        ids = [int(i) for i in contact.geom]
        # Cloth contacts use geom=-1; look up their separate flex identifiers.
        names = []
        for side, index in enumerate(ids):
            if index >= 0:
                names.append(model.geom(index).name or '')
            else:
                flex = int(contact.flex[side])
                names.append('flex:'+flex_name(model, flex) if flex >= 0 else 'unnamed_contact')
        robot = [name.startswith(('robot0_', 'gripper0_')) for name in names]
        if contact.dist < -.0001 and sum(robot) == 1:
            scene_name = names[robot.index(False)]
            if 'floor' not in scene_name:
                result.append(dict(geoms=names, depth_m=float(-contact.dist)))
    return result


def render_cameras(env, output, *, overview):
    controller = env.robots[0].composite_controller
    model, data = controller.model, controller.data
    original_qpos = data.qpos.copy()
    renderer = mujoco.Renderer(model, width=960, height=720)
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    options.flexgroup[:] = 1
    camera = mujoco.MjvCamera()
    env.configure_viewer_camera(camera)
    cameras = {'main': camera, 'head': 'robot0_head',
               'left_wrist': 'robot0_left_eye_in_hand',
               'right_wrist': 'robot0_eye_in_hand'}
    durations = {}
    try:
        for name, cam in cameras.items():
            start = time.perf_counter()
            renderer.update_scene(data, camera=cam, scene_option=options)
            frame = renderer.render()
            durations[name] = (time.perf_counter()-start)*1000
            assert frame.std() > 5., (name, float(frame.std()))
            Image.fromarray(frame).save(output/(name+'.png'))
        if overview:
            # Cutaway is deliberately restricted to this inspection image.
            # Restore all groups before any actual robot sensor view or step.
            source = mujoco.MjModel.from_xml_path(str(env.scene_path.with_name('scene.xml')))
            mapping = geom_map(source, model)
            groups = model.geom_group.copy()
            try:
                for sg, dg in mapping.items():
                    if source.geom_group[sg] in (3, 4, 5):
                        model.geom_group[dg] = source.geom_group[sg]
                camera.lookat[:] = [5.5, 6., .2]
                camera.distance = 15.
                camera.azimuth = 90.
                camera.elevation = -90.
                renderer.update_scene(data, camera=camera, scene_option=options)
                frame = renderer.render()
                assert frame.std() > 5.
                Image.fromarray(frame).save(output/'overview_cutaway.png')
            finally:
                model.geom_group[:] = groups
        np.testing.assert_array_equal(data.qpos, original_qpos)
    finally:
        renderer.close()
    return durations


def snapshot(data):
    return {name: getattr(data, name).copy() for name in
            ('qpos', 'qvel', 'ctrl', 'act', 'qacc_warmstart', 'qfrc_applied', 'xfrc_applied')}


def check_task(args, task, *, detailed):
    print('CHECK', task['id'], flush=True)
    env = make(task['id'])
    try:
        controller = env.robots[0].composite_controller
        model, data = controller.model, controller.data
        initial = snapshot(data)
        initial_time = float(data.time)
        spawn = np.asarray(env.task_definition['spawn'])
        base = controller.balance.free_qadr
        assert_array(data.qpos[base:base+2], spawn[:2], 'task spawn', atol=1e-9)
        assert_array(data.qpos[base+3:base+7],
                     [np.cos(np.deg2rad(spawn[2])/2), 0., 0., np.sin(np.deg2rad(spawn[2])/2)],
                     'task heading', atol=1e-9)
        penetrations = penetration_audit(model, data)
        assert not penetrations, (task['id'], penetrations)
        result = dict(task=task['id'], spawn=env.task_definition['spawn'],
                      source_task_spawn=task['spawn'],
                      initial_robot_scene_penetrations=penetrations)
        if task['id'] == 'A03':
            target = data.site_xpos[model.site('task_bottle_grasp').id]
            offset = target[:2] - data.qpos[base:base+2]
            heading = np.deg2rad(spawn[2])
            forward = float(offset @ np.array([np.cos(heading), np.sin(heading)]))
            right = float(offset @ np.array([np.sin(heading), -np.cos(heading)]))
            assert .4 < forward < .6 and .1 < right < .25, (forward, right)
            result['bottle_relative_to_base_m'] = {'forward': forward, 'right': right}
        output = args.output_dir/task['id']
        output.mkdir()
        if detailed:
            source = mujoco.MjModel.from_xml_path(str(env.scene_path.with_name('scene.xml')))
            scene = mujoco.MjModel.from_xml_path(str(env.scene_path))
            result['source_preservation'] = check_source_preservation(source, scene, model)
            tasks = json.loads(env.scene_path.with_name('tasks.json').read_text())
            result['task_definitions'] = check_task_definitions(tasks, model)
        result['render_ms'] = render_cameras(env, output, overview=args.overview and detailed)
        tactile = SimTactile(model, data).sample()
        assert len(tactile['taxel_normal_force_N']) == 66
        assert np.isfinite(tactile['taxel_normal_force_N']).all()
        start = time.perf_counter()
        for _ in range(args.steps):
            env.step(controller.create_action())
            assert all(np.isfinite(value).all() for value in (data.qpos, data.qvel, data.ctrl))
            assert not np.any(data.warning.number), data.warning.number
        tactile = SimTactile(model, data).sample()
        for field in ('taxel_normal_force_N', 'normal_force_N', 'force_world_N'):
            assert np.isfinite(tactile[field]).all(), field
        result.update(actual_env_steps=args.steps, simulation_time_s=float(data.time-initial_time),
                      step_wall_s=time.perf_counter()-start, tactile_taxels=66,
                      numeric_warnings=data.warning.number.tolist())
        if detailed:
            # Perturb every movable task prop, door, pedal and native G1 DOF.
            mujoco.mj_integratePos(model, data.qpos, np.full(model.nv, .01), .1)
            data.qvel[:] = .1
            data.ctrl[:] = .1
            data.qacc_warmstart[:] = .1
            data.qfrc_applied[:] = .1
            data.xfrc_applied[:] = .1
            data.time += 1.
            env.reset()
            initialize_pose(env, 0.)
            for name, value in initial.items():
                assert_array(getattr(data, name), value, 'complete soft reset: '+name, atol=1e-10)
            assert data.time == initial_time
            result['soft_reset_restores_complete_state'] = True
        result['status'] = 'passed'
    finally:
        env.close()
    if detailed:
        rebuilt = make(task['id'])
        try:
            for name, value in initial.items():
                assert_array(getattr(rebuilt.sim.data, name), value,
                             'same-arguments rebuild: '+name, atol=1e-10)
            result['same_arguments_rebuild_restores_complete_state'] = True
        finally:
            rebuilt.close()
    print('PASS', task['id'], flush=True)
    return result


def check_launch_reset(output):
    """Run the actual launcher / R-rebuild lifecycle with external DDS replaced."""
    import g1_sonic_demo as launcher
    states, closed = [], []

    class NoDDS:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            closed.append(True)

    def run(env, sonic, args):
        assert env.__class__.__name__ == ENVIRONMENT
        assert args.style == STYLE and args.spawn_backoff == 0.
        assert args.apartment_task == 'A03' and env.task_id == 'A03'
        states.append(env.sim.data.qpos.copy())
        if len(states) == 1:
            mujoco.mj_integratePos(env.sim.model._model, env.sim.data.qpos,
                                  np.full(env.sim.model.nv, .01), .1)
            return True
        np.testing.assert_array_equal(states[0], states[1])
        return False

    with patch.object(launcher, 'SonicProcess', NoDDS), patch.object(launcher, 'run', run):
        launcher.main(['--layout', str(LAYOUT), '--headless', '--apartment-task', 'A03',
                       '--output-dir', str(output)])
    assert len(states) == 2 and len(closed) == 2
    metadata = json.loads((output/'provenance.json').read_text())
    assert metadata['imported_scene']['layout_id'] == LAYOUT
    return dict(environment_routed=True, selected_style=STYLE, selected_task='A03',
                reset_restores_complete_qpos=True, replaced_sonic_sessions_closed=2,
                external_dds_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=3,
                        help='Actual 50 Hz environment steps per task; default 3.')
    parser.add_argument('--overview', action='store_true',
                        help='Also render a temporary walls/ceiling cutaway overview.')
    args = parser.parse_args()
    if not 1 <= args.steps <= 10:
        parser.error('--steps must be between 1 and 10 for this brief smoke test')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = dict(status='failed', tasks=[], live_sonic_tested=False,
                  task_completion_tested=False, cloth_physics_enabled=False,
                  limitations=['Short import smoke check; no policy or expert task execution.',
                               'No live SONIC/DDS, PICO, GUI or long-duration cloth stability test.'])
    try:
        assert LAYOUT not in unpack_layout_ids(-3)
        assert STYLE not in unpack_style_ids(-3)
        root = Path(robocasa.__file__).resolve().parent / (
            'models/assets/scenes/imported/realism_refinement_v2_rigid_20261020')
        tasks = json.loads((root/'tasks.json').read_text())
        for index, task in enumerate(tasks):
            report['tasks'].append(check_task(args, task, detailed=index == 0))
        report['launcher'] = check_launch_reset(args.output_dir/'launcher-reset')
        report['status'] = 'passed'
    except BaseException as exc:
        report['error'] = str(exc)
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        (args.output_dir/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
