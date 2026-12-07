"""Validate imported T001 variants without connecting to SONIC/DDS or PICO."""
import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import mujoco
import numpy as np
from PIL import Image
import robosuite
import robocasa
from robocasa.models.scenes.scene_registry import unpack_layout_ids, unpack_style_ids
from g1_sonic_demo import initialize_pose
from g1_tactile import SimTactile


def make(layout, style):
    env = robosuite.make('G1T001Scene', layout_ids=layout, style_ids=style, seed=0,
        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
        initialization_noise=None, control_freq=50)
    env.reset(); env.hard_reset = False; initialize_pose(env, 0.)
    return env


def check(args, layout, style):
    env = make(layout, style)
    renderer = None
    try:
        c = env.robots[0].composite_controller
        m, d = c.model, c.data
        source = mujoco.MjModel.from_xml_path(str(env.scene_path.with_name('compatibility.xml')))
        scene = mujoco.MjModel.from_xml_path(str(env.scene_path))
        assert m.nu == 43 and env.action_dim == 32
        assert np.sum(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE) == 10  # 9 objects + G1
        assert not any((m.body(i).name or '').startswith('g1_') for i in range(m.nbody))
        np.testing.assert_allclose(d.qpos[c.balance.free_qadr:c.balance.free_qadr+2],
                                   env.scene_metadata['navigation']['spawn'], atol=1e-9)
        for i in range(1, source.nbody):
            dest = m.body(source.body(i).name).id
            for attr in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat'):
                np.testing.assert_allclose(getattr(m, attr)[dest], getattr(source, attr)[i], atol=2e-6, rtol=2e-6)
        for i in range(source.njnt):
            dest = m.joint(source.joint(i).name).id
            np.testing.assert_allclose(m.jnt_range[dest], source.jnt_range[i], atol=2e-6, rtol=2e-6)
        for i in range(source.ngeom):
            name = source.geom(i).name
            dest = m.geom('t001_floor_collision' if name == 'floor' else name).id
            for attr in ('geom_friction', 'geom_solref', 'geom_solimp'):
                np.testing.assert_allclose(getattr(m, attr)[dest], getattr(source, attr)[i], atol=1e-10)
        penetrations = []
        for contact in d.contact:
            names = [m.geom(int(i)).name or '' for i in contact.geom]
            robot = [n.startswith(('robot0_', 'gripper0_')) for n in names]
            if contact.dist < -.0001 and sum(robot) == 1 and 'floor' not in names[robot.index(False)]:
                penetrations.append(dict(geoms=names, depth_m=float(-contact.dist)))
        assert not penetrations, penetrations
        before = d.qpos.copy()
        output = args.output_dir / env.scene_variant
        output.mkdir()
        renderer = mujoco.Renderer(m, width=960, height=720)
        opt = mujoco.MjvOption(); opt.geomgroup[0] = 0
        camera = mujoco.MjvCamera(); env.configure_viewer_camera(camera)
        cameras = {'main': camera, 'head': 'robot0_head',
                   'left_wrist': 'robot0_left_eye_in_hand', 'right_wrist': 'robot0_eye_in_hand'}
        render_ms = {}
        for name, cam in cameras.items():
            start = time.perf_counter()
            renderer.update_scene(d, camera=cam, scene_option=opt)
            frame = renderer.render()
            render_ms[name] = (time.perf_counter()-start)*1000
            assert frame.std() > 5, (env.scene_variant, name)
            Image.fromarray(frame).save(output/(name+'.png'))
        np.testing.assert_array_equal(d.qpos, before)
        tactile = SimTactile(m, d).sample()
        assert len(tactile['taxel_normal_force_N']) == 66
        assert np.isfinite(tactile['taxel_normal_force_N']).all()
        # Exercise the actual env.step integration briefly, without a second
        # external balance process. Long physics checks below remove G1.
        for _ in range(5): env.step(c.create_action())
        assert np.isfinite(d.qpos).all() and not np.any(d.warning.number)
        for joint in range(m.njnt):
            name = m.joint(joint).name or ''
            if name.startswith('robot0_'): continue
            if m.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                d.qpos[m.jnt_qposadr[joint]:m.jnt_qposadr[joint]+3] += [.1, .1, .1]
            else:
                d.qpos[m.jnt_qposadr[joint]] += .1
        d.qvel[:] = .1
        env.reset(); initialize_pose(env, 0.)
        np.testing.assert_allclose(d.qpos, before, atol=1e-10)
        np.testing.assert_array_equal(d.qvel, np.zeros(m.nv))
        # Same imported scene, source physics settings, no unpowered humanoid.
        scene.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
        sd = mujoco.MjData(scene)
        start = time.perf_counter()
        for _ in range(2500): mujoco.mj_step(scene, sd)
        elapsed = time.perf_counter()-start
        assert np.isfinite(sd.qpos).all() and not np.any(sd.warning.number)
        heights = {}
        for obj in env.scene_metadata['objects']:
            bid = scene.body(obj['id']).id
            heights[obj['id']] = float(sd.xpos[bid, 2])
            expected = obj['initial_position'][2]
            assert abs(heights[obj['id']]-expected) < .08, (obj['id'], heights[obj['id']], expected)
        bottle = scene.body('object_0').id
        position = sd.xpos[bottle].copy()
        sd.xfrc_applied[bottle, 0] = 5.
        for _ in range(100): mujoco.mj_step(scene, sd)
        moved = float(np.linalg.norm(sd.xpos[bottle]-position))
        assert moved > .005, moved
        sd.xfrc_applied[:] = 0
        joint = scene.joint('source_a_door_joint').id
        initial_angle = float(sd.qpos[scene.jnt_qposadr[joint]])
        # Source doors have a zero-clearance centre seam. Verify that importing
        # preserves the original torque response, without claiming they open
        # freely or weakening collision geometry to force a successful test.
        source.opt.jacobian = scene.opt.jacobian
        baseline = mujoco.MjData(source)
        baseline.qpos[:] = sd.qpos; baseline.qvel[:] = sd.qvel
        baseline.qacc_warmstart[:] = sd.qacc_warmstart; baseline.time = sd.time
        baseline.qfrc_applied[source.jnt_dofadr[source.joint('source_a_door_joint').id]] = 1.
        sd.qfrc_applied[scene.jnt_dofadr[joint]] = 1.
        for _ in range(150):
            mujoco.mj_step(scene, sd); mujoco.mj_step(source, baseline)
        door_motion = float(sd.qpos[scene.jnt_qposadr[joint]]-initial_angle)
        original_motion = float(baseline.qpos[source.jnt_qposadr[source.joint('source_a_door_joint').id]]-initial_angle)
        np.testing.assert_allclose(door_motion, original_motion, atol=2e-5)
        assert not np.any(sd.warning.number)
        result = dict(status='passed', layout=layout, style=style, scene=env.scene_metadata['scene_id'],
            ngeom=m.ngeom, actuators=m.nu, free_objects=9,
            source_body_inertias_joint_ranges_and_contact_parameters_preserved=True,
            initial_robot_scene_penetrations=penetrations, reset_restores_complete_state=True,
            source_object_heights_after_5s_m=heights, bottle_motion_under_force_m=moved,
            door_motion_under_torque_rad=door_motion, standalone_5s_physics_wall_s=elapsed,
            original_door_motion_under_same_torque_rad=original_motion,
            known_source_door_seam_obstruction=True, tactile_taxels=66,
            render_ms=render_ms, numeric_warnings=sd.warning.number.tolist())
    finally:
        if renderer: renderer.close()
        env.close()
    # Same constructor used by R must recreate the same pose, beyond soft reset.
    rebuilt = make(layout, style)
    try:
        np.testing.assert_allclose(rebuilt.sim.data.qpos, before, atol=1e-10)
        result['same_seed_rebuild_restores_complete_state'] = True
    finally:
        rebuilt.close()
    return result


def check_launch_reset(output):
    """Run the real launcher/reset loop with only its external SONIC replaced."""
    import g1_sonic_demo as launcher
    states = []; closed = []

    class NoDDS:
        def __init__(self, *args, **kwargs): pass
        def close(self): closed.append(True)

    def run(env, sonic, args):
        assert env.__class__.__name__ == 'G1T001Scene'
        assert args.style == 100 and args.spawn_backoff == 0.
        states.append(env.sim.data.qpos.copy())
        if len(states) == 1:
            joint = env.sim.model.joint_name2id('object_0_free')
            env.sim.data.qpos[env.sim.model.jnt_qposadr[joint]] += .5
            return True  # same reset request returned by the R key handler
        np.testing.assert_array_equal(states[0], states[1])
        return False

    with patch.object(launcher, 'SonicProcess', NoDDS), patch.object(launcher, 'run', run):
        launcher.main(['--layout', '100', '--headless', '--output-dir', str(output)])
    assert len(states) == 2 and len(closed) == 2
    metadata = json.loads((output/'provenance.json').read_text())
    assert metadata['imported_scene']['scene_id'] == 'T001_L01_warm_wood'
    return dict(default_environment_routed=True, default_style=100, reset_restores_state=True,
                replaced_sonic_sessions_closed=2, external_dds_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=False)
    report = dict(status='failed', variants=[], live_sonic_tested=False)
    try:
        assert 100 not in unpack_layout_ids(-3) and 101 not in unpack_layout_ids(-3)
        assert all(i not in unpack_style_ids(-3) for i in (100, 101, 102))
        for layout in (100, 101):
            for style in (100, 101, 102):
                result = check(args, layout, style)
                report['variants'].append(result)
                print('PASS', result['scene'], flush=True)
        report['launcher'] = check_launch_reset(args.output_dir/'launcher-reset')
        report['status'] = 'passed'
    except BaseException as exc:
        report['error'] = str(exc)
        raise
    finally:
        (args.output_dir/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
