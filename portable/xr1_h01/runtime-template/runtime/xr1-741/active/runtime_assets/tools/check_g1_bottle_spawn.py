"""Check bottle stations without DDS/PICO: contacts, reach, reset and views."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import mujoco
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
import robosuite
import robocasa
from g1_sonic_demo import initialize_pose, configure_bottle_camera


def make(side, layout=0):
    env = robosuite.make('G1Dex3PickPlace', robots='G1Dex3', layout_ids=layout,
        style_ids=0 if layout == 0 else 1, seed=0, spawn_side=side,
        controller_configs={'type': 'G1_SONIC_DEX3', 'body_parts': {}}, control_freq=50,
        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
        initialization_noise=None)
    env.reset()
    env.hard_reset = False
    initialize_pose(env, 0. if env.spawn_bottle else .3)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {'status': 'failed', 'stations': {}}
    try:
        # auto must actually resolve to near in layout 0.
        for requested in ('auto', 'far', 'block'):
            env = make(requested)
            renderer = None
            try:
                c = env.robots[0].composite_controller
                m, d = c.model, c.data
                initial = d.qpos.copy()
                side = env.spawn_side
                assert side == ('near' if requested == 'auto' else requested)
                penetrations = []
                for contact in d.contact:
                    names = [m.geom(int(i)).name or '' for i in contact.geom]
                    robot = [n.startswith(('robot0_', 'gripper0_')) for n in names]
                    if contact.dist < 0 and sum(robot) == 1:
                        other = names[robot.index(False)]
                        if not other.startswith('floor'):
                            penetrations.append((names, float(contact.dist)))
                assert not penetrations, penetrations
                station = dict(root_position_m=c.balance.state()['position'].tolist(),
                    yaw_rad=float(c.balance.state()['rpy'][2]), bottle=env.spawn_bottle,
                    moved_chair=env.spawn_moved_chair, initial_scene_penetrations=penetrations)
                if env.spawn_bottle:
                    bottle_id = m.body(env.fixtures[env.spawn_bottle].root_body).id
                    target = d.xpos[bottle_id].copy() + [0, 0, .10]
                    scratch = mujoco.MjData(m)
                    scratch.qpos[:] = d.qpos
                    qids = c.qids['right']
                    joint_ids = np.array([m.joint('robot0_right_' + p + '_joint').id for p in
                        ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                         'wrist_roll', 'wrist_pitch', 'wrist_yaw')])
                    ranges = m.jnt_range[joint_ids]

                    def residual(q):
                        scratch.qpos[qids] = q
                        mujoco.mj_kinematics(m, scratch)
                        return scratch.site_xpos[c.sites['right']] - target

                    result = least_squares(residual, d.qpos[qids],
                        bounds=(ranges[:, 0]+.001, ranges[:, 1]-.001), max_nfev=150)
                    error = float(np.linalg.norm(residual(result.x)))
                    assert error < .015, (side, error)
                    # Position-only IK is not a grasp / collision-free-path test.
                    station.update(bottle_center_m=target.tolist(), right_hand_position_ik_error_m=error)
                    np.testing.assert_array_equal(d.qpos, initial)
                    m.vis.global_.offwidth = 960
                    m.vis.global_.offheight = 720
                    m.vis.global_.fovy = 62
                    renderer = mujoco.Renderer(m, height=720, width=960)
                    opt = mujoco.MjvOption()
                    opt.geomgroup[0] = 0
                    cam = mujoco.MjvCamera()
                    configure_bottle_camera(cam, env)
                    renderer.update_scene(d, camera=cam, scene_option=opt)
                    main_image = renderer.render()
                    assert main_image.std() > 5
                    Image.fromarray(main_image).save(args.output_dir / f'{side}.png')
                    for name in ('robot0_head', 'robot0_left_eye_in_hand', 'robot0_eye_in_hand'):
                        renderer.update_scene(d, camera=name, scene_option=opt)
                        image = renderer.render()
                        assert image.std() > 5
                        Image.fromarray(image).save(args.output_dir / f'{side}-{name}.png')
                    for name in (env.spawn_bottle, env.spawn_moved_chair):
                        joint = env.fixtures[name].joints[0]
                        adr = m.jnt_qposadr[m.joint(joint).id]
                        d.qpos[adr:adr+3] += [.1, .1, .1]
                    d.qvel[:] = .1
                    env.reset(); initialize_pose(env, 0.)
                    np.testing.assert_allclose(d.qpos, initial, atol=1e-10)
                    np.testing.assert_array_equal(d.qvel, np.zeros(m.nv))
                    station['soft_reset_restores_complete_initial_state'] = True
                assert not np.any(d.warning.number)
                report['stations'][side] = station
            finally:
                if renderer: renderer.close()
                env.close()
            # R rebuilds the environment with the same arguments and seed.
            rebuilt = make(requested)
            try:
                np.testing.assert_allclose(rebuilt.sim.data.qpos, initial, atol=1e-10)
                report['stations'][side]['same_seed_rebuild_restores_complete_initial_state'] = True
            finally:
                rebuilt.close()
        kitchen = make('auto', layout=2)
        try:
            assert kitchen.spawn_side == 'block' and kitchen.spawn_bottle is None
            assert kitchen.sim.model._model.opt.solver == mujoco.mjtSolver.mjSOL_PGS
            report['original_kitchen_auto_uses_block_and_pgs'] = True
        finally:
            kitchen.close()
        report['status'] = 'passed'
    except BaseException as exc:
        report['error'] = str(exc)
        raise
    finally:
        (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
