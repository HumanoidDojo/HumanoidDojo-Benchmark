"""Compare RoboCasa's SONIC limits/PD against the installed native simulator.

No DDS or headset is started. Includes the earlier shoulder/wrist failure poses,
random motor commands, and actual MuJoCo joint-stop/effort enforcement.
"""
import argparse
import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import mujoco
import numpy as np
import robosuite
import robocasa
from g1_sonic_demo import initialize_pose, check_state
from robosuite.controllers.g1_sonic_controller import BODY_NAMES, DEFAULT_SONIC_ROOT
from robosuite.controllers.g1_dex3_controller import RIGHT_WORKSPACE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sonic-root', type=Path, default=DEFAULT_SONIC_ROOT)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {'status': 'failed'}
    env = None
    try:
        # Compile the actual reference model to resolve MuJoCo defaults too.
        native = mujoco.MjModel.from_xml_path(str(args.sonic_root / 'gear_sonic_deploy/g1/g1_29dof_with_hand.xml'))
        ids = np.array([native.joint(n).id for n in BODY_NAMES])
        aids = np.array([np.flatnonzero(native.actuator_trnid[:, 0] == j)[0] for j in ids])
        ranges, efforts = native.jnt_range[ids], native.actuator_ctrlrange[aids]
        env = robosuite.make('G1Dex3PickPlace', robots='G1Dex3', layout_ids=1, style_ids=1, seed=0,
            controller_configs={'type': 'G1_SONIC_DEX3', 'body_parts': {}, 'sonic_root': str(args.sonic_root)},
            control_freq=50, has_renderer=False, has_offscreen_renderer=False,
            use_camera_obs=False, initialization_noise=None)
        env.reset(); env.hard_reset = False; initialize_pose(env, .3)
        c = env.robots[0].composite_controller
        m, d, b = c.model, c.data, c.balance
        np.testing.assert_array_equal(m.jnt_range[b.joint_ids], ranges)
        np.testing.assert_array_equal(m.actuator_ctrlrange[b.actuator_ids], efforts)
        np.testing.assert_array_equal(m.jnt_actfrcrange[b.joint_ids], efforts)
        assert np.all(m.jnt_limited[b.joint_ids]) and np.all(m.actuator_ctrllimited[b.actuator_ids])
        for side in ('left', 'right'):
            np.testing.assert_array_equal(c.command_ranges[side], c.ranges[side])
        assert not np.array_equal(c.command_ranges['right'], RIGHT_WORKSPACE)
        report['all_29_native_ranges_and_effort_caps_match'] = True
        report['joint_protection'] = b.limit_profile

        # Execute the upstream equation itself without importing its DDS/UI
        # modules. Only this stateless method is compiled from the source AST.
        path = args.sonic_root / 'gear_sonic/utils/mujoco_sim/base_sim.py'
        tree = ast.parse(path.read_text())
        cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'DefaultEnv')
        fn = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == 'compute_body_torques')
        scope = {'np': np}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), scope)
        baseline = SimpleNamespace(num_body_dof=29, mj_data=d,
            body_joint_index=b.qadr-6, qpos_offset=7, qvel_offset=6)
        np.testing.assert_array_equal(b.qadr-1, b.vadr)
        rng = np.random.default_rng(123)
        cases = []
        for index in range(64):
            motors = np.zeros((43, 5))
            motors[:29, 0] = rng.uniform(-5, 5, 29)
            motors[:29, 1] = rng.uniform(-4, 4, 29)
            motors[:29, 2] = rng.uniform(.1, 60 if index % 2 else 1, 29)
            motors[:29, 3] = rng.uniform(0, 4, 29)
            motors[:29, 4] = rng.uniform(-10, 10, 29)
            packet = np.r_[motors.ravel(), [0., 0., 0., 1.]]
            c.transport = SimpleNamespace(exchange=lambda state: packet)
            baseline.unitree_bridge = SimpleNamespace(num_body_motor=29, use_sensor=False,
                low_cmd=SimpleNamespace(motor_cmd=[SimpleNamespace(q=q, dq=dq, kp=kp, kd=kd, tau=tau)
                                                   for q, dq, kp, kd, tau in motors[:29]]))
            reference = np.clip(scope['compute_body_torques'](baseline), *efforts.T)
            q, v = d.qpos.copy(), d.qvel.copy()
            c.apply_control()
            np.testing.assert_allclose(d.ctrl[b.actuator_ids], reference, atol=1e-12)
            np.testing.assert_array_equal(d.qpos, q); np.testing.assert_array_equal(d.qvel, v)
        report['native_PD_random_packets_matched'] = 64
        assert c.arm_limit_brakes == c.arm_target_clips == c.body_target_clips == 0

        # Former workspace errors must pass, including a previously expired
        # recovery timer; no physical integration is needed to check the guard.
        for joint, angle in [('right_shoulder_yaw_joint', -62.1), ('right_wrist_pitch_joint', -44.5),
                             ('right_wrist_roll_joint', 42.9), ('left_shoulder_yaw_joint', 100.)]:
            env.reset(); initialize_pose(env, .3)
            d.qpos[m.jnt_qposadr[m.joint('robot0_'+joint).id]] = np.deg2rad(angle)
            c.wrist_recovery_started['right wrist_roll'] = float(d.time)-.16
            mujoco.mj_forward(m, d)
            check_state(c)
            assert c.arm_limit_violation() is None
            cases.append({'joint': joint, 'angle_deg': angle, 'reset_triggered': False})
        report['former_workspace_failures'] = cases
        c.wrist_recovery_started.clear()

        # Drive a real constrained hinge towards each wrist limit. Its limits
        # and actuator effort come from the compiled SONIC model above.
        stops = []
        for part in ('roll', 'pitch', 'yaw'):
            name = f'right_wrist_{part}_joint'; i = BODY_NAMES.index(name)
            lo, hi = ranges[i]; fmin, fmax = efforts[i]
            xml = f'''<mujoco><option timestep="0.002" gravity="0 0 0"/>
                <worldbody><body><inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
                <joint name="hinge" type="hinge" limited="true" range="{lo} {hi}" damping=".05"/>
                </body></worldbody><actuator><motor joint="hinge" ctrllimited="true"
                ctrlrange="{fmin} {fmax}"/></actuator><compiler angle="radian"/></mujoco>'''
            sm = mujoco.MjModel.from_xml_string(xml)
            for sign, bound in ((-1, lo), (1, hi)):
                sd = mujoco.MjData(sm); sd.qpos[0] = bound-sign*.01
                sd.ctrl[0] = sign * 1000
                maxforce = 0.
                for _ in range(600):
                    mujoco.mj_step(sm, sd)
                    maxforce = max(maxforce, abs(sd.actuator_force[0]))
                assert maxforce <= max(abs(fmin), abs(fmax))+1e-12
                assert sign*sd.qfrc_constraint[0] < 0, 'No opposing joint-stop force'
                assert abs(sd.qpos[0]-bound) < np.deg2rad(2)
                assert np.isfinite(sd.qpos).all() and not np.any(sd.warning.number)
                stops.append(dict(joint=name, direction=sign, max_effort_nm=maxforce,
                                  end_excursion_deg=float(np.rad2deg(sign*(sd.qpos[0]-bound)))))
        report['native_joint_stop_physics'] = stops
        env.reset(); initialize_pose(env, .3)
        d.qvel[b.vadr[0]] = np.nan
        try: check_state(c)
        except RuntimeError as e: assert 'Nonfinite' in str(e)
        else: raise AssertionError('Nonfinite guard missing')
        d.qvel[b.vadr[0]] = 0; d.qpos[b.free_qadr+2] = .2
        try: check_state(c)
        except RuntimeError as e: assert 'lost balance' in str(e)
        else: raise AssertionError('Balance guard missing')
        report.update(status='passed', nonfinite_and_balance_guards_preserved=True)
    except BaseException as exc:
        report['error'] = str(exc)
        raise
    finally:
        if env: env.close()
        (args.output_dir/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'joint_protection'}, indent=2))


if __name__ == '__main__':
    main()
