"""Check photo-room free bodies, contact response, gravity and complete resets.

Uses the actual environment MJCF. No SONIC, DDS or headset is started. Remove
only the unpowered robot for scene dynamics; use a kinematic contact probe to
push objects, never teleport the body being pushed or attach it to the probe.
"""
import argparse
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import mujoco
import numpy as np
import robosuite
import robocasa
from g1_sonic_demo import initialize_pose


def make_env():
    env = robosuite.make('G1Dex3PickPlace', robots='G1Dex3', layout_ids=0, style_ids=0,
        seed=0, controller_configs={'type': 'G1_SONIC_DEX3', 'body_parts': {}},
        control_freq=50, has_renderer=False, has_offscreen_renderer=False,
        use_camera_obs=False, initialization_noise=None)
    env.reset()
    env.hard_reset = False
    initialize_pose(env, .3)
    return env


def expected_mass(name):
    return next(value for prefix, value in (
        ('conference_table', 60.), ('chair_', 12.), ('bottle_', .5),
        ('tissues_', .18), ('can_', .33), ('headset_', .5)) if name.startswith(prefix))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    env = None
    report = dict(status='failed')
    try:
        env = make_env()
        c = env.robots[0].composite_controller
        m, d = c.model, c.data
        bodies = {name: obj.root_body for name, obj in env.fixtures.items() if obj.joints}
        assert len(bodies) == 31, bodies
        masses = {}
        for name, body_name in bodies.items():
            bid = m.body(body_name).id
            assert m.body_parentid[bid] == 0, name
            assert m.body_jntnum[bid] == 1, name
            jid = m.body_jntadr[bid]
            assert m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE, name
            assert np.all(m.body_inertia[bid] > 0), name
            np.testing.assert_allclose(m.body_mass[bid], expected_mass(name), atol=1e-9)
            masses[name] = float(m.body_mass[bid])
        report['independent_bodies_mass_kg'] = masses

        # Native sim.reset must restore every position, orientation and velocity,
        # including forces left by interactive mouse dragging.
        initial = d.qpos.copy()
        for name in bodies:
            joint = m.joint(env.fixtures[name].joints[0]).id
            qa, va = m.jnt_qposadr[joint], m.jnt_dofadr[joint]
            d.qpos[qa:qa+3] += [.1, -.1, .2]
            d.qpos[qa+3:qa+7] = [np.cos(.2), np.sin(.2), 0, 0]
            d.qvel[va:va+6] = .2
        d.xfrc_applied[:] = 1.
        d.qfrc_applied[:] = 1.
        mujoco.mj_forward(m, d)
        site = m.site('g1_block_goal').id
        table_bid = m.body(env.counter.root_body).id
        assert m.site_bodyid[site] == table_bid
        goal = d.xpos[table_bid] + d.xmat[table_bid].reshape(3, 3) @ (m.site_pos[site]+[0, 0, .049])
        np.testing.assert_allclose(env.get_block_goal(), goal)
        env.sim.data.set_joint_qpos(env.objects['g1_block'].joints[0], np.r_[goal, [1, 0, 0, 0]])
        mujoco.mj_forward(m, d)
        env.block_lifted = True
        assert env._check_success(), 'Success target did not follow the displaced table'
        report['goal_marker_and_success_follow_table'] = True
        env.reset()
        initialize_pose(env, .3)
        np.testing.assert_allclose(d.qpos, initial, atol=1e-9, rtol=0)
        np.testing.assert_array_equal(d.qvel, 0.)
        np.testing.assert_array_equal(d.xfrc_applied, 0.)
        np.testing.assert_array_equal(d.qfrc_applied, 0.)
        report['soft_reset_restored_all_31_bodies_and_cleared_forces'] = True

        # Same scene, without the unpowered G1. Keep all 31 interacting bodies.
        root = ET.fromstring(env.model.get_xml())
        world = root.find('worldbody')
        for body in list(world.findall('body')):
            if (body.get('name') or '').startswith(('robot0_', 'g1_block')):
                world.remove(body)
        for tag in ('actuator', 'sensor', 'contact', 'equality', 'tendon', 'keyframe'):
            elem = root.find(tag)
            if elem is not None:
                root.remove(elem)
        probe = ET.SubElement(world, 'body', name='contact_probe', mocap='true', pos='8 8 1')
        ET.SubElement(probe, 'geom', name='contact_probe', type='sphere', size='.035',
                      mass='.1', friction='.8 .01 .001', solref='.006 1')
        sm = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        # G1 and this environment set solver options at runtime, after XML
        # compilation. Test the same settings, not the XML's default Newton.
        for attr in ('solver', 'iterations', 'tolerance', 'jacobian', 'cone', 'enableflags', 'disableflags'):
            setattr(sm.opt, attr, getattr(m.opt, attr))
        report['physics_options'] = dict(solver=int(sm.opt.solver), iterations=sm.opt.iterations,
                                        jacobian=int(sm.opt.jacobian), tolerance=sm.opt.tolerance,
                                        timestep_s=sm.opt.timestep)
        sd = mujoco.MjData(sm)
        mujoco.mj_forward(sm, sd)
        bids = {name: sm.body(body).id for name, body in bodies.items()}
        start_pos = {name: sd.xpos[bid].copy() for name, bid in bids.items()}
        start = time.perf_counter()
        for _ in range(round(10 / sm.opt.timestep)):
            mujoco.mj_step(sm, sd)
        assert not np.any(sd.warning.number)
        drift = {name: float(np.linalg.norm(sd.xpos[bid, :2]-start_pos[name][:2]))
                 for name, bid in bids.items()}
        assert max(drift.values()) < .015, drift
        assert max(np.linalg.norm(sd.qvel.reshape(-1, 6)[:, :3], axis=1)) < .01
        assert all(sd.xmat[bid].reshape(3, 3)[2, 2] > .98
                   for name, bid in bids.items() if not name.startswith('headset'))
        report['unforced_10s'] = dict(max_xy_drift_m=max(drift.values()),
            elapsed_wall_s=time.perf_counter()-start, warnings=sd.warning.number.tolist())
        settled_qpos, settled_qvel = sd.qpos.copy(), sd.qvel.copy()

        def restore():
            mujoco.mj_resetData(sm, sd)
            sd.qpos[:] = settled_qpos
            sd.qvel[:] = settled_qvel
            mujoco.mj_forward(sm, sd)

        results = {}
        # (name, probe height above body origin, front extent, pushing direction)
        cases = [('conference_table_meeting', .355, .60, [0, 1, 0]),
                 ('chair_wall_1_meeting', .45, .25, [1, 0, 0]),
                 ('bottle_0_0_meeting', .09, .0305, [0, 1, 0]),
                 ('tissues_0_meeting', .0365, .044, [0, 1, 0]),
                 ('can_0_meeting', .059, .028, [0, 1, 0]),
                 ('headset_meeting', .048, .085, [0, 1, 0])]
        probe_bid = sm.body('contact_probe').id
        probe_mid = sm.body_mocapid[probe_bid]
        for name, height, extent, direction in cases:
            restore()
            bid = bids[name]
            direction = np.asarray(direction, dtype=float)
            before = sd.xpos[bid].copy()
            probe_start = before + [0, 0, height] - direction*(extent+.035+.06)
            contact_steps = 0
            # Probe travels 24 cm in 1.5 s, then withdraws. All motion of the
            # tested body is generated by contact forces and gravity.
            steps = round(1.5 / sm.opt.timestep)
            for step in range(steps):
                sd.mocap_pos[probe_mid] = probe_start + direction*.24*(step+1)/steps
                mujoco.mj_step(sm, sd)
                contact_steps += any(
                    {int(sm.geom_bodyid[ct.geom1]), int(sm.geom_bodyid[ct.geom2])} == {bid, probe_bid}
                    for ct in sd.contact[:sd.ncon])
            sd.mocap_pos[probe_mid] = [8, 8, 1]
            for _ in range(round(.5 / sm.opt.timestep)):
                mujoco.mj_step(sm, sd)
            moved = float(np.linalg.norm(sd.xpos[bid, :2]-before[:2]))
            assert contact_steps > 10 and moved > .025, (name, contact_steps, moved)
            assert not np.any(sd.warning.number), name
            results[name] = dict(contact_steps=contact_steps, xy_displacement_m=moved)
        report['contact_push'] = results

        # Each prop released above a clear floor area must fall and collide,
        # including the can and headset, which formerly had no collision shape.
        dropped = {}
        for name, *_ in cases[2:]:
            restore()
            bid = bids[name]
            jid = sm.body_jntadr[bid]
            qa, va = sm.jnt_qposadr[jid], sm.jnt_dofadr[jid]
            sd.qpos[qa:qa+3] = [3.4, -3.5, 1.2]
            sd.qvel[va:va+6] = 0
            for _ in range(round(3 / sm.opt.timestep)):
                mujoco.mj_step(sm, sd)
            assert -.025 < sd.xpos[bid, 2] < .20, (name, sd.xpos[bid])
            contacts = [ct for ct in sd.contact[:sd.ncon]
                        if bid in (sm.geom_bodyid[ct.geom1], sm.geom_bodyid[ct.geom2])]
            assert contacts and min(ct.dist for ct in contacts) > -.002, name
            assert not np.any(sd.warning.number), name
            dropped[name] = dict(final_origin_z_m=float(sd.xpos[bid, 2]),
                                 max_penetration_m=max(0., -min(ct.dist for ct in contacts)))
        report['gravity_drop'] = dropped

        # R rebuilds the environment from the same seed. Reproduce that part of
        # the lifecycle, then compare the entire initial physics state.
        env.close()
        env = make_env()
        np.testing.assert_allclose(env.robots[0].composite_controller.data.qpos,
                                   initial, atol=1e-9, rtol=0)
        report.update(status='passed', same_seed_rebuild_restores_entire_scene=True)
    except BaseException as exc:
        report['error'] = str(exc)
        raise
    finally:
        if env:
            env.close()
        (args.output_dir/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
