"""Controlled genuine contacts for O06 pushing and one-second parking freeze.

This validates predicates and runtime behavior, not execution by a G1 policy.
"""
from pathlib import Path
import copy
import sys
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), '/home/wbc/projects/humanoidbench']
from check_g1_scoring_observer import toy, sample, set_free
from check_g1_o04_terminal_freeze import scoring_fixture
from g1_scoring_observer import SceneScoringObserver
from g1_humanoidbench_teleop import hold_completed_scene
from g1_sonic_demo import SceneReset


XML = '''<mujoco><worldbody><geom type="plane" size="4 4 .1"/>
 <body name="chair" pos="0 0 .1999"><freejoint/>
  <geom type="box" size=".25 .2 .2" mass="8"/>
  <site name="chair_grasp" pos="0 .5 .7"/>
 </body>
 <body name="source" pos="0 1 0"><geom type="box" size=".4 .3 .01"/></body>
 <body name="desk" pos="2 2 0"><geom type="box" pos="0 0 .735" size=".8 .4 .015"/></body>
 <body name="g1_pelvis" pos="3.5 3.5 .8"/>
 <body name="g1_right_hand_palm_link" pos="-.269 0 .2"><geom type="box" size=".02 .08 .04"/></body>
 </worldbody></mujoco>'''


def fixture(task='O06', contact_body='g1_right_hand_palm_link'):
    xml = XML.replace('g1_right_hand_palm_link', contact_body)
    objects = ['chair', 'source', 'desk'] if task == 'O06' else ['chair']
    env = toy(xml, task, objects, goals={'push': {'chair': {'position_xy': [2., 1.]}}})
    env.scene = 'office' if task == 'O06' else 'factory'
    return env


def move_contact(env, xyz, body='g1_right_hand_palm_link'):
    env.model.body_pos[env.model.body(body).id] = xyz
    mujoco.mj_forward(env.model, env.data)


class O06PushTests(unittest.TestCase):
    def test_chair_skin_blocks_fingers_and_keeps_under_arm_gap_open(self):
        from humanoidbench.env import ROOT
        from g1_humanoidbench_tasks import spec, apply_model_overrides
        task = spec('office', 'O06')
        source = ROOT/'scenes/office/scene.xml'
        # Find the visible triangle surface independently of the replacement
        # collision hulls; these rays cover cushion, backrest and both arm pads.
        rays = [((.20, -.5, .46), (0, 1, 0)), ((0, -.3, .80), (0, 1, 0)),
                ((.23, -.3, .70), (0, 1, 0)), ((0, .20, 1.2), (0, 0, -1)),
                ((-.29, -.05, 1.2), (0, 0, -1)), ((.29, -.05, 1.2), (0, 0, -1))]
        root = ET.parse(source).getroot()
        compiler = root.find('compiler')
        for asset in root.findall('asset/*'):
            if 'file' in asset.attrib:
                folder = compiler.get('meshdir' if asset.tag == 'mesh' else 'texturedir', '')
                asset.set('file', str((source.parent/folder/asset.get('file')).resolve()))
        compiler.attrib.pop('meshdir', None)
        compiler.attrib.pop('texturedir', None)
        apply_model_overrides(root, task)
        probe = ET.SubElement(root.find('worldbody'), 'body', name='finger_probe', mocap='true')
        ET.SubElement(probe, 'geom', name='finger_probe_geom', type='sphere', size='.006',
                      priority='2', friction='.8 .015 .002')
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        chair = model.body('S02').id
        self.assertAlmostEqual(model.body_mass[chair], 8.)
        chair_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] == chair
                       and model.geom_contype[g]}
        visuals = [model.geom(n).id for n in ('office_visual_184', 'office_visual_185')]
        probe_id = model.geom('finger_probe_geom').id
        rotation = data.xmat[chair].reshape(3, 3)
        for start, direction in rays:
            direction = rotation @ direction
            start = data.xpos[chair] + rotation @ start
            hits = [mujoco.mj_rayMesh(model, data, g, start, direction) for g in visuals]
            hits = [distance for distance in hits if distance >= 0]
            self.assertTrue(hits, 'Probe ray missed original visible chair surface')
            data.mocap_pos[0] = start + direction*(min(hits)-.0055)
            mujoco.mj_forward(model, data)
            contacts = [c for c in data.contact if probe_id in c.geom
                        and any(g in chair_geoms for g in c.geom)]
            self.assertTrue(contacts, f'Finger passed visible chair surface: {start}')
            for contact in contacts:
                self.assertAlmostEqual(contact.friction[0], 4.)
        for point in [(-.29, -.12, .57), (.29, -.12, .57), (0, 0, .8)]:
            data.mocap_pos[0] = data.xpos[chair] + rotation @ point
            mujoco.mj_forward(model, data)
            self.assertFalse(any(probe_id in c.geom and any(g in chair_geoms for g in c.geom)
                                 for c in data.contact), f'Invisible collision blocks open space: {point}')

    def test_actual_wheel_override_and_rebuild_cache(self):
        from humanoidbench.env import SceneEnv
        from g1_humanoidbench_tasks import configure
        from g1_humanoidbench_camera_mounts import attach_camera_mounts
        with SceneEnv('office', robot=True, task='O06') as env:
            configure(env)
            self.assertEqual(env.task['local_override_status']['status'], 'applied')
            attach_camera_mounts(env)
            chair = env.model.body('S02').id
            for g in range(env.model.ngeom):
                if env.model.geom_bodyid[g] == chair and env.model.geom_contype[g]:
                    np.testing.assert_allclose(env.model.geom_friction[g], [4., .06, .008])
                    self.assertGreaterEqual(env.model.geom_priority[g], 2)
            for i in range(5):
                axle = env.model.jnt_dofadr[env.model.joint(f'S02_wheel_{i}_joint').id]
                swivel = env.model.jnt_dofadr[env.model.joint(f'S02_wheel_{i}_swivel_joint').id]
                self.assertAlmostEqual(env.model.dof_damping[axle], .002)
                self.assertAlmostEqual(env.model.dof_frictionloss[axle], .01)
                self.assertAlmostEqual(env.model.dof_damping[swivel], .0005)
                self.assertAlmostEqual(env.model.dof_frictionloss[swivel], .0001)
                np.testing.assert_allclose(env.model.geom_friction[env.model.geom(f'office_c{404+i}').id],
                                           [1.1, .001, .00005])
            self.assertEqual(env.model.jnt_type[env.model.joint('S02_free').id], mujoco.mjtJoint.mjJNT_FREE)
            first_model = env.model
            attach_camera_mounts(env)
            self.assertIs(env.model, first_model)
            self.assertGreater(sum(env.model.geom(g).name.startswith('o06_grip_surface_')
                                   for g in range(env.model.ngeom)), 200)
            env.reset()
            for name in env.task['joint_dynamics']:
                axle = env.model.jnt_dofadr[env.model.joint(name).id]
                self.assertAlmostEqual(env.model.dof_frictionloss[axle], .01)
            env.task = copy.deepcopy(env.task)
            env.task.pop('joint_dynamics')
            attach_camera_mounts(env)
            self.assertIsNot(env.model, first_model)
            for i in range(5):
                axle = env.model.jnt_dofadr[env.model.joint(f'S02_wheel_{i}_joint').id]
                self.assertAlmostEqual(env.model.dof_frictionloss[axle], .0001)
            env.task.pop('collision_profile')
            with_profile = env.model
            attach_camera_mounts(env)
            self.assertIsNot(env.model, with_profile)
            self.assertFalse(any(env.model.geom(g).name.startswith('o06_grip_surface_')
                                 for g in range(env.model.ngeom)))
            np.testing.assert_allclose(env.model.geom_size[env.model.geom('office_c381').id],
                                       [.23, .19499999, .0375])

    def test_real_chair_does_not_creep_but_remains_pushable(self):
        from humanoidbench.env import ROOT
        from g1_humanoidbench_tasks import spec, apply_model_overrides
        task = spec('office', 'O06')
        source = ROOT/'scenes/office/scene.xml'
        def build(with_resistance):
            root = ET.parse(source).getroot()
            compiler = root.find('compiler')
            for asset in root.findall('asset/*'):
                if 'file' in asset.attrib:
                    folder = compiler.get('meshdir' if asset.tag == 'mesh' else 'texturedir', '')
                    asset.set('file', str((source.parent/folder/asset.get('file')).resolve()))
            compiler.attrib.pop('meshdir', None)
            compiler.attrib.pop('texturedir', None)
            effective = copy.deepcopy(task)
            if not with_resistance:
                effective.pop('joint_dynamics')
            apply_model_overrides(root, effective)
            model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            return model, data
        drift = {}
        for enabled in (False, True):
            model, data = build(enabled)
            chair = model.body('S02').id
            start = data.xpos[chair].copy()
            mujoco.mj_step(model, data, nstep=round(10/model.opt.timestep))
            drift[enabled] = float(np.linalg.norm(data.xpos[chair, :2]-start[:2]))
            if not enabled:
                continue
            self.assertLess(drift[True], .002, 'Unattended chair drift exceeds 2 mm over 10 s')
            before_push = data.xpos[chair].copy()
            data.xfrc_applied[chair, 1] = -5.
            mujoco.mj_step(model, data, nstep=round(2/model.opt.timestep))
            self.assertGreater(np.linalg.norm(data.xpos[chair, :2]-before_push[:2]), .1,
                               'A modest 5 N push should still move the chair')
            data.xfrc_applied[chair] = 0
            mujoco.mj_step(model, data, nstep=round(5/model.opt.timestep))
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, chair, velocity, 0)
            self.assertLess(np.linalg.norm(velocity[3:]), .005)
            self.assertLess(np.linalg.norm(velocity[:3]), .01)
        self.assertGreater(drift[False], .02, 'Baseline fixture did not reproduce unwanted creep')

    def test_real_hand_contact_away_from_grasp_site_and_motion_count(self):
        env = fixture()
        observer = SceneScoringObserver(env).start()
        for t in np.arange(.05, .26, .05):
            result = sample(observer, float(t))
        self.assertFalse(result['phases']['O06-01']['complete'], 'Touch without moving is not pushing out')
        set_free(env, 'chair', (1, 0, .1999))
        move_contact(env, (.731, 0, .2))
        for t in np.arange(.30, .61, .05):
            result = sample(observer, float(t))
        self.assertTrue(result['phases']['O06-01']['complete'])
        self.assertTrue(observer._seen['chair']['hand_contact_seen'])
        self.assertFalse(observer._seen['chair']['handle_seen'])
        self.assertTrue(result['phases']['O06-01']['evidence']['hand_sides'])

    def test_push_then_park_finishes_and_freezes(self):
        env = fixture()
        with scoring_fixture(env) as runtime:
            runtime.start()
            def tick(at):
                env.data.time = float(at)
                runtime.capture_step()
                runtime.tick(force=True)
            set_free(env, 'chair', (1, 0, .1999))
            move_contact(env, (.731, 0, .2))
            for t in np.arange(.05, .36, .05):
                tick(t)
            self.assertTrue(runtime.snapshot()['phases'][0]['complete'])
            # The added 30-50 cm band must reach the same successful freeze.
            self.assertAlmostEqual(runtime.observer.thresholds['push_goal_radius_m'], .50)
            set_free(env, 'chair', (2.45, 1, .1999))
            move_contact(env, (3.5, 3.5, 1))
            for t in np.arange(.40, 1.31, .05):
                tick(t)
            self.assertFalse(runtime.finished, 'Less than one second in parking area must not freeze')
            for t in np.arange(1.35, 1.66, .05):
                tick(t)
                if runtime.finished:
                    break
            result = runtime.snapshot()
            self.assertTrue(runtime.finished)
            self.assertEqual(result['finish_reason'], 'completed')
            self.assertTrue(result['terminal'])
            self.assertTrue(all(p['complete'] for p in result['phases']))
            self.assertTrue(result['phases'][2]['evidence']['hand_control_observed'])
            self.assertFalse(result['phases'][2]['evidence']['handle_control_observed'])
            runtime.mark_execution_frozen()
            frozen_time = env.data.time
            def pump(status):
                raise SceneReset()
            with self.assertRaises(SceneReset):
                hold_completed_scene(pump, runtime, sleep=lambda _: None)
            self.assertEqual(env.data.time, frozen_time)

    def test_foot_or_shoulder_is_not_hand_pushing(self):
        for body in ('g1_right_ankle_roll_link', 'g1_right_shoulder_pitch_link'):
            with self.subTest(body=body):
                env = fixture(contact_body=body)
                observer = SceneScoringObserver(env).start()
                set_free(env, 'chair', (1, 0, .1999))
                move_contact(env, (.731, 0, .2), body)
                for t in np.arange(.05, .61, .05):
                    result = sample(observer, float(t))
                self.assertFalse(result['phases']['O06-01']['complete'])
                self.assertFalse(observer._seen['chair']['hand_contact_seen'])

    def test_other_push_tasks_keep_their_handle_requirement(self):
        env = fixture(task='I08')
        observer = SceneScoringObserver(env).start()
        set_free(env, 'chair', (1, 0, .1999))
        move_contact(env, (.731, 0, .2))
        for t in np.arange(.05, .61, .05):
            result = sample(observer, float(t))
        self.assertTrue(observer._seen['chair']['hand_contact_seen'])
        self.assertFalse(observer._seen['chair']['handle_seen'])
        self.assertFalse(result['phases']['I08-01']['complete'])

    def test_outside_moving_or_brief_park_are_not_terminal(self):
        for label in ('outside', 'moving', 'brief'):
            with self.subTest(label=label):
                env = fixture()
                observer = SceneScoringObserver(env).start()
                set_free(env, 'chair', (2.51, 1, .1999) if label == 'outside' else (2, 1, .1999))
                move_contact(env, (3.5, 3.5, 1))
                if label == 'moving':
                    env.data.qvel[0] = .2
                    mujoco.mj_forward(env.model, env.data)
                end = .16 if label == 'brief' else 1.5
                for t in np.arange(.05, end, .05):
                    result = sample(observer, float(t))
                self.assertFalse(result['terminal'])


if __name__ == '__main__':
    unittest.main()
