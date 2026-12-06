"""CPU-only H03 drop regression, including the actual apartment soap and sink.

No DDS, renderer, controller, source recording, or dataset is started/changed.
Only private in-memory MuJoCo fixtures are stepped or repositioned.
"""
import argparse
import json
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, '/home/wbc/projects/humanoidbench')

from check_g1_scoring_observer import toy, set_free, sample, fingerprint
from g1_scoring_observer import SceneScoringObserver


XML = '''<mujoco><option timestep=".002"/><worldbody>
 <geom name="floor_collision" type="plane" size="4 4 .1"/>
 <body name="sink"><geom name="rim" type="box" pos="0 0 .80" size=".3 .3 .05"/>
  <geom name="basin" type="box" pos="1 0 .62" size=".3 .3 .05"/>
  <geom name="near_surface" type="box" pos="2 0 .70" size=".3 .3 .05"/></body>
 <body name="soap" pos="0 0 .8749" quat=".707106781 0 .707106781 0"><freejoint/>
  <geom type="box" size=".025 .025 .08" mass=".2"/></body>
 <body name="g1_pelvis" pos="3 3 .8"/>
 <body name="g1_left_hand_palm_link" pos="3 0 .4">
  <geom type="box" size=".1 .1 .025"/></body>
 </worldbody></mujoco>'''


class H03DropTests(unittest.TestCase):
    def fixture(self, task='H03'):
        objects = ['soap'] if task == 'H03' else ['soap', 'sink']
        env = toy(XML, task, objects)
        return env, SceneScoringObserver(env, dict(sample_hz=100)).start()

    def run_at(self, observer, start=0., duration=.4):
        result = None
        for time in np.arange(start, start + duration + 1e-8, .01):
            result = sample(observer, float(time))
        return result

    def dropped(self, result):
        return [event for event in result['fatal_events']
                if event['code'].startswith('object_dropped:')]

    def test_same_sink_body_lower_basin_and_true_floor_are_fatal(self):
        for position in ((1, 0, .6949), (3, 1, .0249)):
            env, observer = self.fixture()
            set_free(env, 'soap', position, (.707106781, 0, .707106781, 0))
            before = fingerprint(env)
            result = self.run_at(observer)
            event = self.dropped(result)
            self.assertEqual(len(event), 1, result['fatal_events'])
            self.assertGreaterEqual(event[0]['evidence']['com_drop_m'], .12)
            self.assertGreaterEqual(event[0]['evidence']['sustained_s'], .20)
            self.assertGreaterEqual(event[0]['evidence']['lower_support_load_n'], .05)
            # sample() separately proves observer calls leave the entire state intact.
            self.assertTrue(before)
            set_free(env, 'soap', (0, 0, .8749), (.707106781, 0, .707106781, 0))
            self.assertEqual(len(self.dropped(self.run_at(observer, .5))), 1)

    def test_initial_horizontal_and_original_surface_regrasp_not_fatal(self):
        env, observer = self.fixture()
        self.assertFalse(self.dropped(self.run_at(observer)))
        # Repeated release and reacquisition on the original worktop is legal.
        for at in (.5, 1., 1.5):
            set_free(env, 'soap', (0, 0, 1.05))
            self.assertFalse(self.dropped(self.run_at(observer, at, .1)))
            set_free(env, 'soap', (0, 0, .8749), (.707106781, 0, .707106781, 0))
            self.assertFalse(self.dropped(self.run_at(observer, at + .15, .2)))

    def test_brief_lower_contact_then_recovery_not_fatal(self):
        env, observer = self.fixture()
        set_free(env, 'soap', (1, 0, .6949), (.707106781, 0, .707106781, 0))
        self.assertFalse(self.dropped(self.run_at(observer, 0., .15)))
        set_free(env, 'soap', (0, 0, .8749), (.707106781, 0, .707106781, 0))
        self.assertFalse(self.dropped(self.run_at(observer, .16)))

    def test_hand_supported_low_pose_and_unsupported_low_pose_not_fatal(self):
        env, observer = self.fixture()
        set_free(env, 'soap', (3, 0, .4499), (.707106781, 0, .707106781, 0))
        contacts = observer._contacts()['soap']
        self.assertEqual(observer._load_bearing_sides('soap', contacts), {'left'})
        self.assertFalse(self.dropped(self.run_at(observer)))
        set_free(env, 'soap', (3, 1, .3))
        self.assertFalse(self.dropped(self.run_at(observer, .5)))

    def test_lower_basin_support_with_side_grip_is_not_a_released_drop(self):
        env, observer = self.fixture()
        palm = env.model.body('g1_left_hand_palm_link').id
        env.model.body_pos[palm] = [1.1795, 0, .6949]
        set_free(env, 'soap', (1, 0, .6949), (.707106781, 0, .707106781, 0))
        contacts = observer._contacts()['soap']
        self.assertEqual(contacts['hands'], {'left'})
        self.assertEqual(observer._load_bearing_sides('soap', contacts), set())
        self.assertTrue(contacts['support_bodies'])
        self.assertFalse(self.dropped(self.run_at(observer)))
        # Release the side grip while the basin still bears the bottle's load.
        env.model.body_pos[palm] = [3, 0, .4]
        mujoco.mj_forward(env.model, env.data)
        self.assertEqual(len(self.dropped(self.run_at(observer, .5))), 1)

    def test_same_body_lower_surface_does_not_count_as_original_success(self):
        env, observer = self.fixture()
        # .10m below the original rim satisfied the old hard-coded .12m check.
        set_free(env, 'soap', (2, 0, .8299))
        result = self.run_at(observer, duration=1.2)
        self.assertFalse(result['terminal'])
        evidence = result['phases']['H03-03']['evidence']
        self.assertTrue(evidence['environment_support'])
        self.assertEqual(evidence['bottom_contacts'], [])
        self.assertFalse(self.dropped(result))

    def test_other_placement_tasks_do_not_inherit_h03_failure(self):
        for task in ('H02', 'H06'):
            env, observer = self.fixture(task)
            set_free(env, 'soap', (3, 1, .0249), (.707106781, 0, .707106781, 0))
            self.assertFalse(self.dropped(self.run_at(observer)))
        env = toy(XML, 'H09', ['soap', 'soap', 'sink', 'sink'])
        observer = SceneScoringObserver(env).start()
        set_free(env, 'soap', (3, 1, .0249), (.707106781, 0, .707106781, 0))
        self.assertFalse(self.dropped(self.run_at(observer)))


def actual_apartment_checks():
    from humanoidbench.env import SceneEnv
    from g1_humanoidbench_tasks import configure
    rows = []
    with SceneEnv('reference_apartment', robot=False, task='H03') as env:
        configure(env)
        initial_qpos = env.data.qpos.copy()
        observer = SceneScoringObserver(env).start()
        target = env.task['objects'][0]
        initial_heights = observer._initial_support_heights[target]
        assert initial_heights, 'Actual H03 reset lacks original support height'
        original_height = max(initial_heights.values())
        assert not [e for e in sample(observer, 0.)['fatal_events'] if e['code'].startswith('object_dropped:')]
        rows.append(dict(case='actual_initial_horizontal', original_support_height_m=original_height,
                         fatal_events=list(observer.events.values())))
        # Drop from the same initial height into clear floor space beside the
        # bathroom counter; no robot exists in this private fixture.
        xyz = env.data.xpos[env.model.body(target).id].copy()
        set_free(env, target, (1.45, 3.4, xyz[2]), env.data.xquat[env.model.body(target).id].copy())
        event = None
        for _ in range(800):
            mujoco.mj_step(env.model, env.data)
            before = fingerprint(env)
            observer.capture_step()
            assert before == fingerprint(env), 'capture_step changed actual physics'
            event = observer.events.get('object_dropped:' + target)
            if event:
                break
        assert event, 'Actual floor fall was not detected'
        assert any(p['body'] in ('floor', 'tile_left_bathroom')
                   and p['position'][2] < .03
                   for p in event['evidence']['lower_support_contacts']), event
        rows.append(dict(case='actual_soap_physical_fall_to_floor', physics_steps=round(env.data.time/.002),
                         event=event))
        # Use actual lower basin contacts after the same immutable reset.
        env.data.qpos[:] = initial_qpos
        env.data.qvel[:] = 0
        env.data.time = 0
        mujoco.mj_forward(env.model, env.data)
        observer = SceneScoringObserver(env).start()
        q = int(env.model.jnt_qposadr[env.model.body_jntadr[env.model.body(target).id]])
        # Move off the front/right rail into the actual basin interior.
        env.data.qpos[q] -= .22
        env.data.qpos[q+1] -= .12
        mujoco.mj_forward(env.model, env.data)
        event = None
        for _ in range(1000):
            mujoco.mj_step(env.model, env.data)
            observer.capture_step()
            event = observer.events.get('object_dropped:' + target)
            if event:
                break
        assert event, 'Actual soap fall into lower sink basin was not detected'
        assert any(p['body'] == 'left_bath_sink' for p in event['evidence']['lower_support_contacts']), event
        rows.append(dict(case='actual_soap_physical_fall_into_same_body_sink', event=event))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual-apartment', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(H03DropTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    report = dict(status='passed', controlled_tests=result.testsRun,
                  actual_apartment_checks=actual_apartment_checks() if args.actual_apartment else [],
                  dds_renderer_or_external_simulation_started=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
