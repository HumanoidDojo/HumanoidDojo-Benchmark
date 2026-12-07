"""I10 conveyor-to-stack predicates using genuine solved MuJoCo contacts.

Bodies are deliberately placed between samples to test scoring, not to claim a
robot demonstration. The scene, robot control and running simulator are untouched.
"""
import copy
import unittest

import mujoco
import numpy as np

from check_g1_scoring_observer import sample, set_free, toy
from g1_motion_quality_observer import MotionQualityObserver, load_task_bindings
from g1_scoring_observer import PHASE_COUNTS, SceneScoringObserver, task_rules
from g1_task_scoring import load_rubric, load_thresholds

BOX = 'PALLET_upper_S21_1_15'
SUPPORT = 'S21_1_15'
OBJECTS = [BOX, SUPPORT, 'F03']
XML = '''<mujoco><option timestep=".002"/><worldbody>
  <geom type="plane" size="10 10 .1"/>
  <body name="pallet" pos="1 1 .13"><geom type="box" size=".5 .5 .13"/></body>
  <body name="S21_1_15" pos="1 1 .2598"><freejoint/>
    <geom name="factory_c357" type="box" pos="0 0 .13" size=".2 .15 .13" mass="1"/></body>
  <body name="PALLET_upper_S21_1_15" pos="4 1 .7498"><freejoint/>
    <geom name="factory_c362" type="box" pos="0 0 .13" size=".2 .15 .13" mass="1"/></body>
  <body name="F03" pos="4 1 0"><geom name="roller" type="box" pos="0 0 .70" size=".5 .4 .05"/></body>
  <body name="wrong_stack" pos="2 1 .3898"><geom name="wrong_support" type="box" size=".2 .15 .13"/></body>
  <body name="g1_pelvis" pos="8 8 .8"/>
  <body name="g1_left_hand_palm_link" pos="8 8 1.2"><geom type="box" size=".02 .08 .08"/></body>
  <body name="g1_right_hand_palm_link" pos="8 8 1.5"><geom type="box" size=".02 .08 .08"/></body>
</worldbody></mujoco>'''


class Scenario:
    def __init__(self):
        goals = {'placement': {SUPPORT: {'local_min': [-.068, -.068, .26],
                                        'local_max': [.092, .092, .60]}}}
        self.env = toy(XML, 'I10', OBJECTS, goals=goals)
        self.env.task['constraints'] = ['bimanual_box_carry', 'no_box_handles']
        self.env.task['pallet_placement'] = {'support_geoms': ['factory_c357'],
            'center_tolerance_m': .08, 'slot_center_local_m': [.012, .012, .26]}
        self.observer = SceneScoringObserver(self.env, dict(sample_hz=100)).start()
        self.now = 0.
        self.result = None

    def move(self, xyz, hands=()):
        for side, sign in [('left', -1), ('right', 1)]:
            bid = self.env.model.body('g1_'+side+'_hand_palm_link').id
            self.env.model.body_pos[bid] = (np.asarray(xyz)+[sign*.219, 0., .13]
                                            if side in hands else [8., 8., 1.2+sign*.1])
        set_free(self.env, BOX, xyz)

    def tick(self, duration=.25):
        for _ in range(round(duration/.01)):
            self.now += .01
            self.result = sample(self.observer, self.now)
        return self.result

    def acquire(self):
        self.tick(.05)  # real, released conveyor support establishes origin
        self.move([4., 1., .85], ('left', 'right'))
        self.tick()
        assert self.result['phases']['I10-01']['complete'], self.result

    def transport(self):
        self.acquire()
        self.move([1.012, 1.012, .65], ('left', 'right'))
        self.tick()
        assert self.result['phases']['I10-02']['complete'], self.result


class I10ConveyorPalletTests(unittest.TestCase):
    def test_current_config_is_three_phases_and_other_tasks_keep_budgets(self):
        self.assertEqual(PHASE_COUNTS['I10'], 3)
        self.assertEqual(sum(PHASE_COUNTS.values()), 138)
        self.assertEqual([r['kind'] for r in task_rules('I10', OBJECTS)], ['acquire', 'above', 'place'])
        bindings = load_task_bindings()
        self.assertEqual(bindings['phase_count'], 138)
        self.assertEqual([p['hand_requirement'] for p in bindings['tasks']['I10']['phases']], ['both', 'both', 'any'])
        row = next(t for t in load_rubric()['tasks'] if t['id'] == 'I10')
        self.assertEqual(row['objects'], OBJECTS)
        self.assertEqual(len(row['phases']), 3)
        self.assertAlmostEqual(sum(p['max'] for p in row['phases']), 100.)
        self.assertEqual(load_thresholds()['rubric_version'], load_rubric()['version'])

    def test_source_support_and_both_hands_are_required(self):
        case = Scenario()
        case.move([4., 1., .85], ('left', 'right'))
        case.tick()
        self.assertFalse(case.result['phases']['I10-01']['complete'])
        self.assertFalse(case.result['phases']['I10-01']['evidence']['source_support_observed'])
        case = Scenario(); case.tick(.05)
        case.move([4., 1., .85], ('left',)); case.tick()
        self.assertFalse(case.result['phases']['I10-01']['complete'])
        case = Scenario(); case.acquire()
        self.assertTrue(case.result['phases']['I10-01']['evidence']['source_support_observed'])

    def test_conveyor_box_starts_outside_final_slot(self):
        case = Scenario(); case.tick(1.2)
        self.assertFalse(case.result['terminal'])
        self.assertFalse(case.result['phases']['I10-03']['evidence']['location_ok'])

    def test_real_designated_support_release_and_one_second_complete(self):
        case = Scenario(); case.transport()
        case.move([1.012, 1.012, .5195]); case.tick(.5)
        self.assertFalse(case.result['phases']['I10-03']['complete'])
        case.tick(.65)
        phase = case.result['phases']['I10-03']
        self.assertTrue(phase['complete'], phase)
        self.assertTrue(case.result['terminal'], case.result)
        self.assertTrue(phase['evidence']['destination_support'])
        self.assertEqual(phase['evidence']['required_support_geoms'], ['factory_c357'])
        self.assertEqual(phase['evidence']['placement_policy'], 'i10_designated_stack_slot_support_v1')
        case.move([2., 1., .5195]); case.tick(.1)
        self.assertFalse(case.result['terminal'])
        self.assertFalse(case.result['phases']['I10-03']['complete'])

    def test_off_slot_wrong_stack_unsupported_and_still_held_rejected(self):
        cases = [('off_slot', [1.11, 1.012, .5195], ()),
                 ('wrong_stack', [2., 1., .5195], ()),
                 ('unsupported', [1.012, 1.012, .60], ()),
                 ('still_held', [1.012, 1.012, .5195], ('left', 'right'))]
        for label, position, hands in cases:
            with self.subTest(label=label):
                case = Scenario(); case.transport(); case.move(position, hands); case.tick(1.2)
                self.assertFalse(case.result['phases']['I10-03']['complete'])
                self.assertFalse(case.result['terminal'])

    def test_moving_lower_carton_does_not_move_the_designated_slot(self):
        case = Scenario(); case.transport()
        set_free(case.env, SUPPORT, [1.35, 1.2, .2598])
        case.move([1.362, 1.212, .5195]); case.tick(1.2)
        self.assertFalse(case.result['terminal'], case.result)
        self.assertFalse(case.result['phases']['I10-03']['evidence']['location_ok'])

    def test_quality_has_one_grasp_and_three_current_bindings(self):
        case = Scenario(); case.acquire()
        quality = MotionQualityObserver(case.env, case.observer)
        quality.task_id = 'I10'
        quality._phase_history = {f'I10-{i:02d}': {'complete_latched': False} for i in range(1, 4)}
        quality.set_phase_context(case.result)
        self.assertEqual([p['kind'] for p in quality.rules], ['acquire', 'above', 'place'])
        self.assertTrue(quality._phase_history['I10-01']['complete_latched'])
        self.assertEqual(len(quality._phase_history), 3)


if __name__ == '__main__':
    unittest.main()
