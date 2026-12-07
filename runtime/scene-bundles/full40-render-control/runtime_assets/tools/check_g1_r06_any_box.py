"""R09 accepts either central bottom-shelf box, one identity per attempt.

These fixtures use solved MuJoCo contacts and the production observer. Moving
the small objects by set_free controls the trial without a controller or UI;
neither contact evidence nor scoring results are mocked.
"""
import unittest

import mujoco

from check_g1_r06_open_basket import XML as BASKET_XML, UPRIGHT_POSITION
from check_g1_scoring_observer import sample, set_free, toy
from g1_scoring_observer import SceneScoringObserver
from g1_humanoidbench_r06_shelf import ACCEPTED_BOXES


ALL_BOTTOM_BOXES = ('R11', *('SHOP_STOCK_'+f'{i:03d}' for i in (0,1,2,6,7,8,10,11)))
# Pin the requested pair independently of the production constant: widening
# ACCEPTED_BOXES must fail the contract test instead of widening these trials.
CANDIDATES = ('SHOP_STOCK_008', 'R11')
EXCLUDED = (*[n for n in ALL_BOTTOM_BOXES if n not in CANDIDATES],
            'SHOP_STOCK_013', 'SHOP_STOCK_005')
ABOVE = (2., 2., 1.10)
HAND_AWAY = (4., 4., 1.)
EXTRA_OBJECTS = ''.join(f'''
 <body name="{name}" pos="{1.+.3*(i%4)} {3.4+.4*(i//4)} 1"><freejoint/>
  <geom type="box" size=".05 .04 .11" mass=".35"/>
 </body>''' for i, name in enumerate(ALL_BOTTOM_BOXES[1:])) + '''
 <body name="SHOP_STOCK_013" pos="2.5 3 1.5"><freejoint/>
  <geom type="box" size=".05 .04 .11" mass=".35"/>
 </body>
 <body name="SHOP_STOCK_005" pos="3 3 1"><freejoint/>
  <geom type="cylinder" size=".04 .11" mass=".35"/>
 </body>
'''
XML = BASKET_XML.replace(' <body name="g1_pelvis"', EXTRA_OBJECTS + ' <body name="g1_pelvis"')


def fixture():
    env = toy(XML, 'R09', ['R11', 'R13'])
    env.scene = 'retail'
    env.task['scoring_candidates'] = list(CANDIDATES)
    hinge = env.model.joint('R13_folding_handle_joint').id
    env.data.qpos[env.model.jnt_qposadr[hinge]] = 1.5707963267948966
    mujoco.mj_forward(env.model, env.data)
    observer = SceneScoringObserver(env).start()
    sample(observer, 0.)
    return env, observer


def hand(env, position=HAND_AWAY):
    body = env.model.body('g1_right_hand_palm_link').id
    env.model.body_pos[body] = position
    mujoco.mj_forward(env.model, env.data)


def move(env, name, position, *, held=False):
    set_free(env, name, position)
    hand(env, (position[0]-.0799, position[1], position[2]) if held else HAND_AWAY)


def samples(observer, first_tick, last_tick):
    result = None
    for tick in range(first_tick, last_tick+1):
        result = sample(observer, tick*.05)
    return result


def acquire_above(env, observer, name):
    move(env, name, ABOVE, held=True)
    return samples(observer, 1, 12)


def deposit(env, observer, name):
    move(env, name, UPRIGHT_POSITION)
    return samples(observer, 13, 37)


class R06AnyBoxTests(unittest.TestCase):
    def test_only_the_two_central_boxes_are_candidates(self):
        self.assertEqual(set(ACCEPTED_BOXES), {'SHOP_STOCK_008', 'R11'})
        self.assertEqual(len(ACCEPTED_BOXES), 2)
        _, observer = fixture()
        self.assertEqual(set(observer.object_candidates), {'SHOP_STOCK_008', 'R11'})
        self.assertTrue({'SHOP_STOCK_007', 'SHOP_STOCK_010'}.issubset(EXCLUDED))

    def assert_selected(self, observer, name):
        self.assertEqual(observer.selected_object, name)
        self.assertEqual(observer.objects[0], name)
        self.assertEqual([rule['object'] for rule in observer.rules], [name]*3)

    def test_each_central_box_completes_same_three_phases(self):
        for name in CANDIDATES:
            with self.subTest(box=name):
                env, observer = fixture()
                self.assertIsNone(observer.selected_object)
                self.assertTrue(set(CANDIDATES).issubset(observer.names))
                held = acquire_above(env, observer, name)
                self.assert_selected(observer, name)
                self.assertTrue(held['phases']['R09-01']['complete'], held)
                self.assertTrue(held['phases']['R09-02']['complete'], held)
                self.assertFalse(held['terminal'], held)
                result = deposit(env, observer, name)
                self.assertTrue(result['terminal'], result)
                self.assertTrue(all(row['complete'] for row in result['phases'].values()), result)
                self.assertEqual({row['evidence']['object'] for row in result['phases'].values()}, {name})
                evidence = result['terminal_evidence']['R09-03']
                self.assertTrue(evidence['released'], evidence)
                self.assertTrue(evidence['destination_support'], evidence)
                self.assertTrue(evidence['open_basket_protrusion_allowed'], evidence)

    def test_other_bottom_boxes_upper_box_and_bottle_are_not_candidates(self):
        for name in EXCLUDED:
            with self.subTest(object=name):
                env, observer = fixture()
                acquire_above(env, observer, name)
                result = deposit(env, observer, name)
                self.assertIsNone(observer.selected_object)
                self.assertFalse(result['terminal'], result)
                self.assertFalse(result['phases']['R09-01']['complete'], result)

    def test_deposit_without_observed_grasp_does_not_select_or_finish(self):
        env, observer = fixture()
        move(env, 'SHOP_STOCK_008', UPRIGHT_POSITION)
        result = samples(observer, 1, 30)
        self.assertIsNone(observer.selected_object)
        self.assertFalse(result['terminal'], result)

    def test_brief_grasp_does_not_lock_candidate(self):
        env, observer = fixture()
        move(env, 'SHOP_STOCK_008', ABOVE, held=True)
        samples(observer, 1, 2)
        self.assertIsNone(observer.selected_object)
        hand(env)
        samples(observer, 3, 5)
        # Clear the first box from the grasp pose before bringing in R11;
        # overlapping both boxes would create genuine contacts with both.
        set_free(env, 'SHOP_STOCK_008', (1.2, 3., 1.))
        move(env, 'R11', ABOVE, held=True)
        result = samples(observer, 6, 17)
        self.assert_selected(observer, 'R11')
        self.assertTrue(result['phases']['R09-01']['complete'], result)

    def test_grasping_one_box_and_depositing_another_cannot_join_phases(self):
        env, observer = fixture()
        held = acquire_above(env, observer, 'SHOP_STOCK_008')
        self.assertTrue(held['phases']['R09-02']['complete'], held)
        move(env, 'SHOP_STOCK_008', (1.2, 3., 1.))
        move(env, 'R11', UPRIGHT_POSITION)
        result = samples(observer, 13, 40)
        self.assert_selected(observer, 'SHOP_STOCK_008')
        self.assertFalse(result['terminal'], result)
        self.assertFalse(result['phases']['R09-03']['complete'], result)
        self.assertEqual(result['terminal_evidence']['R09-03']['object'], 'SHOP_STOCK_008')

    def test_release_support_and_full_stability_hold_remain_required(self):
        for condition in ('held', 'unsupported', 'short_hold'):
            with self.subTest(condition=condition):
                env, observer = fixture()
                acquire_above(env, observer, 'SHOP_STOCK_008')
                position = (2., 2., .8889) if condition == 'unsupported' else UPRIGHT_POSITION
                move(env, 'SHOP_STOCK_008', position, held=condition == 'held')
                result = samples(observer, 13, 31 if condition == 'short_hold' else 40)
                evidence = result['terminal_evidence']['R09-03']
                self.assertFalse(result['terminal'], result)
                if condition == 'held':
                    self.assertTrue(evidence['destination_support'], evidence)
                    self.assertFalse(evidence['released'], evidence)
                elif condition == 'unsupported':
                    self.assertTrue(evidence['location_ok'], evidence)
                    self.assertFalse(evidence['destination_support'], evidence)
                else:
                    self.assertTrue(evidence['released'], evidence)
                    self.assertTrue(evidence['destination_support'], evidence)
                    self.assertLess(evidence['hold_seconds'], evidence['required_hold_seconds'])
                    self.assertTrue(samples(observer, 32, 37)['terminal'])

    def test_start_clears_selection_and_can_choose_another_box(self):
        env, observer = fixture()
        acquire_above(env, observer, 'SHOP_STOCK_008')
        self.assertTrue(deposit(env, observer, 'SHOP_STOCK_008')['terminal'])
        set_free(env, 'SHOP_STOCK_008', (1.2, 3., 1.))
        hand(env)
        env.data.time = 0.
        observer.start()
        self.assertIsNone(observer.selected_object)
        self.assertEqual(observer.objects[0], 'R11')
        sample(observer, 0.)
        acquire_above(env, observer, 'R11')
        self.assert_selected(observer, 'R11')
        self.assertTrue(deposit(env, observer, 'R11')['terminal'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
