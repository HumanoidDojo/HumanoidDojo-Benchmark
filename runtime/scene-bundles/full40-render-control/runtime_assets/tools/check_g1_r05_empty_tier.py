"""R05 upright placement uses the actual selected tier, not a small slot."""
import math
import unittest

import mujoco
import numpy as np

from check_g1_scoring_observer import toy, set_free, sample
from g1_scoring_observer import SceneScoringObserver
from g1_task_scoring import TaskScorer


XML = '''<mujoco><worldbody><geom type="plane" size="8 8 .1"/>
 <body name="shelf" pos="2 2 0">
  <geom name="lower" type="box" pos="0 0 .1675" size="1.3 .45 .0125"/>
  <geom name="target_tier" type="box" pos="0 0 .6575" size="1.3 .45 .0125"/>
  <geom name="upper" type="box" pos="0 0 1.1375" size="1.3 .45 .0125"/>
  <geom name="back" type="box" pos="0 0 .7" size="1.3 .0125 .7"/>
 </body>
 <body name="other_shelf" pos="5 2 .6575"><geom type="box" size=".5 .45 .0125"/></body>
 <body name="bottle" pos="0 0 .89"><freejoint/>
  <geom type="cylinder" pos="0 0 .122" size=".042 .122" mass=".52"/>
 </body>
 <body name="g1_pelvis" pos="7 7 .8"/>
 <body name="g1_right_hand_palm_link" pos="7 7 1"><geom type="box" size=".04 .04 .04"/></body>
 </worldbody></mujoco>'''


def fixture():
    goals = {'placement': {'shelf': {'local_min': [-1.28, -.45, .67],
             'local_max': [1.28, -.0125, 1.125], 'support_geom': 'target_tier'}}}
    env = toy(XML, 'R05', ['bottle', 'shelf'], goals=goals)
    env.task['shelf_placement'] = {'support_geom': 'target_tier',
                                  'upright_cos': math.cos(math.radians(15))}
    return env, SceneScoringObserver(env).start()


def placed(observer, at=1.25):
    result = None
    for t in np.arange(.05, at + .001, .05):
        result = sample(observer, float(t))
    return result


class EmptyTierTests(unittest.TestCase):
    def test_upright_on_either_end_of_front_tier_passes(self):
        for x in (1., 3.):
            env, ob = fixture()
            set_free(env, 'bottle', [x, 1.8, .6699])
            result = placed(ob)
            self.assertTrue(result['terminal'], result['terminal_evidence'])
            ev = result['terminal_evidence']['R05-04']
            self.assertTrue(ev['upright'])
            self.assertEqual(ev['required_shelf_geom'], 'target_tier')
            self.assertTrue(ev['destination_support'])

    def test_wrong_level_side_floor_held_tilt_and_motion_rejected(self):
        cases = [('lower', [1., 1.8, .1799]), ('upper', [1., 1.8, 1.1499]),
                 ('back_side', [1., 2.2, .6699]), ('other_shelf', [5., 1.8, .6699]),
                 ('airborne', [1., 1.8, .72]), ('floor', [0., 0., -.0001]),
                 ('held', [1., 1.8, .6699]), ('tilted', [1., 1.8, .6699]),
                 ('inverted', [1., 1.8, .9139]), ('moving', [1., 1.8, .6699]),
                 ('spinning', [1., 1.8, .6699])]
        for name, pos in cases:
            with self.subTest(name=name):
                env, ob = fixture()
                quat = [1., 0., 0., 0.]
                if name == 'tilted':
                    angle = math.radians(30)
                    quat = [math.cos(angle/2), 0., math.sin(angle/2), 0.]
                if name == 'inverted':
                    quat = [0., 1., 0., 0.]
                set_free(env, 'bottle', pos, quat)
                if name == 'held':
                    env.model.body_pos[env.model.body('g1_right_hand_palm_link').id] = [1., 1.725, .79]
                if name in ('moving', 'spinning'):
                    dof = env.model.jnt_dofadr[env.model.body_jntadr[env.model.body('bottle').id]]
                    env.data.qvel[dof + (3 if name == 'spinning' else 0)] = .5
                mujoco.mj_forward(env.model, env.data)
                self.assertFalse(placed(ob)['terminal'], name)

    def test_real_pickup_and_deposit_proves_short_arrival_and_alignment(self):
        env, ob = fixture()
        hand = env.model.body('g1_right_hand_palm_link').id
        set_free(env, 'bottle', [0., 0., 1.1])
        env.model.body_pos[hand] = [0., -.075, 1.22]
        mujoco.mj_forward(env.model, env.data)
        scorer = TaskScorer('R05');scorer.start(0.)
        for t in np.arange(.05, .31, .05):
            result = sample(ob, float(t));scorer.update(result)
        self.assertTrue(result['phases']['R05-01']['complete'])
        env.model.body_pos[hand] = [7., 7., 1.]
        set_free(env, 'bottle', [1., 1.8, .6699])
        for t in np.arange(.35, 1.61, .05):
            result = sample(ob, float(t));snap = scorer.update(result)
        self.assertTrue(all(p['complete'] for p in result['phases'].values()), result)
        self.assertTrue(snap['ready_to_finish'])
        for pid in ('R05-02', 'R05-03'):
            self.assertEqual(result['phases'][pid]['evidence']['arrival_evidence'],
                             'released_upright_on_target_tier')

    def test_deposit_without_pickup_does_not_invent_history(self):
        env, ob = fixture()
        set_free(env, 'bottle', [1., 1.8, .6699])
        result = placed(ob)
        self.assertTrue(result['terminal'])
        self.assertFalse(result['phases']['R05-01']['complete'])
        self.assertFalse(result['phases']['R05-02']['complete'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
