"""Physical O07 extraction/hold predicates with arbitrary file-box orientation."""
from pathlib import Path
import itertools
import sys
import unittest

import mujoco
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), '/home/wbc/projects/humanoidbench']
from check_g1_scoring_observer import toy, sample, set_free
from check_g1_o04_terminal_freeze import scoring_fixture
from g1_scoring_observer import SceneScoringObserver


XML = '''<mujoco><worldbody><geom type="plane" size="4 4 .1"/>
 <body name="cabinet"><geom type="box" pos="0 0 .3" size=".4 .2 .025"/>
  <body name="leftdoor" pos="-.4 -.22 0"><joint type="hinge"/>
   <geom type="box" pos=".2 0 .5" size=".2 .02 .2"/>
   <site name="leftdoor_grasp" pos=".2 -.06 .6"/></body>
  <body name="rightdoor" pos=".4 -.22 0"><joint type="hinge"/>
   <geom type="box" pos="-.2 0 .5" size=".2 .02 .2"/>
   <site name="rightdoor_grasp" pos="-.2 -.06 .6"/></body>
 </body>
 <body name="file" pos="0 0 .475"><freejoint/>
  <geom type="box" size=".04 .02 .15" mass=".1"/></body>
 <body name="table" pos="2 2 .3"><geom type="box" size=".3 .3 .05"/></body>
 <body name="g1_pelvis" pos="3 3 .8"/>
 <body name="g1_right_hand_palm_link" pos=".2 -.28 .6"><geom type="box" size=".06 .06 .025"/></body>
 <body name="g1_left_hand_palm_link" pos="3 3 1"><geom type="box" size=".06 .06 .025"/></body>
 </worldbody></mujoco>'''


def fixture(task='O07'):
    objects = ['leftdoor', 'rightdoor', 'file']
    env = toy(XML, task, objects)
    env.scene = 'office'
    return env


def move_hand(env, side, position):
    env.model.body_pos[env.model.body(f'g1_{side}_hand_palm_link').id] = position
    mujoco.mj_forward(env.model, env.data)


def held_file(env, observer, *, angle=90, x=1.5, side='right', both=False):
    radians = np.deg2rad(angle)
    set_free(env, 'file', (x, 0, 1.2), (np.cos(radians/2), 0, np.sin(radians/2), 0))
    geom = observer.geometry.ids('file')[0]
    vertices = np.array(list(itertools.product(*zip(-env.model.geom_size[geom], env.model.geom_size[geom]))))
    vertices = vertices @ env.data.geom_xmat[geom].reshape(3, 3).T + env.data.geom_xpos[geom]
    lowest = vertices[np.argmin(vertices[:, 2])]
    for hand in ('left', 'right'):
        move_hand(env, hand, [*lowest[:2], lowest[2]-.0245] if both or hand == side else (3, 3, 1))


class O07SingleHandTests(unittest.TestCase):
    def test_tilted_and_horizontal_file_finishes_and_freezes(self):
        for angle in (0, 35, 90):
            with self.subTest(angle=angle):
                env = fixture()
                with scoring_fixture(env) as runtime:
                    runtime.start()
                    def tick(at):
                        env.data.time = float(at)
                        runtime.capture_step()
                        runtime.tick(force=True)
                    tick(.05)  # Genuine handle contact while the door is closed.
                    joint = env.model.body_jntadr[env.model.body('rightdoor').id]
                    env.data.qpos[env.model.jnt_qposadr[joint]] = .8
                    mujoco.mj_forward(env.model, env.data)
                    for t in np.arange(.10, 1.31, .05):
                        tick(t)
                    self.assertTrue(runtime.snapshot()['phases'][0]['complete'])
                    held_file(env, runtime.observer, angle=angle)
                    for t in np.arange(1.35, 2.10, .05):
                        tick(t)
                    self.assertFalse(runtime.finished, 'A hold shorter than one second must not finish')
                    for t in np.arange(2.10, 2.71, .05):
                        tick(t)
                        if runtime.finished:
                            break
                    result = runtime.snapshot()
                    self.assertTrue(runtime.finished)
                    self.assertEqual(result['finish_reason'], 'completed')
                    self.assertTrue(result['terminal'])
                    self.assertTrue(result['constraints_ok'])
                    self.assertTrue(all(p['complete'] for p in result['phases']))
                    self.assertFalse(result['fatal_events'])
                    # This fixture supplies genuine task contacts but no full
                    # robot quality sensors; never fabricate missing F/B.
                    self.assertTrue(result['success'])
                    self.assertFalse(result['phases'][2]['evidence']['vertical_orientation_required'])
                    runtime.mark_execution_frozen()
                    self.assertTrue(runtime.snapshot()['execution_frozen'])

    def test_in_cabinet_unheld_or_moving_are_not_terminal(self):
        for condition in ('in_cabinet', 'unheld', 'moving'):
            with self.subTest(condition=condition):
                env = fixture()
                observer = SceneScoringObserver(env).start()
                held_file(env, observer, x=0 if condition == 'in_cabinet' else 1.5)
                if condition == 'unheld':
                    move_hand(env, 'right', (3, 3, 1))
                if condition == 'moving':
                    joint = env.model.body_jntadr[env.model.body('file').id]
                    env.data.qvel[env.model.jnt_dofadr[joint]] = .3
                    mujoco.mj_forward(env.model, env.data)
                for t in np.arange(.05, 1.61, .05):
                    result = sample(observer, float(t))
                self.assertFalse(result['terminal'])
                self.assertFalse(result['phases']['O07-03']['complete'])

    def test_bimanual_support_or_switching_hand_still_fails(self):
        for condition in ('both', 'switch'):
            with self.subTest(condition=condition):
                env = fixture()
                observer = SceneScoringObserver(env).start()
                held_file(env, observer)
                sample(observer, .05)
                self.assertEqual(observer._chosen_hand, 'right')
                held_file(env, observer, side='left', both=condition == 'both')
                for t in np.arange(.10, .61, .05):
                    result = sample(observer, float(t))
                self.assertFalse(result['constraints_ok'])
                self.assertTrue(any(e['code'] == 'constraint:single_hand_file' for e in result['fatal_events']))

    def test_score_budget_and_quality_formula_are_preserved(self):
        from check_g1_task_scoring import started, grade_all, observation
        scorer = started('O07')
        grade_all(scorer, f=80, b=70)  # Explicit fixture quality, not a robot measurement.
        scorer.update(observation(scorer))
        result = scorer.finish('completed')
        self.assertAlmostEqual(result['official_score'], 74.)
        self.assertEqual(result['constraints'], ['single_hand_file'])


if __name__ == '__main__':
    unittest.main()
