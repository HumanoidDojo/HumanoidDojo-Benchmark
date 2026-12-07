"""Read-only geometry memoization checks using real moving MuJoCo bodies."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), '/home/wbc/projects/humanoidbench']
import mujoco
import numpy as np
from humanoidbench.execution.geometry import Geometry
from check_g1_scoring_observer import toy, sample, set_free
from g1_scoring_observer import SceneScoringObserver


XML = '''<mujoco><worldbody>
 <geom type="plane" size="4 4 .1"/>
 <body name="basket" pos="2 2 .3"><freejoint/>
  <geom name="basket_bottom" type="box" size=".3 .2 .03" mass="1"/>
  <geom name="basket_wall" type="box" pos=".28 0 .15" size=".02 .2 .15" mass=".1"/>
 </body>
 <body name="bottle" pos="2 2 .4"><freejoint/>
  <geom type="cylinder" size=".03 .07" mass=".1"/>
 </body>
 <body name="g1_pelvis" pos="3 3 .8"/>
 </worldbody></mujoco>'''


def fixture():
    return toy(XML, 'R02', ['bottle', 'basket'])


def comparable(output):
    result = copy.deepcopy(output)
    result.get('metrics', {}).pop('observer_elapsed_ms', None)
    return result


class UncachedObserver(SceneScoringObserver):
    def _region(self, name, mode):
        return self.geometry.region(name, mode)


class RegionCacheTests(unittest.TestCase):
    def test_three_phase_queries_scan_region_once(self):
        env = fixture()
        observer = SceneScoringObserver(env).start()
        with patch.object(observer.geometry, 'region', wraps=observer.geometry.region) as calls:
            output = sample(observer, .05)
            calls.assert_called_once_with('basket', 'inside')
            # The final phase and terminal measurement expose identical bounds.
            self.assertEqual(output['phases']['R02-03']['evidence']['target_region'],
                             output['terminal_evidence']['R02-03']['target_region'])
            self.assertEqual(len(observer._region_cache), 1)

    def test_moving_and_rotating_basket_invalidates_at_next_observation(self):
        env = fixture()
        cached, uncached = SceneScoringObserver(env).start(), UncachedObserver(env).start()
        poses = [((2, 2, .3), (1, 0, 0, 0)),
                 ((2.7, 1.5, .6), (1, 0, 0, 0)),
                 ((2.7, 1.5, .6), (2**-.5, 0, 0, 2**-.5))]
        previous = None
        for index, (position, rotation) in enumerate(poses, 1):
            set_free(env, 'basket', position, rotation)
            expected = [v.tolist() for v in Geometry(env).region('basket', 'inside')]
            actual = sample(cached, index*.06)
            reference = sample(uncached, index*.06)
            self.assertEqual(comparable(actual), comparable(reference))
            region = actual['phases']['R02-03']['evidence']['target_region']
            self.assertEqual(region, expected)
            if previous is not None:
                self.assertNotEqual(region, previous)
            previous = region

    def test_cache_key_includes_region_mode_and_start_clears_cache(self):
        env = fixture()
        observer = SceneScoringObserver(env).start()
        sample(observer, .05)
        inside = observer._region('basket', 'inside')
        surface = observer._region('basket', 'surface')
        self.assertEqual(len(observer._region_cache), 2)
        self.assertFalse(np.array_equal(inside[0], surface[0]))
        set_free(env, 'basket', (1, 1, .5))
        env.data.time = 0.
        observer.start()
        self.assertEqual(observer._region_cache, {})
        expected = [v.tolist() for v in Geometry(env).region('basket', 'inside')]
        self.assertEqual(sample(observer, .05)['phases']['R02-03']['evidence']['target_region'], expected)

    def test_throttled_measurement_preserves_sample_and_does_not_rescan(self):
        env = fixture()
        observer = SceneScoringObserver(env).start()
        with patch.object(observer.geometry, 'region', wraps=observer.geometry.region) as calls:
            first = sample(observer, .05)
            env.data.time = .06
            result = observer.observe()
            self.assertEqual(result, first)
            self.assertEqual(calls.call_count, 1)
            sample(observer, .11)
            self.assertEqual(calls.call_count, 2)


if __name__ == '__main__':
    unittest.main()
