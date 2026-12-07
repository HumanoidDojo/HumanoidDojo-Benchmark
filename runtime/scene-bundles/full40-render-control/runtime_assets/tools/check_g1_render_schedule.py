"""Regression for a live GUI starved by persistent 15--40 ms control lag."""
import unittest

from g1_sonic_demo import should_render_live


class RenderScheduleTests(unittest.TestCase):
    def test_recorded_lag_keeps_display_alive(self):
        for lag in (.016, .025, .040378761012107134):
            last = 0.
            draws = []
            old_draws = []
            old_last = 0.
            for step in range(1, 501):
                now = step*.02
                if ((now-old_last >= .05 and lag < .015) or
                        (now-old_last >= .1-1e-9 and lag < .2)):
                    old_draws.append(now); old_last = now
                if should_render_live(now,last,lag):
                    draws.append(now); last = now
            self.assertEqual(len(old_draws),100, 'Previous fallback limits moderate lag to 10 Hz')
            self.assertEqual(len(draws),250)
            self.assertLessEqual(max(b-a for a,b in zip([0.]+draws,draws)), .041)

    def test_nominal_rate_and_overload_guard(self):
        self.assertFalse(should_render_live(.039,0.,0.))
        self.assertTrue(should_render_live(.04,0.,0.))
        self.assertTrue(should_render_live(.08,0.,.04))
        self.assertTrue(should_render_live(.1,0.,.04))
        self.assertFalse(should_render_live(.08,0.,.1))
        self.assertTrue(should_render_live(.1,0.,.1))
        self.assertFalse(should_render_live(10.,0.,.2))
        self.assertFalse(should_render_live(10.,0.,.26))


if __name__ == '__main__':
    unittest.main(verbosity=2)
