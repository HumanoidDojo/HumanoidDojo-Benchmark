"""I10 completion and pending-review freeze lifecycle regression, without DDS."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from check_g1_scoring_runtime import FixtureObserver, FixtureQualityObserver, make_runtime
from g1_scoring_runtime import terminal_review_ready


def final_evidence():
    return dict(current=True, location_ok=True, released=True, destination_support=True,
                velocity_available=True, hold_seconds=1., required_hold_seconds=1.,
                destination_support_force_n=9.81,
                placement_policy='i10_designated_stack_slot_support_v1')


def eligible_snapshot():
    return dict(task_id='I10', execution_valid=True, constraints_ok=True, terminated=False,
                terminal=True, terminal_available=True, unavailable=[],
                phases=[dict(id=f'I10-{i:02d}', complete=i == 1) for i in range(1, 4)],
                terminal_evidence={'I10-03': final_evidence()})


class I10FreezeTests(unittest.TestCase):
    def test_review_requires_valid_proven_pickup_and_released_stable_terminal(self):
        base = eligible_snapshot()
        self.assertTrue(terminal_review_ready(base))
        guards = [('execution_valid', False), ('constraints_ok', False), ('terminated', True),
                  ('terminal', False), ('terminal_available', False),
                  ('unavailable', [dict(required=True)]), ('task_id', 'I09')]
        for key, value in guards:
            with self.subTest(key=key):
                bad = copy.deepcopy(base); bad[key] = value
                self.assertFalse(terminal_review_ready(bad))
        bad = copy.deepcopy(base); bad['phases'][0]['complete'] = False
        self.assertFalse(terminal_review_ready(bad))
        for key in ('current', 'location_ok', 'released', 'destination_support', 'velocity_available'):
            bad = copy.deepcopy(base); bad['terminal_evidence']['I10-03'][key] = False
            self.assertFalse(terminal_review_ready(bad), key)
        for duration, required in ((.999, 1.), (0., 0.), (float('nan'), 1.),
                                   (1., float('inf')), (None, 1.)):
            bad = copy.deepcopy(base)
            bad['terminal_evidence']['I10-03'].update(hold_seconds=duration, required_hold_seconds=required)
            self.assertFalse(terminal_review_ready(bad))

    def test_normal_three_phase_success_finishes_and_freezes(self):
        self.lifecycle(all_phases=True)

    def test_proven_goal_freezes_missing_history_without_awarding_success(self):
        self.lifecycle(all_phases=False)

    def lifecycle(self, *, all_phases):
        with tempfile.TemporaryDirectory() as folder, \
             patch('g1_scoring_observer.SceneScoringObserver', FixtureObserver), \
             patch('g1_motion_quality_observer.MotionQualityObserver', FixtureQualityObserver):
            env, panel, runtime = make_runtime(Path(folder), task='I10', defer_sealing=True)
            runtime.start(); env.data.time = 98.86
            env.template.update(terminal=True, terminal_available=True,
                                terminal_evidence={'I10-03': final_evidence()})
            for i, phase in enumerate(env.template['phases'].values()):
                phase['complete'] = all_phases or i == 0
            runtime.tick(force=True)
            self.assertTrue(runtime.finished)
            result = runtime.snapshot()
            self.assertEqual(result['finish_reason'], 'completed' if all_phases else 'terminal_pending_review')
            self.assertEqual(result['status'], 'success_pending_quality' if all_phases else 'record_review')
            self.assertIs(result['success'], all_phases)
            if not all_phases:
                self.assertFalse(any(p['complete'] for p in result['phases'][1:]))
                self.assertIsNone(result['official_score'])
            runtime.mark_execution_frozen()
            self.assertTrue(runtime.snapshot()['execution_frozen'])
            self.assertEqual(runtime.snapshot()['frozen_sim_time'], 98.86)
            samples, captures = runtime.observer.samples, runtime.observer.captures
            runtime.tick(force=True); runtime.capture_step()
            self.assertEqual(runtime.observer.samples, samples)
            self.assertEqual(runtime.observer.captures, captures)
            runtime.finalize()


if __name__ == '__main__':
    unittest.main()
