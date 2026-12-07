"""CPU-only H03 placement re-pickup fee waiver and historical-policy checks."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import unittest

from check_g1_motion_quality import sample
from g1_motion_quality import MotionQualityAccumulator, load_config
from g1_recoverable_deviations import RegraspOnlyTracker
from g1_task_scoring import TaskScorer

HERE = Path(__file__).resolve().parent


def observation(t, *, task='H03', phase='H03-03', grasped=True, supported=False, z=1.):
    value = sample(t, task=task, pid=phase)
    value['phases'][0].update(kind='upright_release' if phase == 'H03-03' else 'upright',
        current=False, hand_requirement='any', planned_release=False, maintain_contact=False)
    sides = ['left'] if grasped else []
    value['objects']['box'].update(position=[0., 0., z], contacted_hands=sides,
        grasp_support=dict(available=True, arm_contact_sides=sides,
            arm_normal_force_n={'left': 10. if grasped else 0.},
            side_upward_load_n={'left': 10. if grasped else 0.},
            externally_supported=supported, root_motion_type='free', independent_free_root=True,
            external_support_force_z_n=10. if supported else 0., weight_n=10.,
            minimum_contact_force_n=.5))
    return value


class Stream:
    def __init__(self, task='H03', phase='H03-03', config=None, engine=False):
        self.task, self.phase, self.t = task, phase, 0.
        self.engine = engine
        self.value = (MotionQualityAccumulator(task, config=config) if engine else
                      RegraspOnlyTracker(task, (config or load_config())['recoverable_events']))

    def run(self, seconds=.5, **facts):
        for _ in range(round(seconds*100)):
            sample = observation(self.t, task=self.task, phase=self.phase, **facts)
            if self.engine:
                self.value.add_sample(sample)
            else:
                self.value.begin_sample(self.t, .01)
                self.value.observe_sample(sample)
            self.t += .01
        return self

    def pickup_again(self):
        return self.run(grasped=False, supported=True, z=.8).run(z=1.)

    def regrasp(self):
        return self.run(grasped=False).run()


def unwaived():
    config = load_config()
    config['recoverable_events'].pop('event_fee_waivers', None)
    return config


def score(events, task='H03'):
    scorer = TaskScorer(task)
    scorer.start(0.)
    for phase in scorer.task['phases']:
        scorer.set_quality(phase['id'], 100., 100., reviewer='CPU fixture')
    scorer.update(dict(sim_time=5., phases={phase['id']: {'complete': True}
                      for phase in scorer.task['phases']}, terminal=True,
                      constraints_ok=True, recoverable_events=events))
    return scorer.finish('completed')


class PlacementRepickupWaiverTests(unittest.TestCase):
    def test_exact_placement_repickup_recorded_zero_fee_and_cycle_consumed(self):
        stream = Stream().run().pickup_again()
        tracker = stream.value
        self.assertEqual(tracker.snapshot(), [])
        audit = tracker.diagnostics()['waived_events']
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]['code'], 'repickup')
        self.assertEqual(audit[0]['phase_id'], 'H03-03')
        self.assertEqual(audit[0]['penalty_points'], 0.)
        self.assertEqual(audit[0]['evidence']['support_evidence'], 'measured external load then unsupported lift')
        self.assertFalse(tracker.states['box']['lost'])
        self.assertFalse(tracker.states['box']['resting'])
        stream.phase = 'H03-02'
        stream.run(2.)
        self.assertEqual(tracker.snapshot(), [])
        self.assertEqual(len(tracker.waived_events), 1)

    def test_other_h03_phases_and_other_task_repickup_still_charged(self):
        for task, phase in [('H03', 'H03-01'), ('H03', 'H03-02'), ('H05', 'H05-03')]:
            tracker = Stream(task, phase).run().pickup_again().value
            self.assertEqual([event['code'] for event in tracker.snapshot()], ['repickup'])
            self.assertEqual(tracker.waived_events, [])
            self.assertEqual(score(tracker.snapshot(), task)['recoverable_penalty']['total_deduction'], 5.)

    def test_placement_regrasp_remains_a_five_point_event(self):
        tracker = Stream().run().regrasp().value
        self.assertEqual([event['code'] for event in tracker.snapshot()], ['regrasp'])
        self.assertEqual(tracker.waived_events, [])
        self.assertAlmostEqual(score(tracker.snapshot())['official_score'], 95.)

    def test_multiple_waivers_then_real_charges_keep_unique_original_ids(self):
        stream = Stream().run().pickup_again().pickup_again()
        self.assertEqual(len(stream.value.waived_events), 2)
        stream.phase = 'H03-02'
        stream.run(1.)
        self.assertEqual(stream.value.snapshot(), [])
        stream.regrasp().pickup_again()
        charged = stream.value.snapshot()
        self.assertEqual([event['code'] for event in charged], ['regrasp', 'repickup'])
        ids = [event['event_id'] for event in stream.value.waived_events + charged]
        self.assertEqual(ids, [f'H03:regrasp:{i:06d}' for i in range(1, 5)])
        self.assertEqual(len(set(ids)), 4)
        self.assertAlmostEqual(score(charged)['official_score'], 90.)

    def test_no_config_key_matches_original_tracker_and_old_v2_still_charges(self):
        archive = HERE / 'render-recovery/random-style-before-change' / (
            'b38ce32d9b4e89e661132f333ae2d444da0c6fca91615c0932eab755a537bd38') / 'g1_recoverable_deviations.py'
        spec = importlib.util.spec_from_file_location('_historical_regrasp_tracker', archive)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        current = Stream(config=unwaived())
        previous = Stream(config=unwaived())
        previous.value = original.RegraspOnlyTracker('H03', unwaived()['recoverable_events'])
        for stream in (current, previous):
            stream.run().pickup_again().regrasp()
        self.assertEqual(current.value.snapshot(), previous.value.snapshot())
        self.assertEqual(current.value.diagnostics(), previous.value.diagnostics())
        self.assertEqual([e['code'] for e in current.value.snapshot()], ['repickup', 'regrasp'])
        self.assertAlmostEqual(score(current.value.snapshot())['official_score'], 90.)

    def test_all_quality_details_and_physics_facts_unchanged_fee_audited(self):
        current = Stream(engine=True)
        previous = Stream(engine=True, config=unwaived())
        for stream in (current, previous):
            stream.run().pickup_again()
        new, old = current.value.close(), previous.value.close()
        for pid in new['phase_quality']:
            self.assertEqual(new['phase_quality'][pid]['metric_details'], old['phase_quality'][pid]['metric_details'])
            self.assertEqual(new['phase_quality'][pid]['phase_stats'], old['phase_quality'][pid]['phase_stats'])
        self.assertEqual([event['code'] for event in old['recoverable_events']], ['repickup'])
        self.assertEqual(new['recoverable_events'], [])
        audit = new['recoverable_detection']['waived_events']
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]['event_id'], old['recoverable_events'][0]['event_id'])
        self.assertEqual(audit[0]['evidence'], old['recoverable_events'][0]['evidence'])
        self.assertEqual(audit[0]['penalty_points'], 0.)
        self.assertAlmostEqual(score(new['recoverable_events'])['official_score'], 100.)
        self.assertAlmostEqual(score(old['recoverable_events'])['official_score'], 95.)

    def test_waiver_audit_is_detached_and_survives_invalid_samples(self):
        stream = Stream().run().pickup_again()
        audit = stream.value.diagnostics()
        audit['waived_events'][0]['code'] = 'mutated'
        self.assertEqual(stream.value.diagnostics()['waived_events'][0]['code'], 'repickup')
        stream.value.begin_sample(stream.t + 1., 1., valid=False)
        self.assertEqual(len(stream.value.diagnostics()['waived_events']), 1)
        self.assertEqual(stream.value.snapshot(), [])

    def test_misscoped_waiver_is_rejected_instead_of_broadening_policy(self):
        for field, value in [('task_id', 'H02'), ('phase_id', 'H03-02'), ('code', 'regrasp')]:
            config = deepcopy(load_config()['recoverable_events'])
            config['event_fee_waivers'][0][field] = value
            with self.assertRaises(ValueError):
                RegraspOnlyTracker('H03', config)


if __name__ == '__main__':
    unittest.main(verbosity=2)
