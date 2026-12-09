"""Full40 official-score contracts, using the files selected by its installer."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Full40ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = tempfile.TemporaryDirectory()
        target = Path(cls.workspace.name)
        manifest = json.loads((ROOT / 'resources/scene-bundles/full40-render-control.json').read_text())
        required = {
            'g1_task_scoring.py', 'g1_phase_completion.py', 'g1_scoring_copy.py',
            'g1_equal_quality.py', 'configs/g1_task_scoring_regrasp_policy.json',
            'configs/g1_task_scoring_rubric_20261201_unified_equal_weights.json',
            'configs/g1_task_scoring_thresholds_20261201_unified_equal_weights.json',
        }
        found = set()
        prefix = 'bundle/runtime_assets/tools/'
        for row in manifest['code_files']:
            relative = row['path'].removeprefix(prefix)
            if relative not in required:
                continue
            data = (ROOT / row['source']).read_bytes()
            if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
                raise AssertionError('Installer identity mismatch: ' + row['source'])
            output = target / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
            found.add(relative)
        if found != required:
            raise AssertionError('Missing installed scoring dependencies: ' + str(required - found))
        sys.path.insert(0, str(target))
        cls.scoring = importlib.import_module('g1_task_scoring')

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(cls.workspace.name)
        cls.workspace.cleanup()

    def scorer(self, task='H01', completed=None, terminal=True, quality=None, **extra):
        scorer = self.scoring.TaskScorer(task, mode='autonomous')
        scorer.start(0.)
        phases = scorer.task['phases']
        flags = [True] * len(phases) if completed is None else completed
        observation = dict(sim_time=1., terminal=terminal, constraints_ok=True,
                           valid=True, terminated=False,
                           phases={p['id']: {'complete': flag}
                                   for p, flag in zip(phases, flags)})
        observation.update(extra)
        scorer.update(observation)
        if quality is not None:
            for phase in phases:
                scorer.set_quality(phase['id'], quality, quality, reviewer='contract-fixture')
        return scorer

    def test_all_40_tasks_complete_without_quality(self):
        tasks = self.scoring.load_rubric()['tasks']
        self.assertEqual(len(tasks), 40)
        self.assertEqual(sum(len(t['phases']) for t in tasks), 129)
        for task in tasks:
            with self.subTest(task=task['id']):
                result = self.scorer(task['id']).finish('completed')
                self.assertEqual(result['status'], 'success')
                self.assertAlmostEqual(result['official_score'], 100.)
                self.assertTrue(all(p['score'] == p['budget'] for p in result['phases']))
                self.assertFalse(result['scoring_policy']['quality_affects_score'])

    def test_measured_low_or_zero_quality_does_not_reduce_score(self):
        for quality in (0., 50., 100.):
            with self.subTest(quality=quality):
                result = self.scorer(quality=quality).finish('completed')
                self.assertAlmostEqual(result['official_score'], 100.)
                self.assertTrue(all(p['F'] == quality and p['B'] == quality for p in result['phases']))

    def test_valid_failure_keeps_only_completed_stage_budgets(self):
        for count in range(3):
            with self.subTest(completed=count):
                scorer = self.scorer(completed=[i < count for i in range(3)], terminal=False)
                result = scorer.finish('user_stop')
                expected = sum(p['budget'] for p in result['phases'][:count])
                self.assertEqual(result['status'], 'failed')
                self.assertFalse(result['success'])
                self.assertAlmostEqual(result['official_score'], expected)

    def test_recovery_events_are_retained_without_deductions(self):
        events = [dict(event_id=code, code=code, sim_time=.5) for code in ('regrasp', 'repickup')]
        scorer = self.scorer(recoverable_events=events)
        scorer.update(dict(sim_time=2., recoverable_events=events))
        result = scorer.finish('completed')
        self.assertEqual(len(result['recoverable_events']), 2)
        self.assertEqual(result['recoverable_penalty']['total_deduction'], 0)
        self.assertEqual(result['recoverable_penalty']['points_per_event'], 0)
        self.assertAlmostEqual(result['official_score'], 100.)

    def test_unknown_stages_invalid_and_review_remain_unscored(self):
        unknown = self.scorer(completed=[True, None, False], terminal=False).finish()
        self.assertIsNone(unknown['official_score'])
        self.assertIsNone(unknown['phases'][1]['score'])
        invalid = self.scorer().finish('system_error', invalid=True)
        self.assertEqual(invalid['status'], 'invalid')
        self.assertIsNone(invalid['official_score'])
        review = self.scorer(completed=[True, False, True]).finish()
        self.assertEqual(review['status'], 'record_review')
        self.assertIsNone(review['official_score'])
        missing = self.scorer(unavailable=[dict(code='contact', required=True)]).finish()
        self.assertEqual(missing['status'], 'unmeasurable')
        self.assertIsNone(missing['official_score'])

    def test_running_and_limit_termination_semantics_are_preserved(self):
        self.assertIsNone(self.scorer().snapshot()['official_score'])
        for reason in ('timeout', 'control_step_limit'):
            with self.subTest(reason=reason):
                scorer = self.scorer(completed=[True, False, False], terminal=False)
                result = scorer.finish(reason)
                self.assertTrue(result['terminated'])
                self.assertEqual(result['finish_reason'], reason)
                self.assertEqual(result['status'], 'failed')
                self.assertAlmostEqual(result['official_score'], result['phases'][0]['budget'])
                self.assertEqual(scorer.finish(reason), result)

    def test_constraint_failure_keeps_process_score_but_never_success(self):
        result = self.scorer(constraints_ok=False).finish()
        self.assertEqual(result['status'], 'failed')
        self.assertFalse(result['success'])
        self.assertAlmostEqual(result['official_score'], 100.)


if __name__ == '__main__':
    unittest.main()
