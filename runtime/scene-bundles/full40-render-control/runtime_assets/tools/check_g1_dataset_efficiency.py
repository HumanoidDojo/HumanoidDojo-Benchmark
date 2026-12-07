"""Dataset comparison invariants; no simulation, model, or robot control."""
import copy
import json
from pathlib import Path
import unittest

from g1_dataset_efficiency import compare_dataset_efficiency, rescore_snapshot
from g1_motion_quality import ENGINE_SHA256, MotionQualityAccumulator, load_config


class DatasetEfficiencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent
        run = root/'policy-validation/live_nominal_74000/attempts/reference_apartment_H01_0000/result.json'
        cls.scoring = json.loads(run.read_text())['scoring']
        cls.config = load_config()
        phases = {pid: dict(path_m=1., duration_s=2., reference_count=97, episode_indices=list(range(97)))
                  for pid in ('H01-01', 'H01-02')}
        cls.bank = [dict(task_id='H01', policy='dataset_trajectories', eligible=True,
            engine_sha256=ENGINE_SHA256, config_sha256=cls.config['config_sha256'],
            source_dataset='/fixture/selected-dataset', reference_sha256='fixture-baseline',
            aggregation='median', scope='full_scoring_episode_linked_to_saved_demo', phases=phases)]

    def test_dataset_selection_independent_of_pose_and_offline_online_equal(self):
        updated = compare_dataset_efficiency(self.scoring['motion_quality'], self.bank, self.config)
        engine = MotionQualityAccumulator('H01', mode='autonomous', config=self.config,
                                        reference=self.bank, initial_state={'task_id':'H01'})
        for pid, phase in updated['phase_quality'].items():
            if pid not in self.bank[0]['phases']:
                continue
            p = engine._phase(pid)
            self.assertEqual(p.reference_match['reference_count'], 97)
            stats = phase['phase_stats']
            p.path, p.duration, p.start = stats['path_m'], stats['duration_s'], stats['start_sim_time']
            for key in ('pathEconomy', 'timeEfficiency'):
                self.assertAlmostEqual(engine._detail(p, key)['value'], phase['metric_details'][key]['value'])
                self.assertEqual(phase['metric_details'][key]['evidence']['selection']['aggregation'], 'median')

    def test_score_appears_without_changing_physics_or_other_metrics(self):
        original = copy.deepcopy(self.scoring)
        updated = rescore_snapshot(original, self.bank, self.config)
        self.assertIsNone(original['official_score'])
        self.assertIsInstance(updated['official_score'], float)
        self.assertTrue(updated['success'])
        self.assertEqual(original, self.scoring)
        for pid, phase in original['motion_quality']['phase_quality'].items():
            for key in ('smoothness','continuity','balance','objectRelation','contact'):
                self.assertEqual(phase['metric_details'][key], updated['motion_quality']['phase_quality'][pid]['metric_details'][key])
        hold = updated['motion_quality']['phase_quality']['H01-03']['metric_details']
        self.assertEqual(hold['pathEconomy']['status'], 'not_applicable')
        self.assertEqual(hold['timeEfficiency']['status'], 'not_applicable')

    def test_failure_and_invalid_remain_zero_and_null(self):
        from g1_task_scoring import _refresh
        for invalid in (False, True):
            original = copy.deepcopy(self.scoring)
            original.update(terminated=not invalid, execution_valid=not invalid)
            original = _refresh(original)
            updated = rescore_snapshot(original, self.bank, self.config)
            self.assertEqual(updated['official_score'], None if invalid else 0.)
            self.assertEqual(updated['status'], 'invalid' if invalid else 'failed')

    def test_changed_config_and_missing_bank_rejected(self):
        for bank in ([], [dict(self.bank[0], config_sha256='different')]):
            with self.assertRaises(ValueError):
                compare_dataset_efficiency(self.scoring['motion_quality'], bank, self.config)


if __name__ == '__main__':
    unittest.main(verbosity=2)
