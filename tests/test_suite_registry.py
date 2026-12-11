import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('suite_registry', ROOT / 'benchmark/tasks/registry.py')
registry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(registry)


class SuiteRegistryTests(unittest.TestCase):
    def test_all_56_logical_tasks_and_164_stages(self):
        tasks = registry.catalog()['tasks']
        self.assertEqual(len(tasks), 56)
        self.assertEqual(sum(len(row['phases']) for row in tasks), 164)
        self.assertEqual(len({(row['suite'], row['task_id']) for row in tasks}), 56)
        self.assertTrue(all(row['acceptance'].startswith('pending') for row in tasks))

    def test_dataset_folder_names_do_not_define_logical_suites(self):
        dex = registry.resolve('dex', 'S01')
        tac = registry.resolve('tac', 'S01')
        self.assertEqual(dex['dataset_views'], tac['dataset_views'])
        self.assertFalse(dex['tactile'])
        self.assertTrue(tac['tactile'])
        self.assertIn('Humanoid-Tac/five-finger', dex['dataset_views']['30']['storage'])
        gripper = registry.resolve('tac', 'H05')
        self.assertEqual(gripper['runtime_task_id'], 'H04')
        self.assertIn('Humanoid-Dex/gripper/H05', gripper['dataset_views']['50']['storage'])
        self.assertEqual(gripper['scoring_protocol'], 'gripper-archive-phase-completion-v1-20261203')
        self.assertTrue((ROOT / gripper['protocol_binding']).is_file())

    def test_existing_rates_and_public_runtime_mapping_are_preserved(self):
        task = registry.resolve('main', 'R01')
        self.assertEqual(task['runtime_task_id'], 'R08')
        self.assertEqual(str(registry.data_path('/dataset', 'main', 'R01', 50)),
                         '/dataset/Humanoid-Main%20/Retail/R01/50hz')
        real = registry.resolve('real', 'drawer_pick_toy')
        self.assertEqual(set(real['dataset_views']), {'30'})
        with self.assertRaisesRegex(ValueError, 'No pinned 50'):
            registry.data_path('/dataset', 'real', 'drawer_pick_toy', 50)
        with self.assertRaises(ValueError):
            registry.resolve('dex', 'H01')
        with self.assertRaises(ValueError):
            registry.resolve('main', '../H01')


if __name__ == '__main__':
    unittest.main()
