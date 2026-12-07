"""Regress collection CLI task dispatch without starting/stopping any services.

Run with Python's standard library only. Every launcher invocation uses the real
shell wrapper and a child-process guard so an accidental dry-run regression
cannot restart an active simulation or create a dataset.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest


HERE = Path(__file__).resolve().parent
LAUNCHER = HERE / 'run_g1_sonic_collection.sh'
BENCH_ROOT = Path('/home/wbc/projects/humanoidbench')
DATASET_NAME = 'I10_conveyor_to_right_pallet_yaw90'
USER_OPTIONS = [
    '--humanoidbench-scene', 'factory', '--task', 'I10',
    '--appearance-profile', 'original', '--publish-data',
    '--camera-mode', 'deferred', '--deferred-render-policy', 'manual',
    '--dataset-name', DATASET_NAME, '--scoring-open-browser', '--restart-existing',
]


def option(command, name):
    """Read the executable's argv, supporting both public option spellings."""
    for index, value in enumerate(command):
        if value == name:
            return command[index + 1]
        if value.startswith(name + '='):
            return value.split('=', 1)[1]
    return None


def catalog_prompt(task, scene='factory'):
    rows = json.loads((BENCH_ROOT / 'tasks/catalog40.json').read_text())['tasks']
    row = next(row for row in rows if row['id'] == task and scene in row['scenes'])
    row = {**row, **row.get('scene_overrides', {}).get(scene, {})}
    return row.get('task_prompt') or row.get('instruction_en') or row['instruction']


class CollectionDispatchChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = tempfile.TemporaryDirectory(prefix='g1-collection-dispatch-')
        cls.fixture_root = Path(cls.fixture.name)
        # Python imports sitecustomize before executing the production launcher.
        # The guards protect real running services even if --dry-run is broken.
        (cls.fixture_root / 'sitecustomize.py').write_text(textwrap.dedent('''
            import os
            import sys
            import types
            sys.dont_write_bytecode = True
            def forbidden(*args, **kwargs):
                raise RuntimeError('FORBIDDEN_COLLECTION_SIDE_EFFECT')
            def audit(event, args):
                if event in {'subprocess.Popen', 'os.system', 'os.posix_spawn',
                             'os.fork', 'os.forkpty', 'os.kill', 'os.killpg',
                             'os.mkdir', 'os.rmdir', 'os.remove', 'os.rename'}:
                    forbidden(event, args)
            sys.addaudithook(audit)
            instances = types.ModuleType('g1_sonic_instances')
            for name in ('process_table', 'project_script', '_signal', '_wait', '_alive'):
                setattr(instances, name, forbidden)
            sys.modules['g1_sonic_instances'] = instances
        '''))
        cls.child_env = os.environ.copy()
        cls.child_env.update(PYTHONPATH=str(cls.fixture_root),
                             PYTHONDONTWRITEBYTECODE='1',
                             HUMANOIDBENCH_ROOT=str(BENCH_ROOT))

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def launch(self, options):
        output = self.fixture_root / self.id().rsplit('.', 1)[-1] / 'datasets'
        self.assertFalse(output.parent.exists())
        result = subprocess.run(
            ['bash', str(LAUNCHER), '--dry-run', '--root-output-dir', str(output), *options],
            env=self.child_env, text=True, capture_output=True, timeout=15,
        )
        self.assertNotIn('FORBIDDEN_COLLECTION_SIDE_EFFECT', result.stdout + result.stderr)
        self.assertFalse(output.parent.exists(), 'Dry-run created a dataset directory')
        return result, output

    def plan(self, options, task='I10', prompt=None):
        result, output = self.launch(options)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data['scene'], 'factory')
        self.assertEqual(data['task'], task)
        self.assertEqual(data['dataset_root'], str(output.resolve()))
        simulation = data['simulation_command']
        exporter = data['exporter_command']
        self.assertEqual(simulation[0], str(HERE / 'run_g1_humanoidbench_teleop.sh'))
        self.assertEqual(option(simulation, '--task'), task)
        self.assertEqual(option(simulation, '--humanoidbench-scene'), 'factory')
        self.assertIn('--publish-data', simulation)
        self.assertEqual(exporter[0], str(HERE / 'run_g1_sonic_data_exporter.sh'))
        self.assertEqual(option(exporter, '--task-prompt'),
                         catalog_prompt(task) if prompt is None else prompt)
        self.assertEqual(option(exporter, '--root-output-dir'), str(output))
        self.assertNotIn('--dry-run', simulation)
        self.assertNotIn('--task-prompt', simulation)
        return data

    def test_full_user_command_preserves_i10_and_current_right_slot_prompt(self):
        data = self.plan(USER_OPTIONS)
        simulation, exporter = data['simulation_command'], data['exporter_command']
        self.assertEqual(simulation[1:], [
            '--humanoidbench-scene', 'factory', '--task', 'I10',
            '--appearance-profile', 'original', '--publish-data',
            '--camera-mode', 'deferred', '--scoring-open-browser', '--restart-existing',
        ])
        self.assertEqual(option(exporter, '--source'), 'sim')
        self.assertEqual(option(exporter, '--camera-mode'), 'deferred')
        self.assertEqual(option(exporter, '--deferred-render-policy'), 'manual')
        self.assertEqual(option(exporter, '--dataset-name'), DATASET_NAME)
        self.assertIn('upper-right', option(exporter, '--task-prompt'))
        self.assertIn('far left end of the conveyor', option(exporter, '--task-prompt'))

    def test_equals_task_spelling_is_preserved(self):
        options = USER_OPTIONS.copy()
        index = options.index('--task')
        options[index:index + 2] = ['--task=I10']
        data = self.plan(options)
        self.assertIn('--task=I10', data['simulation_command'])

    def test_explicit_task_prompt_does_not_consume_task(self):
        prompt = 'Lift the conveyor carton into the designated upper-right pallet slot.'
        data = self.plan([*USER_OPTIONS, '--task-prompt', prompt], prompt=prompt)
        self.assertEqual(option(data['simulation_command'], '--task'), 'I10')

    def test_explicit_i01_is_still_available(self):
        data = self.plan(['--humanoidbench-scene', 'factory', '--task', 'I01'], task='I01')
        self.assertTrue(option(data['exporter_command'], '--dataset-name').startswith('factory_I01_'))

    def test_missing_task_rejected_instead_of_defaulting_to_i01(self):
        result, _ = self.launch(['--humanoidbench-scene', 'factory'])
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('Specify --task', result.stderr)
        self.assertNotIn('Starting simulation', result.stdout)

    def test_task_prompt_does_not_substitute_for_missing_task(self):
        result, _ = self.launch(['--humanoidbench-scene', 'factory', '--task-prompt', 'I10'])
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('Specify --task', result.stderr)

    def test_process_guard_is_active_in_child_python(self):
        result = subprocess.run(
            ['python3', '-c', "import subprocess; subprocess.run(['true'])"],
            env=self.child_env, text=True, capture_output=True, timeout=15,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('FORBIDDEN_COLLECTION_SIDE_EFFECT', result.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
