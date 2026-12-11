"""Native scoring versus golden outputs captured from the unmodified commit.

These use synthetic observer evidence, not robot trials or model inference.
"""
import copy
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests/fixtures/main_scoring_reference.json'
GOLDEN = json.loads(FIXTURE.read_text())
# CPython 3.12 introduced compensated float summation. Both exact references
# were captured from the original commit, never from the migrated wrapper.
# Select the matching arithmetic so a platform difference is not mistaken for
# a migration regression (nor hidden using a loose score-only tolerance).
GOLDEN_CASES = (GOLDEN['fixtures'] if sum([1e16, 1., -1e16]) == 1.
                else GOLDEN['python_sum_variants']['legacy_sum']['fixtures'])
TASKS = {row['task_id']: row for row in json.loads((ROOT / 'benchmark/public/tasks.json').read_text())['tasks']}
VERSION = json.loads((ROOT / 'benchmark/manifests/task-numbering.json').read_text())['public_version']


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def evidence(task, scenario):
    phases = {phase['phase_id']: {'complete': True} for phase in TASKS[task]['phases']}
    observation = dict(sim_time=1., valid=True, phases=phases, terminal=True, constraints_ok=True)
    if scenario in ('partial', 'zero', 'latched'):
        for index, value in enumerate(phases.values()):
            value['complete'] = index == 0 and scenario != 'zero'
        observation['terminal'] = False
    if scenario == 'unknown':
        observation.update(phases={}, terminal=False)
    if scenario == 'invalid':
        observation['valid'] = False
    if scenario == 'constraint':
        observation['constraints_ok'] = False
    observations = [observation]
    if scenario == 'latched':
        second = copy.deepcopy(observation)
        second['sim_time'] = 2.
        for value in second['phases'].values():
            value['complete'] = False
        observations.append(second)
    return dict(episode_id=task + '/' + scenario, task_id=task,
                numbering_version=VERSION, start_sim_time=0., observations=observations,
                invalid=scenario == 'invalid')


class NativeScoring(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, '-I', '-B', str(ROOT / 'tools/score.py'), *map(str, args)],
                              capture_output=True, text=True)

    def test_all_40_tasks_match_280_baseline_results_exactly(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / 'input', Path(temp) / 'output'
            source.mkdir()
            data = ''.join(json.dumps(evidence(row['task'], row['scenario'])) + '\n' for row in GOLDEN_CASES)
            path = source / 'observations.jsonl'
            path.write_text(data)
            before = path.read_bytes()
            result = self.run_cli('--suite', 'main', '--input', source, '--output', output)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr +
                             ((output / 'scoring.log').read_text() if (output / 'scoring.log').exists() else ''))
            actual = [json.loads(line) for line in (output / 'scores.jsonl').read_text().splitlines()]
            self.assertEqual(len(actual), 280)
            for expected, value in zip(GOLDEN_CASES, actual):
                with self.subTest(task=expected['task'], scenario=expected['scenario']):
                    self.assertEqual(digest(value), expected['sha256'])
                    self.assertEqual(value['snapshot']['official_score'], expected['score'])
                    self.assertEqual(value['snapshot']['status'], expected['status'])
            self.assertEqual(path.read_bytes(), before)
            launch = json.loads((output / 'launch.json').read_text())
            self.assertFalse(launch['docker_used'])
            self.assertEqual(launch['backend'], 'conda')
            self.assertEqual(actual[210]['runtime_evidence']['task_id'], 'R08')  # public R01

    def test_current_scoring_sources_equal_original_commit_identities(self):
        lock = json.loads((ROOT / 'extensions/scoring/current-source-lock.json').read_text())
        self.assertEqual({row['source']: row['sha256'] for row in lock['files']}, GOLDEN['source_hashes'])
        for row in lock['files']:
            with self.subTest(source=row['source']):
                data = (ROOT / row['source']).read_bytes()
                self.assertEqual(len(data), row['bytes'])
                self.assertEqual(hashlib.sha256(data).hexdigest(), row['sha256'])

    def test_duplicate_and_cross_task_phase_evidence_do_not_publish_scores(self):
        for invalid in ('duplicate', 'phase'):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as temp:
                source, output = Path(temp) / 'input', Path(temp) / 'output'
                source.mkdir()
                row = evidence('H01', 'success')
                if invalid == 'phase':
                    row['observations'][0]['phases']['not-a-phase'] = {'complete': True}
                lines = [row, row] if invalid == 'duplicate' else [row]
                (source / 'observations.jsonl').write_text(''.join(json.dumps(value) + '\n' for value in lines))
                result = self.run_cli('--suite', 'main', '--input', source, '--output', output)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((output / 'scores.jsonl').exists())
                self.assertFalse((output / 'scores.jsonl.partial').exists())
                self.assertEqual(json.loads((output / 'verification.json').read_text())['status'], 'error')

    def test_missing_protocols_are_explicit_and_do_not_return_main_scores(self):
        for suite in ('tac', 'real'):
            with self.subTest(suite=suite):
                result = self.run_cli('--suite', suite, '--check')
                self.assertEqual(result.returncode, 2)
                status = json.loads(result.stdout)
                self.assertFalse(status['available'])
                self.assertIn('reason', status)
        result = self.run_cli('--suite', 'tac', '--variant', 'gripper', '--check')
        self.assertEqual(result.returncode, 0, result.stderr)
        status = json.loads(result.stdout)
        self.assertEqual(status['protocol'], 'gripper-archive-phase-completion-v1-20261203')
        self.assertEqual((status['covered_tasks'], status['suite_tasks']), (4, 8))
        result = self.run_cli('--suite', 'tac', '--variant', 'fivefinger', '--check')
        self.assertEqual(result.returncode, 0, result.stderr)
        status = json.loads(result.stdout)
        self.assertEqual((status['covered_tasks'], status['suite_tasks']), (4, 8))
        self.assertFalse(status['runtime_validated'])

    def test_gripper_uses_original_protocol_and_rejects_cross_suite_evidence(self):
        package = ROOT / 'extensions/scoring'
        pins = json.loads((package / 'vendor/gripper/scorer-pins.json').read_text())
        row = evidence('H05', 'success')
        row.update(protocol='gripper-archive-phase-completion-v1-20261203', finish_reason='completed',
                   observer_source_sha256=pins['robocasa-tools/g1_scoring_observer.py'])
        row['observations'][0]['scored_step'] = 1
        for phase in row['observations'][0]['phases'].values():
            phase.update(available=True, evidence={'synthetic': True})
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / 'input', Path(temp) / 'output'
            source.mkdir()
            (source / 'observations.jsonl').write_text(json.dumps(row) + '\n')
            result = self.run_cli('--suite', 'tac', '--variant', 'gripper', '--input', source, '--output', output)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr +
                             ((output / 'scoring.log').read_text() if (output / 'scoring.log').exists() else ''))
            scored = json.loads((output / 'scores.jsonl').read_text())
            self.assertEqual(scored['runtime_task_id'], 'H04')
            self.assertEqual(scored['rubric_sha256'], pins['robocasa-tools/configs/g1_task_scoring_rubric_20261203_industry_contact_settle.json'])
            self.assertEqual(scored['result']['status'], 'success')
            self.assertAlmostEqual(scored['result']['replay_score'], 100.)
            self.assertTrue(scored['terminal_outcome_is_separate'])
            row['protocol'] = 'main'
            (source / 'observations.jsonl').write_text(json.dumps(row) + '\n')
            result = self.run_cli('--suite', 'tac', '--variant', 'gripper', '--input', source, '--output', Path(temp) / 'wrong')
            self.assertNotEqual(result.returncode, 0)

    def test_restored_fivefinger_sources_match_original_lock_and_stage_budgets(self):
        package = ROOT / 'extensions/scoring'
        lock = json.loads((package / 'source-lock.json').read_text())
        rows = [row for row in lock['files'] if row['path'].startswith('vendor/fivefinger/')]
        self.assertEqual(len(rows), 9)
        for row in rows:
            data = (package / row['path']).read_bytes()
            self.assertEqual(len(data), row['bytes'])
            self.assertEqual(hashlib.sha256(data).hexdigest(), row['sha256'])
        spec = importlib.util.spec_from_file_location('frozen_fivefinger_aggregation', package / 'vendor/fivefinger/g1_phase_completion.py')
        aggregation = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(aggregation)
        rubric = json.loads((package / 'vendor/fivefinger/rubric.json').read_text())
        for task, entry in rubric['tasks'].items():
            self.assertAlmostEqual(sum(stage['budget'] for stage in entry['stages']), 100.)
            for bits in itertools.product((False, True), repeat=3):
                with self.subTest(task=task, bits=bits):
                    phases = [dict(stage, complete=flag) for stage, flag in zip(entry['stages'], bits)]
                    result = aggregation.aggregate(dict(phases=phases))
                    self.assertAlmostEqual(result['process_score'], sum(p['budget'] for p in phases if p['complete']))
            phases = [dict(stage, complete=None) for stage in entry['stages']]
            self.assertIsNone(aggregation.aggregate(dict(phases=phases))['process_score'])


if __name__ == '__main__':
    unittest.main()
