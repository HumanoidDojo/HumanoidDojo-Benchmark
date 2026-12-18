"""CPU contracts for the Main launcher, retained goals and versioned evidence."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from core import grouped_summary, read, write
from evaluate import apply_stage_score
from formal_scoring import LiveScorer, PROTOCOL, compact
from leaderboard import PhaseScorer, bindings, replay, sample_step, verdict


def observation(flags, time=1., terminal=False):
    return dict(sim_time=time, terminal=terminal, constraints_ok=True, terminated=False, valid=True,
                phases={f'H09-0{i}': dict(complete=bool(flag), evidence={})
                        for i, flag in enumerate(flags, 1)})


class LeaderboardTests(unittest.TestCase):
    def test_all_main_phase_budgets(self):
        module, _, _ = bindings()
        tasks = module.load_rubric()['tasks']
        self.assertEqual(len(tasks), 40)
        for task in tasks:
            with self.subTest(task=task['id']):
                sc = PhaseScorer(task['id'], 0., module)
                sc.update(dict(observation([], terminal=True),
                               phases={p['id']: dict(complete=True) for p in task['phases']}))
                snap = sc.finish(True)
                self.assertEqual(verdict(snap), 'SUCCESS')
                self.assertAlmostEqual(snap['official_score'], 100.)
                self.assertFalse(snap['scoring_policy']['quality_affects_score'])

    def test_terminal_constraints_and_unknown_phases(self):
        module, _, _ = bindings()
        for changes in (dict(constraints_ok=False), dict(fatal_events=[dict(code='fall')]), dict(terminal=False)):
            sc = PhaseScorer('H09', 0., module)
            sc.update(dict(observation([1]*4, terminal=True), **changes))
            snap = sc.finish(False)
            self.assertEqual(verdict(snap), 'FAILURE')
            self.assertAlmostEqual(snap['official_score'], 100.)
        sc = PhaseScorer('H09', 0., module)
        sc.update(observation([1, 0]))
        self.assertEqual(verdict(sc.finish(False)), 'REVIEW')

    def test_live_and_cli_recheck_retained_goals(self):
        self.assertEqual([sample_step(i) for i in range(5)], [0, 42, 83, 125, 167])
        self.assertEqual(sample_step(2160), 90000)
        module, _, sources = bindings()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = SimpleNamespace(task=dict(id='H09'), model=SimpleNamespace(opt=SimpleNamespace(timestep=.002)),
                                  data=SimpleNamespace(time=0.), size=[], scene='home', catalog={},
                                  magnet=None, whiteboard=None)
            obs = unittest.mock.Mock()
            obs.start.return_value = obs
            obs.observe.side_effect = [observation([1, 1, 1, 1], 0., True),
                                       observation([1, 1, 1, 0], .084)]
            obs.observe_final.return_value = observation([0, 1, 1, 0], .10)
            identity = dict(checkpoint='test', task='H09', trial=0, max_control_steps=9000)
            with patch('formal_scoring.bindings', return_value=(module, lambda _: obs, sources)):
                tap = LiveScorer(env, None, root, identity)
                for _ in range(50):
                    tap.capture_step()
                report = tap.finish('manual', dict(status='REVIEW'))
            self.assertEqual(report['samples'], 3)
            self.assertEqual(compact(report)['phases'], [False, True, True, False])
            self.assertAlmostEqual(compact(report)['official_score'], 400/7)
            episode = read(root/'observations.jsonl')
            self.assertEqual(replay(episode), report['runtime_snapshot'])
            with self.assertRaises(ValueError):
                replay(dict(episode, sources={}))
            with tempfile.TemporaryDirectory() as out:
                result = Path(out)/'new'
                subprocess.run([sys.executable, '-I', '-B', str(HERE.parents[1]/'tools/score.py'),
                                '--suite', 'main', '--input', tmp, '--output', str(result)],
                               check=True, stdout=subprocess.PIPE)
                row = json.loads((result/'scores.jsonl').read_text())
                self.assertEqual(row['task_id'], 'H10')
                self.assertEqual(row['runtime_evidence']['snapshot'], report['runtime_snapshot'])
                self.assertEqual(read(result/'verification.json')['protocol'], PROTOCOL)

    def test_online_review_and_error_denominators(self):
        module, _, _ = bindings()
        base = dict(model='pi05', internal_task='H09', public_task='H10', checkpoint_sha256='weights',
                    trial=10, random_seed=20261201, run='1', initial_state_sha256='reset', scoring_protocol=PROTOCOL)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root/'episode_manifest.json', dict(seed=7367218866017449062, trial=10, task='H09',
                  initial_sha256='reset', checkpoint_sha256='weights'))
            sc = PhaseScorer('H09', 0., module)
            sc.update(observation([1]*4, terminal=True))
            write(root/'stage-score.json', dict(status='SUCCESS', protocol=PROTOCOL, runtime_snapshot=sc.finish(False)))
            for status in ('SUCCESS', 'FAILURE', 'REVIEW', 'INVALID', 'ERROR'):
                row = dict(base, status=status, online_status=status)
                apply_stage_score(row, root)
                summary, = grouped_summary([row])['groups']
                if status in ('ERROR', 'INVALID'):
                    self.assertEqual(row['status'], status)
                    self.assertIsNone(summary['ps'])
                    self.assertEqual(summary['sr'], 0.)
                else:
                    self.assertEqual(row['online_status'], status)
                    self.assertEqual(row['status'], 'SUCCESS')
                    self.assertEqual(summary['sr'], 100.)
                    self.assertAlmostEqual(summary['ps'], 100.)
                    self.assertEqual(summary['stage_rates'], [100.]*4)
            row = dict(base, status='SUCCESS', random_seed=1)
            apply_stage_score(row, root)
            self.assertEqual(row['status'], 'ERROR')
            (root/'stage-score.json').unlink()
            row = dict(base, status='SUCCESS')
            apply_stage_score(row, root)
            self.assertEqual(row['status'], 'ERROR')
            legacy = dict(row, scoring_protocol=None, status='SUCCESS')
            self.assertEqual(len(grouped_summary([row, legacy])['groups']), 2)
