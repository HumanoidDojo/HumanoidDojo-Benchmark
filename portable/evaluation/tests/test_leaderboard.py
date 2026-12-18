"""CPU contracts for the Main launcher, retained goals and versioned evidence."""
from pathlib import Path
import json
import math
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
from formal_scoring import OBSERVER_REVISION, LiveScorer, PROTOCOL, compact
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
        module, _, sources = bindings('main', load_observer=False)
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
            # The phase budgets alone cannot identify the physical predicates.
            _, _, budgets = bindings()
            with self.assertRaises(ValueError):
                replay(dict(episode, sources=budgets))
            with self.assertRaises(ValueError):
                compact(dict(report, sources=budgets))
            with tempfile.TemporaryDirectory() as out:
                result = Path(out)/'new'
                subprocess.run([sys.executable, '-I', '-B', str(HERE.parents[1]/'tools/score.py'),
                                '--suite', 'main', '--input', tmp, '--output', str(result)],
                               check=True, stdout=subprocess.PIPE)
                row = json.loads((result/'scores.jsonl').read_text())
                self.assertEqual(row['task_id'], 'H10')
                self.assertEqual(row['runtime_evidence']['snapshot'], report['runtime_snapshot'])
                self.assertEqual(read(result/'verification.json')['protocol'], PROTOCOL)

    def test_main_factory_clock_and_thresholds(self):
        # Keep the original observe(), cache, phase and terminal clocks.
        # Only geometry is replaced with a controlled predicate.
        fake_np = SimpleNamespace(isfinite=lambda a: SimpleNamespace(all=lambda: all(map(math.isfinite, a))))
        with patch.dict(sys.modules, mujoco=unittest.mock.Mock(), numpy=fake_np,
                        g1_humanoidbench_cameras=unittest.mock.Mock()):
            _, observer, pins = bindings.__wrapped__('main')
            _, factory, factory_pins = bindings.__wrapped__('factory')
            self.assertEqual(pins, factory_pins)
            self.assertTrue(any('/physical/source/' in name for name in pins))
            self.assertFalse(any('factory_scoring_' in name for name in pins))
            for task in ('I01', 'I02', 'I03'):
                rules = factory.start.__globals__['task_rules'](task, ['part', 'dest', 'source'])
                self.assertNotIn('source_bin', rules[0])
                self.assertNotIn('after', rules[1])
            for task, scene in [('I01', 'factory'), ('H01', 'home')]:
                for end, threshold, drop, expected in (
                    (500, 1., None, True), (499, 1., None, False),
                    (75, .15, None, True), (74, .15, None, False),
                    (480, .96, None, True), (480, .960001, None, False),
                    (500, 1., 250, False), (501, 1., 501, False),
                ):
                    with self.subTest(task=task, end=end, threshold=threshold, drop=drop):
                        obj = object.__new__(observer)
                        data = SimpleNamespace(time=2., qpos=[], qvel=[], ctrl=[])
                        obj.__dict__.update(
                            started=True, task_id=task, d=data, _last_observe=None, _last_capture=None,
                            _system_error=None, thresholds=dict(sample_hz=20, hold_s=threshold),
                            _file_source_bounds=None, object_candidates=[], objects=[], _neighbors=[],
                            pelvis=-1, _completed={}, _rubric={}, _r10_cart=None, unavailable={}, events={},
                            rules=[dict(kind='hold', retain=True)], constraints_ok=True, _robot_path=0.,
                            _capture_calls=0, _max_capture_dt=0., _contact_scope={}, constraint_evidence={},
                            _region_provenance={}, _largest_collision=None)
                        obj.start = lambda: obj
                        obj.capture_step = obj._ensure_support_contacts = lambda: None
                        obj._select_scoring_object = lambda dt: None
                        obj._evaluate = obj._terminal_evaluate = lambda rule: (step != drop, {})
                        env = SimpleNamespace(task=dict(id=task), scene=scene, size=[], catalog={},
                                              model=SimpleNamespace(opt=SimpleNamespace(timestep=.002)),
                                              data=data, magnet=None, whiteboard=None)
                        step = 0
                        with tempfile.TemporaryDirectory() as tmp, patch('formal_scoring.PhaseScorer') as sc, \
                                patch('formal_scoring.bindings', return_value=(None, lambda _: obj, pins)) as load:
                            sc.return_value.sealed = None
                            tap = LiveScorer(env, None, tmp, dict(max_control_steps=9000))
                            load.assert_called_once_with('main')
                            with tap.stream:
                                for step in range(1, end + 1):
                                    data.time += .002
                                    tap.capture_step()
                                if tap.last_step != end:
                                    tap._sample(final=True)
                            result = sc.return_value.update.call_args.args[0]
                            self.assertEqual(result['terminal'], expected)
                            self.assertEqual(result['phases'][task+'-01']['complete'], expected)
                            if end == 480:
                                self.assertAlmostEqual(result['metrics']['dt_s'], .044)

    def test_full_rate_review_replay(self):
        scoring, _, sources = bindings('main', load_observer=False)
        def obs(tick, flags):
            return dict(observation(flags, time=tick*.002, terminal=True), task_id='H09',
                        metrics=dict(capture_calls=tick+1, max_capture_dt_s=.002))
        partial = [1, 0, 1, 1]
        episode = dict(task_id='H09', protocol=PROTOCOL, observer_revision=OBSERVER_REVISION,
                       sources=sources, start_sim_time=0., at_deadline=False,
                       observations=[obs(0, partial), obs(27, partial)])
        self.assertEqual(replay(episode)['status'], 'record_review')
        review = dict(trajectory_sha256='12'*32, reconstruction_sha256='12'*32,
                      physics_steps=27, observations=[obs(t, partial) for t in (0, 25, 27)])
        checked = dict(episode, review=review)
        self.assertEqual(replay(checked)['status'], 'failed')
        self.assertFalse(replay(checked)['phases'][1]['complete'])
        review['observations'][-1] = obs(27, [1]*4)
        self.assertEqual(replay(checked)['status'], 'success')
        for changes in [dict(trajectory_sha256='aa'*32), dict(physics_steps=26),
                        dict(observations=review['observations'][1:])]:
            with self.assertRaises(ValueError):
                replay(dict(checked, review=dict(review, **changes)))
        with self.assertRaises(ValueError):
            replay(dict(checked, observations=[obs(0, [1]*4), obs(27, [1]*4)]))
        review['observations'][1]['metrics']['capture_calls'] -= 1
        with self.assertRaises(ValueError):
            replay(checked)

    def test_phase_sums_and_summary_revision(self):
        scoring, _, _ = bindings()
        sc = PhaseScorer('R02', 0., scoring)
        task = next(t for t in scoring.load_rubric()['tasks'] if t['id'] == 'R02')
        sc.update(dict(observation([], terminal=True),
                       phases={p['id']: dict(complete=True) for p in task['phases']}))
        self.assertEqual(sc.finish(False)['official_score'], 100.)
        base = dict(model='m', checkpoint_sha256='p', scoring_protocol=PROTOCOL,
                    public_task='R02', run='a', trial=0, status='SUCCESS',
                    stage_score=dict(official_score=100., phases=[True]*3))
        current = dict(base, observer_revision=OBSERVER_REVISION)
        pending = dict(current, status='REVIEW', trial=1)
        result = grouped_summary([base, current, pending])['groups']
        self.assertEqual(len(result), 2)
        row = next(r for r in result if r['observer_revision'] == OBSERVER_REVISION)
        self.assertEqual(row['sr'], 100.)
        self.assertEqual(row['success_rate_all_requested'], .5)
        self.assertEqual(row['judged'], 1)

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
                    self.assertIsNone(summary['sr'])
                    self.assertEqual(summary['success_rate_all_requested'], 0.)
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
