"""Exercise the launcher's actual substep loop with a deterministic CPU fixture.

Only the loop and its timing publications are compiled from the launcher AST;
startup, model loading, DDS, PICO and simulation are never invoked.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

from g1_humanoidbench_teleop import record_timing


def launcher_nodes():
    tree = ast.parse(Path(__file__).with_name('g1_humanoidbench_teleop.py').read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    for parent in ast.walk(main):
        for _, body in ast.iter_fields(parent):
            if not isinstance(body, list):
                continue
            for index, node in enumerate(body):
                if (isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
                        and isinstance(node.iter.func, ast.Name) and node.iter.func.id == 'range'
                        and len(node.iter.args) == 1 and isinstance(node.iter.args[0], ast.Name)
                        and node.iter.args[0].id == 'nstep'):
                    nodes = [node]
                    for following in body[index+1:]:
                        if (isinstance(following, ast.Expr) and isinstance(following.value, ast.Call)
                                and isinstance(following.value.func, ast.Name)
                                and following.value.func.id == 'record_timing'):
                            nodes.append(following)
                        else:
                            break
                    guard = next(item for item in body if isinstance(item, ast.If)
                                 and isinstance(item.test, ast.Compare)
                                 and isinstance(item.test.left, ast.Name)
                                 and item.test.left.id == 'lag')
                    return (compile(ast.Module(body=nodes, type_ignores=[]), '<launcher substeps>', 'exec'),
                            compile(ast.Module(body=[guard], type_ignores=[]), '<launcher lag guard>', 'exec'))
    raise AssertionError('Could not locate the actual launcher substep loop')


class LauncherTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.step_code, cls.guard_code = launcher_nodes()

    def run_steps(self, *, scoring_enabled=True, finish_after=None):
        clock = [0.]
        events = []
        session = {'physics_steps': 0, 'control_exchanges': 0}
        scoring = SimpleNamespace(finished=False)

        def spend(kind, seconds):
            events.append(kind)
            clock[0] += seconds

        def capture():
            spend('capture', .002)
            scoring.finished = finish_after is not None and events.count('capture') >= finish_after

        scoring.capture_step = capture
        scoring.set_teleop_control_mode = lambda mode: spend('mode', .0001)
        namespace = dict(time=SimpleNamespace(perf_counter=lambda: clock[0]),
            nstep=3, command=None, sonic=SimpleNamespace(wall_anchor=0., teleop_status=[0]*6),
            adapter=SimpleNamespace(exchange=lambda: spend('exchange', .0005),
                                    apply_command=lambda command: spend('apply', .0003)),
            env=SimpleNamespace(data=SimpleNamespace(time=0.), step=lambda: spend('step', .001)),
            scoring=scoring if scoring_enabled else None,
            cadence=SimpleNamespace(due=lambda now: True),
            session=session, exchange_s=0., physics_s=0., capture_s=0.,
            active_timings={}, record_timing=record_timing)
        exec(self.step_code, namespace)
        return namespace, events

    def test_capture_and_physics_have_disjoint_time_and_preserve_step_order(self):
        values, events = self.run_steps()
        self.assertEqual(events, ['exchange', 'mode', 'apply', 'step', 'capture']*3)
        self.assertEqual(values['session']['physics_steps'], 3)
        stages = values['active_timings']
        self.assertAlmostEqual(stages['physics_and_motor_pd']['total_s'], 3*.0013)
        self.assertAlmostEqual(stages['scoring_capture_step']['total_s'], 3*.002)
        self.assertAlmostEqual(stages['dds_exchange_with_pacing']['total_s'], 3*.0006)
        self.assertAlmostEqual(sum(row['total_s'] for row in stages.values()), .0117)

    def test_terminal_capture_stops_before_the_next_motor_command(self):
        values, events = self.run_steps(finish_after=2)
        self.assertEqual(events, ['exchange', 'mode', 'apply', 'step', 'capture']*2)
        self.assertEqual(values['session']['physics_steps'], 2)
        self.assertAlmostEqual(values['active_timings']['physics_and_motor_pd']['total_s'], 2*.0013)
        self.assertAlmostEqual(values['active_timings']['scoring_capture_step']['total_s'], 2*.002)

    def test_disabled_scoring_retains_every_physics_step(self):
        values, events = self.run_steps(scoring_enabled=False)
        self.assertEqual(events, ['exchange', 'apply', 'step']*3)
        self.assertEqual(values['session']['physics_steps'], 3)
        self.assertEqual(values['active_timings']['scoring_capture_step']['total_s'], 0.)

    def test_lag_guard_keeps_250ms_boundary_and_reports_split_work(self):
        values, _ = self.run_steps()
        values.update(lag=.25, env=SimpleNamespace(model=SimpleNamespace(opt=SimpleNamespace(timestep=.002))))
        exec(self.guard_code, values)
        values['lag'] = .251
        with self.assertRaisesRegex(RuntimeError, r'physics 3\.9 ms, DDS/pacing 1\.8 ms, capture 6\.0 ms, scoring tick'):
            exec(self.guard_code, values)


if __name__ == '__main__':
    unittest.main()
