"""Exercise the real lag-stop branch without hardware, DDS, or a viewer."""
import ast
from contextlib import redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
import unittest

from check_g1_r01_terminal_freeze import fixture
from g1_humanoidbench_teleop import hold_completed_scene, hold_terminal_result
from g1_sonic_demo import SceneReset


SOURCE = Path(__file__).with_name('g1_humanoidbench_teleop.py')
TREE = ast.parse(SOURCE.read_text())
GUARD = next(node for node in ast.walk(TREE) if isinstance(node, ast.If)
             and isinstance(node.test, ast.Compare)
             and isinstance(node.test.left, ast.Name) and node.test.left.id == 'lag'
             and isinstance(node.test.comparators[0], ast.Constant)
             and node.test.comparators[0].value == .25)
MODULE = ast.fix_missing_locations(ast.Module(body=[ast.For(
    target=ast.Name(id='_cycle', ctx=ast.Store()),
    iter=ast.Tuple(elts=[ast.Constant(value=0)], ctx=ast.Load()),
    body=[GUARD, ast.Expr(value=ast.Call(func=ast.Attribute(
        value=ast.Name(id='continued', ctx=ast.Load()), attr='append', ctx=ast.Load()),
        args=[ast.Constant(value=True)], keywords=[]))], orelse=[])], type_ignores=[]))
CODE = compile(MODULE, str(SOURCE), 'exec')


def run_guard(runtime, lag=.251):
    scope = dict(lag=lag, scoring=runtime, session={}, report={}, continued=[],
        physics_s=.0065, exchange_s=.0009, capture_s=.0213,
        active_timings={'task_scoring': {'last_s': .0055}}, nstep=10,
        env=SimpleNamespace(model=SimpleNamespace(opt=SimpleNamespace(timestep=.002))))
    with redirect_stdout(io.StringIO()):
        exec(CODE, scope)
    return scope


class RealtimeStopTests(unittest.TestCase):
    def test_lag_stops_invalid_and_keeps_result_window(self):
        with fixture() as (env, panel, runtime):
            runtime.start()
            env.data.time = 21.36
            result = run_guard(runtime)
            snap = runtime.snapshot()
            self.assertTrue(runtime.finished)
            self.assertEqual(snap['status'], 'invalid')
            self.assertEqual(snap['finish_reason'], 'system_error')
            self.assertIsNone(snap['official_score'])
            self.assertEqual(snap['termination_event']['code'], 'system_error')
            self.assertIn('250 ms behind SONIC', result['session']['error'])
            self.assertEqual(result['continued'], [])
            self.assertTrue(hold_terminal_result(object(), False, runtime))
            runtime.mark_execution_frozen()
            self.assertTrue(runtime.snapshot()['execution_frozen'])
            stopped_at = env.data.time
            calls = []

            def pump(state):
                calls.append(state)
                if len(calls) == 3:
                    raise SceneReset()

            with self.assertRaises(SceneReset), redirect_stdout(io.StringIO()):
                hold_completed_scene(pump, runtime, sleep=lambda _: None)
            self.assertEqual(env.data.time, stopped_at)
            self.assertEqual(calls, ['benchmark_finished']*3)

    def test_headless_does_not_hold_ui(self):
        with fixture() as (env, panel, runtime):
            runtime.start()
            run_guard(runtime)
            self.assertFalse(hold_terminal_result(None, True, runtime))

    def test_boundary_and_below_keep_running(self):
        for lag in (0., .249, .25):
            with self.subTest(lag=lag), fixture() as (env, panel, runtime):
                runtime.start()
                result = run_guard(runtime, lag)
                self.assertFalse(runtime.finished)
                self.assertEqual(result['continued'], [True])
                self.assertNotIn('error', result['session'])

    def test_no_scorer_still_aborts_at_same_threshold(self):
        with self.assertRaisesRegex(RuntimeError, '250 ms behind SONIC'):
            run_guard(None)


if __name__ == '__main__':
    unittest.main(verbosity=2)
