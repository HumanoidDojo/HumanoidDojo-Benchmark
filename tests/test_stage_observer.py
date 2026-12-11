"""Auxiliary lifecycle and exact replay, without claiming policy acceptance."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('portable_stage_tap', ROOT/'portable/evaluation/stage_observer.py')
TAP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TAP)


class StageTapTests(unittest.TestCase):
    def test_original_result_and_final_step_exception_are_preserved(self):
        class Terminal(Exception):
            pass

        class Outcome:
            def __init__(self, env, root, identity, case, asset):
                self.env, self.root, self.steps = env, Path(root), 0
            def capture_step(self):
                self.steps += 1
                if self.steps == 3:
                    raise Terminal('original stop')
            def close(self, reason):
                return self.env.result

        class Observer:
            calls = []
            def __init__(self, *args):
                self.stream = types.SimpleNamespace(close=lambda: None)
            def capture_step(self):
                self.calls.append('step')
            def finish(self, reason, result):
                self.calls.append(('finish', reason, result))

        module = types.SimpleNamespace(OutcomeMonitor=Outcome)
        with tempfile.TemporaryDirectory() as temp:
            env = types.SimpleNamespace(result={'status': 'SUCCESS'})
            restore = TAP.install_outcome_tap(module, temp, observer_class=Observer)
            monitor = module.OutcomeMonitor(env, temp, {}, {}, {})
            monitor.capture_step(); monitor.capture_step()
            with self.assertRaisesRegex(Terminal, 'original stop'):
                monitor.capture_step()
            result = monitor.close('manual')
            self.assertIs(result, env.result)
            self.assertEqual(Observer.calls[:3], ['step']*3)
            self.assertIs(Observer.calls[-1][-1], env.result)
            self.assertIs(monitor.close('manual'), env.result)
            self.assertEqual(sum(isinstance(c, tuple) for c in Observer.calls), 1)
            restore()
            self.assertIs(module.OutcomeMonitor, Outcome)

    def test_auxiliary_error_is_unavailable_and_cannot_suppress_original(self):
        class Outcome:
            def __init__(self, env, root, *args):
                self.root = Path(root)
            def capture_step(self):
                raise RuntimeError('original failure')
            def close(self, reason):
                return {'status': 'INVALID'}

        class Broken:
            def __init__(self, *args):
                raise ValueError('missing original observer')

        module = types.SimpleNamespace(OutcomeMonitor=Outcome)
        with tempfile.TemporaryDirectory() as temp:
            TAP.install_outcome_tap(module, temp, observer_class=Broken)
            monitor = module.OutcomeMonitor(None, temp, {}, {}, {})
            with self.assertRaisesRegex(RuntimeError, 'original failure'):
                monitor.capture_step()
            self.assertEqual(monitor.close('system_error'), {'status': 'INVALID'})
            row = json.loads((Path(temp)/'stage-score.json').read_text())
            self.assertEqual(row['status'], 'unavailable')
            self.assertNotIn('runtime_snapshot', row)
            self.assertFalse((Path(temp)/'observations.jsonl').exists())

    def test_original_scorer_replay_is_exact_and_capture_catches_transient_event(self):
        # A synthetic physical observer exercises the scheduling API. The
        # scorer itself and CLI replay are the original pinned source bytes.
        script = r'''
import importlib.util,json,pathlib,sys,types
root=pathlib.Path(sys.argv[1]);tmp=pathlib.Path(sys.argv[2])
sys.path[:0]=[str(root/'portable/evaluation'),str(root/'extensions/scoring/python')]
from stage_observer import StageObserver
from sources import prepare_main
sys.path.insert(0,str(prepare_main()))
import g1_task_scoring as rules
class Observer:
    def __init__(self,env,**kw):
        self.env=env;self.events={};self.constraints_ok=True;self._system_error=None;self.captures=0
    def start(self): pass
    def capture_step(self):
        self.captures+=1
        if self.env.step==3:
            self.events['fall']={'code':'fall','message':'synthetic one-step physical event'}
    def observe(self):
        return dict(sim_time=self.env.data.time,valid=True,terminal=False,constraints_ok=True,
                    phases={f'H01-0{i}':{'complete':False} for i in range(1,4)})
env=types.SimpleNamespace(data=types.SimpleNamespace(time=2.),task={'id':'H01'},scene='home',step=0)
def bindings(*args): return rules,Observer,lambda s:False,lambda:{'synthetic_test_observer':'explicit fixture'}
tap=StageObserver(env,tmp,tmp,{'checkpoint':'synthetic','task':'H01','trial':0},binding_factory=bindings)
for i in range(1,9):
    env.step=i;env.data.time=2.+i*.002;tap.capture_step()
report=tap.finish('manual',{'status':'SUCCESS'})
assert report['captured_physics_steps']==3,report
assert report['runtime_snapshot']['status']=='failed',report
assert report['terminal_status']=='SUCCESS',report
assert env.step==8 and env.data.time==2.016
assert tap.observer.captures==3
print(json.dumps({'snapshot':report['runtime_snapshot']}))
'''
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            evidence = path/'evidence'; evidence.mkdir()
            live = subprocess.run([sys.executable, '-I', '-B', '-c', script, str(ROOT), str(evidence)],
                                  capture_output=True, text=True)
            self.assertEqual(live.returncode, 0, live.stderr)
            snapshot = json.loads(live.stdout)['snapshot']
            replay = subprocess.run([sys.executable, '-I', '-B', str(ROOT/'tools/score.py'),
                                     '--suite', 'main', '--input', str(evidence), '--output', str(path/'replay')],
                                    capture_output=True, text=True)
            self.assertEqual(replay.returncode, 0, replay.stderr)
            row = json.loads((path/'replay/scores.jsonl').read_text())
            self.assertEqual(row['runtime_evidence']['snapshot'], snapshot)


if __name__ == '__main__':
    unittest.main()
