"""Synthetic CPU regressions for counted 50Hz intervals; no robot or GPU execution."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile,unittest
from check_g1_scoring_runtime import FixtureObserver,FixtureQualityObserver,FixtureAdapter,make_runtime
from g1_scoring_runtime import resolve_execution_limits
from g1_humanoidbench_eval import EvaluationContext,EvaluationFinished,parser

class ControlStepTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.out=Path(self.tmp.name)
  for target,klass in [('g1_scoring_observer.SceneScoringObserver',FixtureObserver),('g1_motion_quality_observer.MotionQualityObserver',FixtureQualityObserver)]:
   p=patch(target,klass);p.start();self.addCleanup(p.stop)
  self.runtimes=[];self.addCleanup(self.close)
 def close(self):
  for s in self.runtimes:
   if not s.finished:s.finish('test_cleanup',invalid=True)
 def setup_case(self,limit=9000,**kw):
  env,_,s=make_runtime(self.out,task='O02',max_control_steps=limit,**kw);self.runtimes.append(s)
  ctx=EvaluationContext(env,FixtureAdapter(),{},self.out,s.timeout_s,s);s.start();return env,s,ctx
 def test_9000_boundary_counts_physics_across_api_batches(self):
  e,s,c=self.setup_case();e.data.time=200.;s.tick(force=True)
  for _ in range(5293):c.step([0.],nstep=17)
  c.step([0.],nstep=9) # 89,990 physical substeps = 8,999 completed control intervals.
  self.assertEqual((e.steps,c.completed_control_steps),(89990,8999));self.assertFalse(s.finished)
  with self.assertRaises(EvaluationFinished):c.step([0.],nstep=100)
  self.assertEqual((e.steps,c.completed_control_steps),(90000,9000))
  q=s.snapshot();self.assertEqual(q['finish_reason'],'control_step_limit');self.assertEqual(q['official_score'],0)
  self.assertIsNone(q['task_deadline_s']);self.assertEqual(q['max_control_steps'],9000)
  with self.assertRaises(EvaluationFinished):c.step([0.])
  self.assertEqual(e.steps,90000)
 def test_last_substep_success_beats_budget(self):
  e,s,c=self.setup_case(1);original=e.step
  def step():
   original()
   if e.steps==10:
    e.template['terminal']=True
    for phase in e.template['phases'].values():phase['complete']=True
  e.step=step
  with self.assertRaises(EvaluationFinished):c.step([0.],nstep=30)
  self.assertEqual(s.snapshot()['finish_reason'],'completed');self.assertTrue(s.snapshot()['success'])
  self.assertEqual(e.steps,10)
 def test_partial_control_interval_fatal_failure(self):
  e,s,c=self.setup_case();original=e.step
  def step():
   original()
   if e.steps==3:s.observer.events={'fall':{'code':'fall','message':'synthetic'}}
  e.step=step
  with self.assertRaises(EvaluationFinished):c.step([0.],nstep=10)
  self.assertEqual(e.steps,3);self.assertEqual(c.completed_control_steps,0)
  self.assertEqual(s.snapshot()['official_score'],0)
 def test_required_missing_at_limit_is_not_zero(self):
  e,s,c=self.setup_case(1);e.template['unavailable']=[{'required':True,'code':'fixture_missing','message':'fixture'}]
  with self.assertRaises(EvaluationFinished):c.step([0.],nstep=10)
  self.assertIsNone(s.snapshot()['official_score']);self.assertIsNone(s.snapshot()['valid'])
 def test_direct_capture_caller_stops_without_tick_polling(self):
  e,s,c=self.setup_case(2)
  for _ in range(19):e.step();s.capture_step()
  self.assertFalse(s.finished);e.step();s.capture_step()
  self.assertTrue(s.finished);self.assertEqual(s.completed_control_steps,2)
 def test_preparation_and_observation_polls_do_not_count(self):
  e,_,s=make_runtime(self.out,task='O02');self.runtimes.append(s)
  for _ in range(10):e.step();s.capture_step()
  self.assertEqual(s.captured_physics_steps,0);s.start()
  for _ in range(10):s.tick(force=True)
  self.assertEqual(s.completed_control_steps,0)
 def test_legacy_seconds_are_explicit(self):
  e,s,c=self.setup_case(None,timeout_s=.04)
  with self.assertRaises(EvaluationFinished):c.step([0.],nstep=100)
  self.assertEqual(e.steps,20);self.assertEqual(s.snapshot()['finish_reason'],'timeout')
 def test_invalid_and_ambiguous_limits_rejected(self):
  for x in (0,-1,True,1.5):
   with self.assertRaises(ValueError):resolve_execution_limits(x)
  with self.assertRaises(ValueError):resolve_execution_limits(9000,180)
  self.assertEqual(resolve_execution_limits()['max_control_steps'],9000)
  self.assertEqual(resolve_execution_limits(max_sim_seconds=240)['scoring_timeout'],240)
 def test_cli_and_checkpoint_default_steps(self):
  args=parser().parse_args([])
  self.assertIsNone(args.max_sim_seconds);self.assertIsNone(args.scoring_timeout)
  self.assertEqual(resolve_execution_limits(args.max_control_steps,args.max_sim_seconds,args.scoring_timeout)['max_control_steps'],9000)
  from g1_checkpoint_benchmark import build_eval_command
  a=SimpleNamespace(task='O02',max_sim_seconds=None,max_control_steps=None,policy_config=Path('/tmp/p.json'),scene='office',episodes=1,seed=42,quality_reference=Path('/tmp/ref'),appearance_profile='original',spatial_randomization=False)
  command=build_eval_command(a,{'runtime':{'humanoidbench_root':'/tmp/hb'}},Path('/tmp/output'))
  self.assertEqual(command[command.index('--max-control-steps')+1],'9000');self.assertNotIn('--max-sim-seconds',command)
if __name__=='__main__':unittest.main()
