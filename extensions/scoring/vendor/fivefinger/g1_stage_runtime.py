"""GuoBench phase-completion aggregation with the archived dex physical observers.
No motion-quality engine, calibration reference, quality traces or event penalties.
"""
from pathlib import Path
from copy import deepcopy
import hashlib,importlib,json,math,time,uuid
from g1_phase_completion import aggregate
POLICY_VERSION=SCORE_POLICY_VERSION='s01-s04-stage-only-image-20261203'
RUBRIC=json.loads(Path(__file__).with_name('rubric.json').read_text())
CONFIG=dict(version=POLICY_VERSION,scoring_basis='completed_phase_budget',quality_affects_score=False,event_deductions=False,rubric=RUBRIC)
SPECS={'ODEN':('g1_oden_observer','OdenObserver','oden_results'),
       'S02':('g1_grill_observer','GrillObserver','grill_results'),
       'S03':('g1_sweep_observer','SweepObserver','sweep_results'),
       'COFFEE':('g1_coffee_observer','CoffeeObserver','coffee_results')}
class StageRuntime:
 def __init__(self,env,output_dir,panel=None,max_control_steps=9000,mode='autonomous',**kwargs):
  self.env,self.run,self.panel,self.mode=env,Path(output_dir),panel,mode
  self.task={'S01':'ODEN','S04':'COFFEE'}.get(env.task['id'],env.task['id']);module,klass,self.result_dir=SPECS[self.task];self.module=importlib.import_module(module)
  if Path(self.module.__file__).resolve().parent!=Path(__file__).resolve().parent:raise RuntimeError('Unexpected physical observer module')
  self.observer=getattr(self.module,klass)(env.model,env.data)
  self.quality=self.quality_artifact=None
  self.contact_query_adapter=None
  self.rules=RUBRIC['tasks'][self.task];self.max_control_steps=max_control_steps
  dt=float(env.model.opt.timestep);self.control_substeps=round(.02/dt)
  if type(max_control_steps) is not int or max_control_steps<=0 or not math.isclose(dt*self.control_substeps,.02,abs_tol=1e-10):raise ValueError('Invalid control timing')
  self.id=uuid.uuid4().hex;self.reason=None;self.active=self.finished=False;self.next_publish=0.;self.captured_physics_steps=0
  self.start_time=self.last_capture_time=float(env.data.time)
 def start(self):
  if self.active or self.finished:raise RuntimeError('Use a new stage scorer per trial')
  self.observer.start();self.active=True;self.start_time=self.last_capture_time=float(self.env.data.time);self.publish(True)
 def capture_step(self):
  if not self.active:return
  now=float(self.env.data.time);dt=now-self.last_capture_time
  if dt==0:return
  if not math.isclose(dt,float(self.env.model.opt.timestep),abs_tol=1e-8):self.finish('invalid_capture_interval');return
  self.last_capture_time=now;self.captured_physics_steps+=1;s=self.observer.update()
  if s['failure']:self.finish(s['failure'])
  elif s['success']:
   phases=self.observer.status()['phases']
   self.finish('success' if all(x['complete'] for x in phases) else 'terminal_missing_stages')
  elif self.captured_physics_steps//self.control_substeps>=self.max_control_steps:self.finish('missing_required_evidence' if s['unavailable'] else 'control_step_limit')
 def finish(self,reason):
  if self.finished:return
  self.reason,self.finished,self.active=reason,True,False;self.publish(True)
 def snapshot(self):
  s=self.observer.status();phases=[]
  for original,rule in zip(s['phases'],self.rules['stages']):
   phases.append(dict(original,legacy_id=original['id'],**rule))
  missing=bool(s['unavailable']);invalid=self.reason in ('runtime_error','invalid_capture_interval','interrupted','tracking_interrupted','user_stop')
  success=bool(s['success'] and all(p['complete'] for p in phases) and not s['failure'] and not missing and not invalid)
  status='record_review' if self.reason=='terminal_missing_stages' else 'invalid' if invalid else 'unmeasurable' if missing else 'success' if success else 'failed' if self.finished else 'running' if self.active else 'unassessed'
  scored=aggregate(dict(phases=phases));score=scored['process_score']
  official=score if self.finished and self.captured_physics_steps>0 and not invalid and not missing and status!='record_review' else None
  config=dict(CONFIG,physical_predicates=self.module.CONFIG)
  config_sha=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
  penalty=dict(policy_version=POLICY_VERSION,event_count=0,events=[],total_deduction=0.,applied_deduction=0.,points_per_event=0.,scope='disabled')
  return dict(**scored,episode_id=self.id,task_id=self.rules['task_id'],legacy_task=self.task,scoring_enabled=True,
   scoring_condition_version=POLICY_VERSION,physical_condition_version=self.module.VERSION,config_sha256=config_sha,scoring_config=config,
   contact_query_adapter=self.contact_query_adapter,score_policy_version=POLICY_VERSION,quality_policy_version='disabled_stage_only',quality_status='not_applicable_stage_only',quality_artifact=None,motion_quality=None,
   task_name=self.env.task['instruction'],status=status,status_text='阶段评分：'+('成功' if success else s['failure'] or status),
   success=success,terminal=self.finished or success,failure_reason=s['failure'],failure_evidence=s.get('failure_evidence',s.get('failure_event')),
   observation=s,events=deepcopy(s['events']),completion_score=score,completion_budget=score,
   official_score=official,formal_score=official,calibrated_score=None,recoverable_penalty=penalty,mode=self.mode,
   elapsed_s=float(self.env.data.time)-self.start_time,sim_time=float(self.env.data.time),terminated=self.finished,termination_reason=self.reason,
   limit_mode='control_steps',max_control_steps=self.max_control_steps,completed_control_steps=self.captured_physics_steps//self.control_substeps,
   captured_physics_steps=self.captured_physics_steps,control_substeps=self.control_substeps)
 def tick(self,force=False):self.publish(force)
 def publish(self,force=False):
  now=time.monotonic()
  if not force and now<self.next_publish:return
  self.next_publish=now+.1
  if self.panel:self.panel.publish(self.snapshot())
 def finalize(self):
  folder=self.run/self.result_dir;folder.mkdir(parents=True,exist_ok=True);s=self.snapshot();(folder/(self.id+'.json')).write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n');return s
