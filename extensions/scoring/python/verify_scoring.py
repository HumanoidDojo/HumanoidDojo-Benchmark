"""Acceptance checks; all simulated trajectories here are labelled synthetic."""
import copy,hashlib,itertools,json,subprocess,sys
from pathlib import Path
B=Path('/bundle');O=Path('/output')
SCENES=Path('/scenes');SCRATCH=Path('/tmp')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def reject(fn):
 try:fn()
 except (ValueError,KeyError,TypeError):return
 raise AssertionError('Invalid input accepted')
def metadata():
 import scoring
 rows=[]
 for p in sorted(Path('/input').glob('*/S*/*/outcome.json')):
  parent=p.parent;task=p.parents[1].name;trial=parent.name;checkpoint=p.parents[2].name
  r=scoring.score_archive(parent,task,trial,checkpoint,O)
  assert r['status']=='needs_full_rate' and r['official_score'] is None
  rows.append(r)
 assert len(rows)==320
 assert len({r['case_id'] for r in rows})==80
 first=next(Path('/input').glob('*/S01/*/outcome.json')).parent
 from hand_identity import normalize,binding_digest
 m=json.loads((first/'trajectory/manifest.json').read_text());o=json.loads((first/'outcome.json').read_text());b=json.loads((first/'outcome_binding.json').read_text())
 mutations=[]
 for label,edit in [
  ('conflicting_task',lambda a,c,d:a['identity'].update(task='S04')),
  ('wrong_checkpoint',lambda a,c,d:c.update(checkpoint='wrong')),
  ('float_trial',lambda a,c,d:a['identity'].update(trial=1.0)),
  ('float_seed',lambda a,c,d:a['identity'].update(seed=1.0)),
  ('smoke_as_formal',lambda a,c,d:c.update(smoke_test=True)),
  ('initial_mismatch',lambda a,c,d:a['case'].update(sha256='0'*64)),
  ('model_mismatch',lambda a,c,d:a.update(model_sha256='0'*64)),
  ('inconsistent_end',lambda a,c,d:c.update(physics_step=0)),
  ('unknown_binding',lambda a,c,d:d.update(native_schema='unknown')),
  ('empty_case_id',lambda a,c,d:a['case'].update(case_id=''))]:
  a,c,d=map(copy.deepcopy,(m,o,b));edit(a,c,d)
  reject(lambda:normalize(a,c,d,weight=first.parents[1].name,task='S01',trial=first.name,binding_sha256='0'*64));mutations.append(label)
 (O/'metadata-results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
 return dict(records=len(rows),frozen_cases=80,needs_full_rate=320,negative_checks=mutations,real_stage_score_validation='pending_full_rate_trajectories')
def physical(task):
 import numpy as np,mujoco
 sys.path.insert(0,str(SCENES/'python'))
 import fivefinger,scoring
 from dense_reader import NativeSnapshot,frames,HEADER
 # Exact scene hashes are checked independently of earlier validation receipts.
 spec=next(x for x in json.loads((B/'scene-tasks.json').read_text())['tasks'] if x['id']==task)
 assert sha(SCENES/spec['model'])==spec['model_sha256']
 assert sha(SCENES/spec['cases'][0]['initial'])==spec['cases'][0]['initial_sha256']
 model=fivefinger.load_model(task);data=mujoco.MjData(model);fivefinger.restore(model,data,task,0)
 runtime=scoring.create_live(task,model,data,O,max_control_steps=2)
 from g1_stage_runtime import StageRuntime,RUBRIC
 from types import SimpleNamespace
 direct=StageRuntime(SimpleNamespace(model=model,data=data,task=dict(id=scoring.ALIASES[task],instruction=spec['prompt'])),O,max_control_steps=2)
 runtime.start();direct.start();native=NativeSnapshot();restored=mujoco.MjData(model)
 force_error=0.;maxdiff=0.;steps=runtime.control_substeps*2
 dense_result=None
 if task=='S01':
  import zstandard
  dense=SCRATCH/'full-dense';dense.mkdir();chunk=dense/'physics.bin';stream=chunk.open('wb');stream.write(b'GBPHYS1\0')
  (dense/'model.mjb').symlink_to(SCENES/spec['model'])
  with np.load(SCENES/spec['cases'][0]['initial'],allow_pickle=False) as initial:
   fields=[(k,getattr(model,k[6:])) for k in initial.files if k.startswith('model.')]
  schema=[dict(name=k,dtype=a.dtype.str,shape=list(a.shape),bytes=a.nbytes) for k,a in fields]
  compressor=zstandard.ZstdCompressor(level=1)
  def record(i):
   value=b''.join(a.tobytes() for _,a in fields)+native.pack(model,data);blob=compressor.compress(value)
   stream.write(HEADER.pack(0 if i==0 else 1,0,1,i,i,len(value),len(blob)));stream.write(blob)
  record(0)
 for step in range(steps):
  mujoco.mj_step(model,data);runtime.capture_step();direct.capture_step()
  if task=='S01':record(step+1)
  if step in (0,steps-1):
   raw=native.pack(model,data);native.restore(model,restored,raw)
   for key in ['qpos','qvel','xpos','geom_xpos','cvel','efc_force']:
    maxdiff=max(maxdiff,float(np.max(np.abs(getattr(data,key)-getattr(restored,key)),initial=0)))
   assert data.ncon==restored.ncon
   for i in range(data.ncon):
    a=np.zeros(6);b=np.zeros(6);mujoco.mj_contactForce(model,data,i,a);mujoco.mj_contactForce(model,restored,i,b)
    force_error=max(force_error,float(np.max(np.abs(a-b))))
   assert maxdiff==force_error==0
 a,b=runtime.snapshot(),direct.snapshot()
 for k in ['official_score','status','phases','termination_reason','config_sha256','captured_physics_steps']:assert a[k]==b[k],k
 assert a['task_id']==task and a['captured_physics_steps']>0
 assert a['status'] in ('failed','success','unmeasurable','record_review')
 if task=='S01':
  stream.close()
  dense_manifest=dict(schema='guobench-lossless-physics-v1',model_sha256=spec['model_sha256'],native_source_sha256=sha(B/'native/physics_snapshot.cc'),
   state_schema=schema,phases=dict(scored=1),kinds=dict(initial=0,physics=1,inference_state=3),frames=steps+1,identity=dict(max_control_steps=2),
   physics_timestep_s=float(model.opt.timestep),control_substeps=runtime.control_substeps,chunks=[dict(path=chunk.name,bytes=chunk.stat().st_size,sha256=sha(chunk),frames=steps+1)])
  receipt=dict(end_scored_step=steps,official_score=None)
  replay=scoring.replay_dense(dense,dense_manifest,receipt,task,O)
  for key in ['official_score','status','phases','termination_reason','config_sha256','captured_physics_steps']:assert replay['snapshot'][key]==a[key],key
  incomplete=scoring.replay_dense(dense,dense_manifest,dict(receipt,end_scored_step=steps+1),task,O);assert incomplete['status']=='needs_full_rate' and incomplete['official_score'] is None
  dense_result=dict(synthetic=True,frames=steps+1,live_vs_dense_replay_equal=True,uncovered_end_rejected=True,score=replay['official_score'])
 bad=scoring.create_live(task,model,data,O,max_control_steps=2);bad.start();data.time+=model.opt.timestep*2;bad.capture_step();assert bad.snapshot()['official_score'] is None and bad.snapshot()['status']=='invalid'
 from g1_phase_completion import aggregate
 budgets=[x['budget'] for x in RUBRIC['tasks'][scoring.ALIASES[task]]['stages']]
 for bits in itertools.product([False,True],repeat=3):
  s=aggregate(dict(phases=[dict(id=str(i),budget=v,complete=c) for i,(v,c) in enumerate(zip(budgets,bits))]))
  assert abs(s['process_score']-sum(v for v,c in zip(budgets,bits) if c))<1e-10
 unknown=aggregate(dict(phases=[dict(id=str(i),budget=v,complete=None) for i,v in enumerate(budgets)]));assert unknown['process_score'] is None
 # Native reader exercised on a small synthetic stream; no rollout accuracy claim.
 import zstandard
 folder=SCRATCH/('dense-'+task);folder.mkdir();raw=native.pack(model,data);blob=zstandard.ZstdCompressor().compress(raw)
 file=folder/'physics.bin';file.write_bytes(b'GBPHYS1\0'+HEADER.pack(1,0,1,1,1,len(raw),len(blob))+blob)
 manifest=dict(chunks=[dict(path=file.name,bytes=file.stat().st_size,sha256=sha(file),frames=1)],frames=1)
 rec=list(frames(folder,manifest));assert rec[0]['state']==raw
 broken=copy.deepcopy(manifest);broken['chunks'][0]['sha256']='0'*64;reject(lambda:list(frames(folder,broken)))
 broken=copy.deepcopy(manifest);broken['frames']=2;reject(lambda:list(frames(folder,broken)))
 return dict(task=task,synthetic_physics_steps=steps,dense_pipeline=dense_result,direct_vs_wrapper_equal=True,native_state_max_error=maxdiff,contact_force_max_error=force_error,
  smoke_status=a['status'],smoke_score=a['official_score'],aggregation_patterns=8,unknown_score_is_null=True,invalid_interval_rejected=True,reader_checks=3,formal_policy_rollout=False)
def full40():
 import scoring
 folder=scoring.activate('full40')
 from task_registry import TaskRegistry,replay_runtime
 r=TaskRegistry(folder);rows=[]
 for task,t in sorted(r.tasks.items()):
  for scenario in ['success','partial','zero','unknown','invalid','latched']:
   phases={p['phase_id']:dict(complete=True) for p in t['phases']}
   obs=dict(sim_time=1.,valid=True,phases=phases,terminal=True,constraints_ok=True)
   if scenario in ('partial','zero','latched'):
    for i,v in enumerate(phases.values()):v['complete']=(i==0 and scenario!='zero')
    obs.update(terminal=False,constraints_ok=False)
   if scenario=='unknown':obs.update(phases={},terminal=False)
   if scenario=='invalid':obs['valid']=False
   observations=[obs]
   if scenario=='latched':
    second=copy.deepcopy(obs);second['sim_time']=2.
    for v in second['phases'].values():v['complete']=False
    observations.append(second)
   row=dict(episode_id=task+'/'+scenario,task_id=task,numbering_version=r.public_version,start_sim_time=0.,observations=observations,invalid=scenario=='invalid')
   direct=replay_runtime(r.to_runtime_episode(row));result=scoring.score_full40(row)
   assert result['runtime_evidence']['snapshot']==direct
   if scenario=='success':assert abs(result['snapshot']['official_score']-100)<1e-6
   if scenario=='zero':assert result['snapshot']['official_score']==0
   if scenario in ('unknown','invalid'):assert result['snapshot']['official_score'] is None
   rows.append(dict(task=task,scenario=scenario,equal=True))
 reject(lambda:scoring.activate('fivefinger'))
 assert len(rows)==240
 return dict(tasks=40,phase_count=sum(len(t['phases']) for t in r.tasks.values()),synthetic_comparisons=240,suite_mixing_rejected=True)
def run():
 results={}
 for mode in ['metadata','full40','S01','S02','S03','S04']:
  subprocess.run([sys.executable,'-I','-B',str(B/'python/verify_scoring.py'),mode],check=True)
  results[mode]=json.loads((O/(mode+'.json')).read_text())
 return dict(status='passed',checks=results,real_policy_dense_replay='not_available',scope='portable interface and synthetic physics acceptance; compact real metadata admission')
if __name__=='__main__':
 sys.path[:0]=['/tmp/packages',str(B/'python')]
 mode=sys.argv[1];result=metadata() if mode=='metadata' else full40() if mode=='full40' else physical(mode)
 (O/(mode+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2));print(mode,'passed',flush=True)
