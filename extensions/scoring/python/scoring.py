"""Explicit suite dispatch; vendor rules are unchanged. Use one suite per process."""
import hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
ALIASES={'S01':'ODEN','S02':'S02','S03':'S03','S04':'COFFEE'}
VERSION='s01-s04-stage-only-image-20261203'
_active=None

def activate(suite):
 global _active
 if suite not in ('full40','fivefinger','gripper'):raise ValueError('Unknown suite')
 if _active is not None and _active!=suite:raise ValueError('Use separate processes for different scoring suites')
 from sources import prepare_main,fivefinger_sources,gripper_sources
 folder=prepare_main() if suite=='full40' else gripper_sources() if suite=='gripper' else fivefinger_sources()
 if _active is None:
  for name,mod in list(sys.modules.items()):
   if name.startswith('g1_') and getattr(mod,'__file__',None) and not Path(mod.__file__).resolve().is_relative_to(folder):raise ValueError('Foreign scoring module already loaded: '+name)
  sys.path.insert(0,str(folder));_active=suite
 return folder

def create_live(task,model,data,output_dir,max_control_steps=9000):
 """Call start before control, capture_step after EVERY mj_step; never subsample."""
 activate('fivefinger')
 if task not in ALIASES:raise ValueError('Expected public S01..S04 task id')
 from g1_stage_runtime import StageRuntime
 specs={x['id']:x for x in json.loads((ROOT/'scene-tasks.json').read_text())['tasks']}
 return StageRuntime(SimpleNamespace(model=model,data=data,task=dict(id=ALIASES[task],instruction=specs[task]['prompt'])),output_dir,max_control_steps=max_control_steps)

def inspect_metadata(parent,task,trial,checkpoint):
 from hand_identity import normalize,integer
 if task not in ALIASES or integer(trial,'trial')>=20:raise ValueError('Unknown task/trial')
 parent=Path(parent);mp=parent/'trajectory/manifest.json';op=parent/'outcome.json';bp=parent/'outcome_binding.json'
 raw=[p.read_bytes() for p in (mp,op,bp)];m,o,b=map(json.loads,raw)
 if m.get('complete') is not True:raise ValueError('Unsealed archive')
 _,case,end,identity=normalize(m,o,b,weight=checkpoint,task=task,trial=trial,binding_sha256=hashlib.sha256(raw[2]).hexdigest())
 specs={x['id']:x for x in json.loads((ROOT/'scene-tasks.json').read_text())['tasks']};spec=specs[task];frozen=spec['cases'][integer(trial,'trial')]
 if case['sha256']!=frozen['initial_sha256'] or integer(case['seed'],'seed')!=frozen['seed']:raise ValueError('Archive initial state is not the frozen task/trial')
 if identity['source_model_sha256']!=spec['model_sha256']:raise ValueError('Archive source scene differs from the frozen scene')
 receipt=dict(suite='fivefinger',task_id=task,trial=integer(trial,'trial'),checkpoint=checkpoint,case_id=case['case_id'],scoring_version=VERSION,official_score=None,
  metadata_sha256=dict(zip(('manifest','outcome','binding'),[hashlib.sha256(x).hexdigest() for x in raw])),identity=identity,source_terminal_status=o['status'],end_scored_step=end)
 return m,receipt

def score_archive(parent,task,trial,checkpoint,output_dir):
 m,result=inspect_metadata(parent,task,trial,checkpoint)
 if m['schema']=='guobench-replay-frame-physics-v2':
  return dict(result,status='needs_full_rate',reason='Missing contiguous solved physics states; terminal outcome is not a stage score',validation_scope='metadata_and_frozen_initial_binding_only')
 if m['schema']!='guobench-lossless-physics-v1':raise ValueError('Unsupported archive schema')
 return replay_dense(Path(parent)/'trajectory',m,result,task,output_dir)

def replay_dense(path,m,result,task,output_dir):
 activate('fivefinger')
 import mujoco
 from dense_reader import sha,restored_frames
 path=Path(path);model_file=path/'model.mjb'
 if m.get('native_source_sha256')!=sha(ROOT/'native/physics_snapshot.cc'):raise ValueError('Native snapshot source/ABI differs from pinned reader')
 if sha(model_file)!=m['model_sha256']:raise ValueError('Runtime model checksum mismatch')
 model=mujoco.MjModel.from_binary_path(str(model_file));data=mujoco.MjData(model)
 if float(m['physics_timestep_s'])!=float(model.opt.timestep) or m['control_substeps']!=round(.02/model.opt.timestep):raise ValueError('Archive timing mismatch')
 stream=restored_frames(path,m,model,data);first=next(stream,None)
 if first is None or first['scored_step']!=0:return dict(result,status='needs_full_rate',reason='Missing scored-step zero')
 runtime=create_live(task,model,data,output_dir,int(m['identity']['max_control_steps']));runtime.start();previous=0
 for rec in stream:
  step=rec['scored_step']
  if step!=previous+1 or rec['global_step']!=first['global_step']+step:return dict(result,status='needs_full_rate',reason='Noncontiguous physics steps')
  if not runtime.finished:runtime.capture_step()
  previous=step
 if previous!=result['end_scored_step']:return dict(result,status='needs_full_rate',reason='Archive does not end at the bound terminal step')
 if not runtime.finished:runtime.finish('interrupted')
 snap=runtime.snapshot()
 return dict(result,status=snap['status'],reason=snap['termination_reason'],official_score=snap['official_score'],snapshot=snap,validation_scope='dense_archive_physics')

def score_full40(row):
 folder=activate('full40')
 from task_registry import TaskRegistry,replay_runtime
 registry=TaskRegistry(folder);runtime=registry.to_runtime_episode(row)
 from leaderboard import PROTOCOL, replay
 # Keep previously exported observer streams on their recorded semantics.
 if row.get('protocol') == PROTOCOL:
  return dict(suite='full40',protocol=PROTOCOL,**registry.public_result(row['episode_id'],replay(runtime)))
 return dict(suite='full40',**registry.public_result(row['episode_id'],replay_runtime(runtime)))

def create_main(task,numbering_version):
 """Return the unchanged live TaskScorer after explicit public/runtime mapping.

 Feed the same physical observer events as the installed Main runtime. Callers
 retain start/update/finish timing and can use main_registry().public_result()
 for the public result. This does not replace terminal-only OutcomeMonitor.
 """
 registry=main_registry()
 from g1_task_scoring import TaskScorer
 return TaskScorer(registry.resolve(task,numbering_version)['runtime_task_id'],mode='autonomous')

def main_registry():
 folder=activate('full40')
 from task_registry import TaskRegistry
 return TaskRegistry(folder)

def score_gripper(row):
 """Replay original physical observer events with the original archive finalizer.

 The gripper archive protocol explicitly refreshes the final observed phase
 flags; generic Main replay_runtime is not a substitute. This keeps its own
 rubric revision and never rewrites the archive's terminal-only outcome.
 """
 import ast,importlib.util
 activate('gripper')
 from sources import prepare_main
 from g1_task_scoring import TaskScorer,_refresh
 mapping_root=prepare_main()
 spec=importlib.util.spec_from_file_location('gripper_task_registry',mapping_root/'task_registry.py')
 mapping=importlib.util.module_from_spec(spec);spec.loader.exec_module(mapping)
 registry=mapping.TaskRegistry(mapping_root)
 binding=json.loads((ROOT/'gripper-protocol.json').read_text())
 pins=json.loads((ROOT/'vendor/gripper/scorer-pins.json').read_text())
 if row.get('protocol')!=binding['protocol']:raise ValueError('Explicit original gripper protocol is required')
 if row.get('observer_source_sha256')!=pins['robocasa-tools/g1_scoring_observer.py']:
  raise ValueError('Gripper evidence must identify the original physical observer source')
 runtime=registry.to_runtime_episode(row)
 if runtime['task_id'] not in binding['tasks']:raise ValueError('Task is outside the original four-task gripper protocol')
 observations=runtime['observations']
 if not observations:raise ValueError('Gripper observer evidence is empty')
 reason=runtime.get('finish_reason')
 if reason not in ('completed','timeout','archive_end'):raise ValueError('Expected the original gripper archive finish reason')
 tree=ast.parse((ROOT/'vendor/gripper/replay_batch.py').read_text())
 function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='stage_snapshot')
 namespace={'_refresh':_refresh}
 exec(compile(ast.Module(body=[function],type_ignores=[]),'original_gripper_archive_finalizer','exec'),namespace)
 finish=namespace['stage_snapshot']
 scorer=TaskScorer(runtime['task_id'],mode='autonomous');scorer.start(runtime['start_sim_time'])
 fatal=None;previous=-1
 for observed in observations:
  step=observed.get('scored_step')
  if type(step) is not int or step<=previous:raise ValueError('Gripper scored_step values must be strictly increasing nonnegative integers')
  previous=step
  if fatal is None:
   state=scorer.update(observed)
   if state.get('execution_valid') is False or state.get('terminated'):
    fatal=finish(None,scorer,observed,step,'system_error' if state.get('execution_valid') is False else 'terminated')
 result=fatal if fatal is not None else finish(None,scorer,observations[-1],previous,reason)
 return dict(suite='tac',variant='gripper',protocol=binding['protocol'],
             episode_id=row['episode_id'],task_id=registry.public_id(row['task_id'],row['numbering_version']),
             runtime_task_id=runtime['task_id'],numbering_version=registry.public_version,
             scoring_version=binding['original_scoring_version'],
             rubric_sha256=pins['robocasa-tools/configs/g1_task_scoring_rubric_20261203_industry_contact_settle.json'],
             result=result,terminal_outcome_is_separate=True)
