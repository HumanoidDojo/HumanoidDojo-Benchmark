"""Versioned public/runtime ID boundary; never rename object names or free text."""
import copy,json
from pathlib import Path
class TaskRegistry:
 def __init__(self,root=None):
  self.root=Path(root) if root else Path(__file__).resolve().parents[1]
  self.mapping=json.loads((self.root/'manifests/task-numbering.json').read_text())
  self.public_version=self.mapping['public_version'];self.runtime_version=self.mapping['runtime_version']
  self.tasks={t['task_id']:t for t in json.loads((self.root/'public/tasks.json').read_text())['tasks']}
  self.scenes={t['task_id']:t for t in json.loads((self.root/'public/scenes.json').read_text())['tasks']}
 def version(self,v):
  if v not in (self.public_version,self.runtime_version):raise ValueError('numbering_version must explicitly identify public or frozen runtime namespace')
  return v
 def public_id(self,task_id,version):
  self.version(version)
  if not isinstance(task_id,str):raise ValueError('task_id must be a string')
  if version==self.runtime_version:
   if task_id not in self.mapping['runtime_to_public']:raise ValueError('unknown runtime task '+task_id)
   return self.mapping['runtime_to_public'][task_id]
  if task_id not in self.tasks:raise ValueError('unknown public task '+task_id)
  return task_id
 def resolve(self,task_id,version):return copy.deepcopy(self.tasks[self.public_id(task_id,version)])
 def scene(self,task_id,version,trial_indices=None):
  p=self.public_id(task_id,version);s=copy.deepcopy(self.scenes[p])
  indices=list(range(20)) if trial_indices is None else trial_indices
  if not isinstance(indices,list) or not indices or any(type(i) is not int or i not in range(20) for i in indices) or len(indices)!=len(set(indices)):raise ValueError('trial_indices must be unique integers 0..19')
  s['initial_states']=[s['initial_states'][i] for i in indices];return s
 def to_runtime_episode(self,row):
  if not isinstance(row,dict):raise ValueError('episode must be an object')
  v=self.version(row.get('numbering_version'));t=self.resolve(row.get('task_id'),v);out=copy.deepcopy(row)
  if not isinstance(out.get('episode_id'),str) or not out['episode_id']:raise ValueError('episode_id required')
  if not isinstance(out.get('observations'),list):raise ValueError('observations list required')
  allowed={p['phase_id'] if v==self.public_version else p['runtime_phase_id']:p['runtime_phase_id'] for p in t['phases']}
  for obs in out['observations']:
   if not isinstance(obs,dict):raise ValueError('observation must be an object')
   for key in ('phases','phase_quality'):
    if key not in obs:continue
    if not isinstance(obs[key],dict) or set(obs[key])-set(allowed):raise ValueError('unknown or cross-task phase in '+key)
    obs[key]={allowed[k]:value for k,value in obs[key].items()}
  # Evidence, body names, barcodes, event payloads and prompts remain in runtime semantics.
  out['task_id']=t['runtime_task_id'];out['numbering_version']=self.runtime_version;return out
 def public_result(self,episode_id,snapshot):
  t=self.resolve(snapshot['task_id'],self.runtime_version);phase_ids={p['runtime_phase_id']:p['phase_id'] for p in t['phases']}
  keys=('status','status_text','valid','execution_valid','success','lifecycle','official_score','process_score','known_process_score','completed_score','estimated_process_score','progress','progress_percent','terminal','constraints_ok','terminated','elapsed_s','finish_reason','scoring_version')
  public={k:copy.deepcopy(snapshot[k]) for k in keys if k in snapshot}
  public.update(task_id=t['task_id'],task_name=t['name'],difficulty=t['difficulty'],scene=t['scene'],numbering_version=self.public_version)
  public['phases']=[{'id':phase_ids[p['id']],**{k:copy.deepcopy(p[k]) for k in ('name','budget','complete','score','estimated_score','completed_sim_time') if k in p}} for p in snapshot['phases']]
  return {'episode_id':episode_id,'numbering_version':self.public_version,'task_id':t['task_id'],'scoring_version':snapshot.get('scoring_version'),'snapshot':public,'runtime_evidence':{'numbering_version':self.runtime_version,'task_id':snapshot['task_id'],'snapshot':copy.deepcopy(snapshot)}}
 def dataset_record(self,row):
  if not isinstance(row,dict):raise ValueError('dataset record must be an object')
  v=self.version(row.get('numbering_version'));t=self.resolve(row.get('task_id'),v)
  if not isinstance(row.get('episode_id'),str) or not row['episode_id']:raise ValueError('episode_id required')
  if row.get('split') not in ('train','val','test','unassigned'):raise ValueError('explicit split required; use unassigned if not defined')
  out=copy.deepcopy(row)
  if v==self.public_version:
   if out.get('runtime_task_id',t['runtime_task_id'])!=t['runtime_task_id']:raise ValueError('conflicting runtime_task_id')
   return out
  if 'source_numbering_metadata' in out:raise ValueError('ambiguous previously migrated record')
  out['source_numbering_metadata']={k:copy.deepcopy(row[k]) for k in ('task_id','numbering_version','task_name','difficulty') if k in row}
  out.update(task_id=t['task_id'],numbering_version=self.public_version,runtime_task_id=t['runtime_task_id'],runtime_numbering_version=self.runtime_version,task_name=t['name'],difficulty=t['difficulty'])
  return out

def replay_runtime(row):
 from g1_task_scoring import TaskScorer
 scorer=TaskScorer(row['task_id'],mode='autonomous');scorer.start(row['start_sim_time'])
 for obs in row['observations']:scorer.update(obs)
 return scorer.finish(reason=row.get('finish_reason','user_stop'),invalid=row.get('invalid',False))
