"""Cross-check the independent atlas mapping, all public bindings, and original scorer equivalence."""
import json,pathlib,copy,sys,hashlib,datetime,collections
from task_registry import TaskRegistry,replay_runtime
B=pathlib.Path('/bundle');O=pathlib.Path('/output');sys.path.insert(0,str(B/'sources/scoring/robocasa-tools'));r=TaskRegistry()
def check(ok,msg):
 if not ok:raise AssertionError(msg)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(2**20),b''):h.update(c)
 return h.hexdigest()
def reject(fn):
 try:fn()
 except (ValueError,KeyError,TypeError):return
 raise AssertionError('ambiguous or invalid input was accepted')
atlas=json.loads((B/'evidence/atlas-20261128/编号映射.json').read_text());mp=atlas['oldToNew']
check(mp==r.mapping['runtime_to_public'],'mapping differs from atlas')
check(len(mp)==40 and len(set(mp.values()))==40,'mapping not bijective')
check(len(r.mapping['runtime_phase_to_public'])==129 and len(set(r.mapping['runtime_phase_to_public'].values()))==129,'phase mapping not bijective')
original=json.loads((B/r.mapping['runtime_rubric']).read_text());original={t['id']:t for t in original['tasks']}
check(sha(B/r.mapping['runtime_rubric'])==r.mapping['runtime_rubric_sha256'],'rubric pin')
check(sha(B/'sources/scenes/assets-manifest.json')==r.mapping['runtime_assets_manifest_sha256'],'asset manifest pin')
check(sha(B/r.mapping['source_mapping'])==r.mapping['source_mapping_sha256'],'atlas pin')
previous=json.loads((B/'evidence/previous-seal.json').read_text());unchanged=0
export=json.loads((B/'manifests/public-export.json').read_text());edits={x['path']:x for x in export['changes']}
export_checked=0
for f in previous['manifest']:
 if f['path'].startswith(('sources/','resources/','runtime/','recipes/')):
  change=edits.get(f['path'])
  if change:
   check(change['original_sha256']==f['sha256'],'export baseline mismatch')
   check(not f['path'].startswith(('resources/','runtime/','recipes/','sources/scenes/','sources/scoring/')),'protected payload changed')
   if change['action']=='removed':check(not (B/f['path']).exists(),'excluded file present')
   else:check(sha(B/f['path'])==change['sha256'],'export hash mismatch')
   export_checked+=1
  else:
   check(sha(B/f['path'])==f['sha256'],'source/physics/install payload changed '+f['path']);unchanged+=1
physical=json.loads((B/'sources/scenes/assets-manifest.json').read_text())['tasks'];scene_file_rows={x['path']:x for x in json.loads((B/'manifests/scene-files.json').read_text())['files']}
counts=collections.Counter();cases=[];data_rows=[];scene_requests=[]
for old,new in sorted(mp.items()):
 t=r.resolve(new,r.public_version);check(t['runtime_task_id']==old,'task route mismatch');check(r.public_id(old,r.runtime_version)==new,'reverse route mismatch');counts[t['difficulty']]+=1
 atlas_row=next(x for x in atlas['tasks'] if x['new']==new)
 check(t['name']==atlas_row['name'] and t['difficulty']==atlas_row['difficulty'],'public label mismatch')
 check([p['budget'] for p in t['phases']]==[p['max'] for p in original[old]['phases']],'budget changed')
 s=r.scene(new,r.public_version);check(s['model']['member']=='full40/'+old+'/model.mjb','wrong model member');check(s['model']['sha256']==physical[old]['model_sha256'],'wrong model hash');check(len(s['initial_states'])==20,'wrong trial count')
 for idx,c in enumerate(s['initial_states']):
  check(c['source_case_id']==physical[old]['cases'][idx]['case_id'] and c['episode_seed']==physical[old]['cases'][idx]['episode_seed'],'initial identity changed')
  initial=json.loads((B/c['metadata_path']).read_text());check(initial['task']==old and initial['episode_seed']==c['episode_seed'] and initial['master_seed']==c['master_seed'],'initial metadata mismatch')
  check(sha(B/c['path'])==c['sha256'] and sha(B/c['metadata_path'])==c['metadata_sha256'],'initial payload mismatch')
  check(c['sha256']==scene_file_rows[f'{old}/initial-{idx:02d}.npz']['sha256'],'original initial hash mismatch')
 # Numeric task_index, splits, data file path, prompt and sentinel object IDs must survive.
 for split in ('train','val','test'):
  row={'numbering_version':r.runtime_version,'task_id':old,'episode_id':old+'/'+split+'/fixed-id','split':split,'task_index':17,'files':[{'path':'original/'+old+'/episode.parquet','sha256':'0'*64}],'prompt':'Original prompt R08 is not an ID field','object_name':'R01'}
  mapped=r.dataset_record(row);check(mapped['task_id']==new,'data label mismatch')
  for k in ('episode_id','split','task_index','files','prompt','object_name'):check(mapped[k]==row[k],'data payload or split changed')
  check(r.dataset_record(mapped)==mapped,'data mapping not idempotent');data_rows.append(mapped)
 phase_ids=[p['id'] for p in original[old]['phases']]
 for scenario in ('success','partial_failure','zero_failure','unknown','invalid','completion_latches'):
  complete={p:{'complete':True,'evidence':{'object_name':'R08','task_string':'H07'}} for p in phase_ids}
  obs={'sim_time':1.,'valid':True,'phases':complete,'terminal':True,'constraints_ok':True}
  if scenario=='partial_failure':
   for i,p in enumerate(phase_ids):obs['phases'][p]['complete']=(i==0)
   obs.update(terminal=False,constraints_ok=False)
  if scenario=='zero_failure':
   for p in phase_ids:obs['phases'][p]['complete']=False
   obs.update(terminal=False,constraints_ok=False)
  if scenario=='unknown':obs.update(phases={},terminal=False)
  if scenario=='invalid':obs['valid']=False
  observations=[obs]
  if scenario=='completion_latches':
   for i,p in enumerate(phase_ids):obs['phases'][p]['complete']=(i==0)
   obs['terminal']=False;second=copy.deepcopy(obs);second['sim_time']=2.;second['constraints_ok']=False
   for p in phase_ids:second['phases'][p]['complete']=False
   observations.append(second)
  raw={'episode_id':new+'/'+scenario,'task_id':old,'numbering_version':r.runtime_version,'start_sim_time':0.,'observations':observations,'invalid':scenario=='invalid'}
  public=copy.deepcopy(raw);public.update(task_id=new,numbering_version=r.public_version)
  for observation in public['observations']:observation['phases']={r.mapping['runtime_phase_to_public'][p]:v for p,v in observation['phases'].items()}
  translated=r.to_runtime_episode(public);check(translated==raw,'input mapping changed non-ID semantics')
  direct=replay_runtime(raw);through=replay_runtime(translated);check(direct==through,'scorer snapshot differs after numbering mapping')
  result=r.public_result(raw['episode_id'],through)
  for key in ('official_score','process_score','known_process_score','status','valid','execution_valid','success'):check(result['snapshot'][key]==direct[key],'public result changed '+key)
  check(result['runtime_evidence']['snapshot']==direct,'runtime evidence changed')
  check([p['id'] for p in result['snapshot']['phases']]==[p['phase_id'] for p in t['phases']],'output phase IDs incorrect')
  check(result['snapshot']['task_id']==new and result['snapshot']['task_name']==t['name'],'output label wrong')
  if scenario=='success':check(abs(direct['official_score']-100)<1e-6,'success not100')
  if scenario=='zero_failure':check(direct['official_score']==0,'zero failure not0')
  if scenario in ('unknown','invalid'):check(direct['official_score'] is None,'unknown/invalid must stay null')
  cases.append({'task_id':new,'runtime_task_id':old,'scenario':scenario,'official_score':direct['official_score'],'equal':True})
 # Wrong namespace and wrong-task phases must fail even when the same ID exists elsewhere.
 reject(lambda:r.to_runtime_episode({**raw,'numbering_version':None}))
 reject(lambda:r.to_runtime_episode({**public,'observations':[{'phases':{'ZZ-01':{'complete':True}}}]}))
reject(lambda:r.resolve('R01','unknown-version'));reject(lambda:r.resolve('R11',r.public_version));reject(lambda:r.scene('R01',r.public_version,[True]));reject(lambda:r.scene('R01',r.public_version,[0,0]))
for row in json.loads((B/'public/data-catalog.json').read_text())['tasks']:
 audit=json.loads((B/row['source_audit']).read_text())['summary'];check(row['observed_counts_original']==audit['per_task'][row['runtime_task_id']],'audit counts changed');check(mp[row['runtime_task_id']]==row['task_id'],'audit mapping wrong')
for p in (B/'public/recipes').glob('*.json'):
 recipe=json.loads(p.read_text());check(sha(B/recipe['source_recipe'])==recipe['source_recipe_sha256'],'recipe changed')
 for group in recipe['groups'].values():check([mp[t] for t in group['runtime_task_order']]==group['public_task_order'],'recipe order changed')
check(dict(counts)=={'低':9,'中':23,'高':7,'困难':1},'difficulty summary')
report={'status':'passed','numbering_version':r.public_version,'runtime_numbering_version':r.runtime_version,'tasks':40,'changed_tasks':25,'phases':129,'initial_states':800,'prior_seal_payload_files_unchanged':unchanged,'public_export_changes_checked':export_checked,'scoring_comparisons':len(cases),'dataset_mapping_checks':len(data_rows),'negative_input_checks':84,'difficulty_counts':dict(counts),'cases':cases,'scope':'synthetic observer replay equality, real frozen resource identity, archived data metadata; not policy rollouts or training'}
(O/'numbering-verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print('NUMBERING_PASSED',len(cases),'score comparisons;',len(data_rows),'dataset records')
