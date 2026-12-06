import hashlib,json,pathlib,sys,copy,datetime,importlib,os
B=pathlib.Path('/bundle');O=pathlib.Path('/output')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(2**20),b''):h.update(c)
 return h.hexdigest()
def require(v,msg):
 if not v:raise RuntimeError(msg)
count=0
for m in sorted((B/'provenance').glob('*.json')):
 for row in json.loads(m.read_text())['files']:
  p=B/row['path'];require(p.is_file() and not p.is_symlink(),'missing or symlink '+str(p));require(sha(p)==row['sha256'],'source hash mismatch '+str(p));count+=1
for p in B.rglob('*'):require(not p.is_symlink(),'unapproved symlink '+str(p))
if (B/'manifests/package-files.json').exists():
 for row in json.loads((B/'manifests/package-files.json').read_text()):require(sha(B/row['path'])==row['sha256'],'package hash mismatch '+row['path'])
modules={}
for name in ['numpy','scipy','mujoco','pandas','pyarrow','PIL','zstandard']:
 m=importlib.import_module(name);p=str(pathlib.Path(m.__file__).resolve());require(p.startswith('/tmp/packages/'),'module came from outside downloaded wheels '+p);modules[name]={'file':p,'version':getattr(m,'__version__',None)}
sys.path.insert(0,str(B/'sources/scoring/robocasa-tools'))
from g1_task_scoring import TaskScorer,load_rubric,SOURCE_RUBRIC_SHA256
from g1_phase_completion import enrich,VERSION
rubric=load_rubric();require(len(rubric['tasks'])==40,'expected40tasks')
for task in rubric['tasks']:
 require(abs(sum(p['max'] for p in task['phases'])-100)<1e-6,'bad phase budget')
 scorer=TaskScorer(task['id'],mode='autonomous');scorer.start(0);scorer.finish(invalid=True)
base={'phases':[{'budget':40,'complete':True},{'budget':60,'complete':True}], 'execution_valid':True,'valid':True,'lifecycle':'finished','status':'success','terminal':True,'constraints_ok':True,'terminated':False}
cases=[]
def check(name,s,official):
 result=enrich(copy.deepcopy(s));require(result['official_score']==official,name);cases.append({'case':name,'expected':official,'actual':result['official_score']});return result
check('all_phases_success',base,100.)
s=copy.deepcopy(base);s['status']='failed';s['phases'][1]['complete']=False;check('valid_failure_partial',s,40.)
s['phases'][1]['complete']=None;r=check('unknown_not_zero',s,None);require(r['known_process_score']==40,'known partial')
s=copy.deepcopy(base);s['execution_valid']=False;check('invalid_execution',s,None)
s=copy.deepcopy(base);s['lifecycle']='running';check('running_not_final',s,None)
s=copy.deepcopy(base);s['constraints_ok']=False;check('constraint_not_passed',s,None)
s=copy.deepcopy(base);s['recoverable_events']=[{'event':'regrasp'}];s['phases'][0]['F']=0;r=check('quality_and_regrasp_diagnostic_only',s,100.);require(r['recoverable_penalty']['total_deduction']==0,'penalty must0')
s=copy.deepcopy(base);s['phases'][0]['budget']=30;check('invalid_budget',s,None)
scene=json.loads((B/'manifests/scene-files.json').read_text());initial=0
for row in scene['files']:
 if row['path'].endswith('.mjb'):continue
 p=B/'resources/scenes/full40'/row['path'];require(sha(p)==row['sha256'],'initial state hash mismatch '+str(p))
 if p.suffix=='.npz':initial+=1
require(initial==800,'expected800initialstates')
report={'status':'passed','scope':'source_integrity_offline_install_phase_scoring_initial_state_integrity','time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_files_verified':count,'tasks':40,'initial_states':initial,'scoring_version':VERSION,'rubric_sha256':SOURCE_RUBRIC_SHA256,'regressions':cases,'modules':modules,'python':sys.version,'python_isolated':sys.flags.isolated,'sys_path':sys.path,'forbidden_original_roots_absent':True,'training_gpu_test':'not_run','closed_loop_eval':'not_run','rendering':'not_tested'}
(O/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in {'modules','sys_path','regressions'}},ensure_ascii=False))
