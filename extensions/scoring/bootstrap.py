import hashlib,json,os,subprocess,sys
from pathlib import Path
B=Path('/bundle');O=Path('/output')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
try:
 if not sys.flags.isolated:raise RuntimeError('Python isolation required')
 if any(Path(x).exists() for x in ['/gaozt-test1','/mnt/pfs','/home/wbc','/media/wbc']):raise RuntimeError('Host/source paths exposed')
 mountinfo=[x.split() for x in Path('/proc/self/mountinfo').read_text().splitlines()]
 for name in ['/','/bundle','/input']+(['/scenes'] if Path('/scenes').exists() else []):
  if not any(x[4]==name and 'ro' in x[5].split(',') for x in mountinfo):raise RuntimeError('Read-only mount missing: '+name)
 entries=json.loads((B/'files.json').read_text());actual={str(x.relative_to(B)) for x in B.rglob('*') if x.is_file()}
 if actual!={e['path'] for e in entries}|{'files.json'}:raise RuntimeError('Unexpected or missing package files')
 if any(p.is_symlink() for p in B.rglob('*')):raise RuntimeError('Package contains symlink')
 for e in entries:
  p=B/e['path']
  if p.stat().st_size!=e['bytes'] or sha(p)!=e['sha256']:raise RuntimeError('Package checksum failed: '+e['path'])
 subprocess.run([sys.executable,'-I','-B','-m','pip','install','--no-index','--no-compile','--disable-pip-version-check','--require-hashes','--find-links',str(B/'runtime/wheels'),'--target','/tmp/packages','-r',str(B/'runtime/requirements.lock')],check=True)
 sys.path[:0]=['/tmp/packages',str(B/'python')]
 request=json.loads((O/'request.json').read_text())
 if request['suite']=='verify':
  import verify_scoring
  result=verify_scoring.run()
 else:
  import scoring
  if request['suite']=='full40':
   rows=[];seen=set()
   for line in (Path('/input')/'observations.jsonl').read_text().splitlines():
    if not line.strip():continue
    row=json.loads(line)
    if row['episode_id'] in seen:raise ValueError('Duplicate episode ID')
    seen.add(row['episode_id']);rows.append(scoring.score_full40(row))
   (O/'scores.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in rows));result=dict(status='completed',episodes=len(rows))
  else:
   result=scoring.score_archive('/input',request['task'],request['trial'],request['checkpoint'],O)
   (O/'score.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
 result['package_manifest_sha256']=sha(B/'files.json');result['isolation']=dict(network='none',root_readonly=True,input_readonly=True,source_paths_visible=False,python_isolated=True)
 (O/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
except BaseException as exc:
 (O/'verification.json').write_text(json.dumps(dict(status='error',error=str(exc)),ensure_ascii=False));raise
