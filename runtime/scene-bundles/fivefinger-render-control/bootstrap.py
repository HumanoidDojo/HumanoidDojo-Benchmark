import hashlib,json,subprocess,sys,os
from pathlib import Path
B=Path('/bundle');O=Path('/output')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def verify(root,manifest):
 rows=json.loads((root/manifest).read_text());expected={x['path']:x for x in rows}
 actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
 if actual!=set(expected)|{manifest}:raise ValueError('Missing or additional files in '+str(root))
 if any(p.is_symlink() for p in root.rglob('*')):raise ValueError('Symlink in sealed package')
 for path,row in expected.items():
  p=root/path
  if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('Checksum mismatch '+path)
 return len(rows)
try:
 if not sys.flags.isolated:raise ValueError('Python -I required')
 if any(Path(x).exists() for x in ['/home/wbc','/mnt/pfs','/gaozt-test1','/media/wbc']):raise ValueError('Source roots exposed')
 mounts=[x.split() for x in Path('/proc/self/mountinfo').read_text().splitlines()]
 for name in ['/','/bundle','/scenes']+(['/states'] if Path('/states').exists() else [])+(['/opt/isaac'] if Path('/opt/isaac').exists() else []):
  if not any(x[4]==name and 'ro' in x[5].split(',') for x in mounts):raise ValueError('Read-only mount required '+name)
 counts=dict(bundle=verify(B,'files.json'),scenes=verify(Path('/scenes'),'manifests/files.json'))
 if Path('/opt/isaac').exists():counts['isaac_environment']=verify(Path('/opt/isaac'),'files.json')
 for p in ['/tmp/home','/tmp/run','/tmp/cache','/tmp/config']:Path(p).mkdir(exist_ok=True)
 mode=json.loads((O/'request.json').read_text())['mode']
 if mode=='control':
  for task in ['S01','S02','S03','S04']:subprocess.run([sys.executable,'-I','-B','/bundle/python/check_control.py',task],check=True)
  result=dict(status='passed',tasks=[json.loads((O/task/'result.json').read_text()) for task in ['S01','S02','S03','S04']])
 elif mode=='assets':
  for script in ['check_assets.py','check_visual_alignment.py']:subprocess.run([sys.executable,'-I','-B','/bundle/python/'+script],check=True)
  result=dict(status='passed',usd=json.loads((O/'usd-dependencies.json').read_text()),alignment=json.loads((O/'visual-alignment.json').read_text()))
 else:
  subprocess.run([sys.executable,'-I','-B','/bundle/python/check_isaac.py'],check=True)
  result=json.loads((O/'isaac-results.json').read_text())
 result.update(project='HumanoidDojo',mode=mode,checksummed_files=counts,package_manifest_sha256=sha(B/'files.json'),scene_manifest_sha256=sha(Path('/scenes/manifests/files.json')),isolation=dict(network='none',root_readonly=True,input_readonly=True,source_roots_visible=False))
 (O/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
except BaseException as exc:
 (O/'verification.json').write_text(json.dumps(dict(status='error',error=str(exc)),ensure_ascii=False));raise
