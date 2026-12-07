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
 if set(p.name for p in Path('/sys/class/net').iterdir())!={'lo'}:raise ValueError('Network interface exposed')
 initial_manifest_sha256=sha(B/'files.json')
 counts=dict(bundle=verify(B,'files.json'),scenes=verify(Path('/scenes'),'files.json'))
 if Path('/opt/isaac').exists():counts['isaac_environment']=verify(Path('/opt/isaac'),'files.json')
 if sha(Path('/usr/share/nvidia/nvoptix.bin'))!=sha(B/'runtime/driver-data/nvoptix.bin'):raise ValueError('Image OptiX payload differs from package')
 for p in ['/tmp/home','/tmp/run','/tmp/cache','/tmp/config']:Path(p).mkdir(exist_ok=True)
 mode=json.loads((O/'request.json').read_text())['mode']
 request=json.loads((O/'request.json').read_text())
 if mode=='control':
  subprocess.run([sys.executable,'-I','-B','/bundle/python/run_control.py',*request['tasks']],check=True)
  result=json.loads((O/'control-results.json').read_text())
 elif mode=='assets':
  subprocess.run([sys.executable,'-I','-B','/bundle/python/check_assets.py'],check=True)
  result=json.loads((O/'assets-results.json').read_text())
 else:
  prior=json.loads(Path('/states/verification.json').read_text())
  if prior['status']!='passed' or prior['mode']!='control' or prior['package_manifest_sha256']!=sha(B/'files.json') or prior['scene_manifest_sha256']!=sha(Path('/scenes/files.json')):raise ValueError('Control receipt belongs to a different package/scene')
  subprocess.run([sys.executable,'-I','-B','/bundle/python/check_isaac.py'],check=True)
  result=json.loads((O/'isaac-results.json').read_text())
 if sha(B/'files.json')!=initial_manifest_sha256:raise ValueError('Manifest changed during acceptance')
 verify(B,'files.json')
 if mode=='isaac':
  log=(O/'container.log').read_text(errors='replace')+'\n'+(O/'kit.log').read_text(errors='replace')
  markers=['Unable to load denoiser weights','optixDenoiserCreate(m_optixCtx','RTX renderer creation failed']
  if any(marker in log for marker in markers):raise ValueError('Required rendering service failed; inspect log')
 result.update(project='HumanoidDojo',mode=mode,checksummed_files=counts,package_manifest_sha256=sha(B/'files.json'),scene_manifest_sha256=sha(Path('/scenes/files.json')),isolation=dict(network='none',root_readonly=True,input_readonly=True,source_roots_visible=False))
 (O/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
except BaseException as exc:
 (O/'verification.json').write_text(json.dumps(dict(status='error',error=str(exc)),ensure_ascii=False));raise
