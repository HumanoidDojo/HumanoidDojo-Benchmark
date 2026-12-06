"""Only executed inside the pinned, offline container by isolated.sh."""
import hashlib,json,pathlib,subprocess,sys,runpy,os
B=pathlib.Path('/bundle')
mode=sys.argv[1] if len(sys.argv)>1 else 'verify'
if mode not in {'verify','verify-scenes','verify-numbering','score','data','scene'}:raise SystemExit('unknown command')
report=pathlib.Path('/output')/({'verify':'verification.json','verify-scenes':'scene-verification.json','score':'scoring-run.json','verify-numbering':'numbering-verification.json','data':'data-run.json','scene':'scene-run.json'}[mode])
report.write_text(json.dumps({'status':'running','mode':mode})+'\n')
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(2**20),b''):h.update(c)
 return h.hexdigest()
try:
 if not sys.flags.isolated or not sys.flags.no_user_site:raise RuntimeError('Python isolation required')
 if any(pathlib.Path(x).exists() for x in ['/gaozt-test1','/mnt/pfs','/home/wbc']):raise RuntimeError('original machine roots visible')
 sealed=json.loads((B/'manifests/package-files.json').read_text())
 actual={str(p.relative_to(B)) for p in B.rglob('*') if p.is_file()}
 if actual!={x['path'] for x in sealed}|{'manifests/package-files.json'}:raise RuntimeError('package contains unsealed or missing files')
 if any(p.is_symlink() for p in B.rglob('*')):raise RuntimeError('package contains symlinks')
 for manifest in ['manifests/wheels.json','manifests/package-files.json']:
  for row in json.loads((B/manifest).read_text()):
   p=B/row['path']
   if not p.resolve().is_relative_to(B) or p.is_symlink() or digest(p)!=row['sha256']:raise RuntimeError('integrity failed: '+str(p))
 subprocess.run([sys.executable,'-I','-m','pip','install','--disable-pip-version-check','--no-index','--no-compile','--require-hashes','--find-links',str(B/'runtime/wheels'),'--target','/tmp/packages','-r',str(B/'runtime/requirements.lock')],check=True,stdout=subprocess.DEVNULL)
 sys.path.insert(0,'/tmp/packages');sys.path.insert(0,str(B/'tools'))
 os.environ.update(HOME='/tmp/home',HF_HOME='/tmp/hf',XDG_CACHE_HOME='/tmp/cache',PYTHONNOUSERSITE='1',PIP_NO_INDEX='1')
 runpy.run_path(str(B/'tools'/({'verify-scenes':'scene_verify.py','verify':'verify.py','verify-numbering':'verify_numbering.py','score':'score.py','data':'data_entry.py','scene':'scene_entry.py'}[mode])),run_name='__main__')
 if mode in {'score','data','scene'}:report.write_text(json.dumps({'status':'passed','mode':mode})+'\n')
 final=json.loads(report.read_text());final.update(package_manifest_sha256=digest(B/'manifests/package-files.json'),numbering_manifest_sha256=digest(B/'manifests/task-numbering.json'));report.write_text(json.dumps(final,ensure_ascii=False,indent=2)+'\n')
except BaseException as exc:
 report.write_text(json.dumps({'status':'failed','mode':mode,'error':str(exc)})+'\n')
 raise
