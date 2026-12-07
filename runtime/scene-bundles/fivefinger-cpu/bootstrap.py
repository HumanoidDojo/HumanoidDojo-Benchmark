import json,sys,hashlib,subprocess,runpy,os
from pathlib import Path
B=Path('/bundle');O=Path('/output');receipt=O/'verification.json'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
try:
    receipt.write_text(json.dumps(dict(status='running'))+'\n')
    if not sys.flags.isolated:raise RuntimeError('Python -I required')
    if any(Path(p).exists() for p in ['/gaozt-test1','/mnt/pfs','/home/wbc','/media/wbc']):raise RuntimeError('Original source roots exposed')
    for mount in ['/bundle','/']:
        lines=[x.split() for x in Path('/proc/self/mountinfo').read_text().splitlines()]
        if not any(x[4]==mount and 'ro' in x[5].split(',') for x in lines):raise RuntimeError('Read-only mount required: '+mount)
    expected=json.loads((B/'manifests/files.json').read_text())
    actual={str(p.relative_to(B)) for p in B.rglob('*') if p.is_file()}
    if actual!={x['path'] for x in expected}|{'manifests/files.json'}:raise RuntimeError('Incomplete or unexpected bundle files')
    if any(p.is_symlink() for p in B.rglob('*')):raise RuntimeError('Bundle symlinks forbidden')
    for r in expected:
        p=B/r['path']
        if not p.resolve().is_relative_to(B) or p.stat().st_size!=r['bytes'] or sha(p)!=r['sha256']:raise RuntimeError('Checksum failure: '+r['path'])
    subprocess.run([sys.executable,'-I','-B','-m','pip','install','--disable-pip-version-check','--no-index','--no-compile','--require-hashes','--find-links',str(B/'runtime/wheels'),'--target','/tmp/packages','-r',str(B/'runtime/requirements.lock')],check=True)
    sys.path[:0]=['/tmp/packages',str(B/'python'),str(B)]
    import verify
    result=verify.run();result['package_manifest_sha256']=sha(B/'manifests/files.json')
    result['isolation']=dict(network='none',root='read-only',bundle='read-only',source_roots_visible=False,gpu_requested=False,python_isolated=True)
    receipt.write_text(json.dumps(result,indent=2)+'\n')
except BaseException as e:
    receipt.write_text(json.dumps(dict(status='failed',error=str(e)),indent=2)+'\n');raise
