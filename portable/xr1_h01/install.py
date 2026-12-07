"""Verify and install the versioned H01 payload into a new external workspace."""
import argparse,hashlib,json,shutil,tarfile
from pathlib import Path,PurePosixPath

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def install(archive,workspace,controllers=None):
 here=Path(__file__).resolve().parent;repo=here.parents[1]
 catalog=json.loads((here/'release.json').read_text());artifact=catalog['scene']
 if workspace.exists() or workspace.is_relative_to(repo):raise ValueError('Use a new workspace outside the checkout')
 if archive.stat().st_size!=artifact['bytes'] or digest(archive)!=artifact['sha256']:raise ValueError('Scene archive identity mismatch')
 controllers=controllers or archive.parent/'controllers'
 for row in catalog['controllers']:
  source=controllers/row['filename']
  if source.stat().st_size!=row['bytes'] or digest(source)!=row['sha256']:raise ValueError('Upstream controller identity mismatch: '+row['filename'])
 if artifact.get('assets_only'):
  import importlib.util
  module_spec=importlib.util.spec_from_file_location('assemble_scene_bundle',repo/'tools/assemble_scene_bundle.py')
  module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
  module.assemble(artifact['bundle_id'],archive,workspace,repo=repo)
  manifest=json.loads((workspace/'PAYLOAD.json').read_text())
 else:
  workspace.mkdir(parents=True)
  with tarfile.open(archive,'r:gz') as tar:
   entries=tar.getmembers();names=set()
   for entry in entries:
    p=PurePosixPath(entry.name)
    if not entry.isfile() or p.is_absolute() or '..' in p.parts or entry.name in names:raise ValueError('Unsafe archive member')
    names.add(entry.name)
   for entry in entries:
    target=workspace/entry.name;target.parent.mkdir(parents=True,exist_ok=True)
    with tar.extractfile(entry) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst)
  manifest=json.loads((workspace/'PAYLOAD.json').read_text())
  if names!={x['path'] for x in manifest['files']}|{'PAYLOAD.json'}:raise ValueError('Payload file set mismatch')
  for row in manifest['files']:
   p=workspace/row['path']
   if p.stat().st_size!=row['bytes'] or digest(p)!=row['sha256']:raise ValueError('Payload integrity mismatch: '+row['path'])
 for row in catalog['controllers']:
  target=workspace/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists():raise ValueError('Controller must remain external to scene archive')
  shutil.copyfile(controllers/row['filename'],target)
 for source in (here/'runtime-template').rglob('*'):
  if source.is_file():
   target=workspace/source.relative_to(here/'runtime-template');target.parent.mkdir(parents=True,exist_ok=True)
   if target.exists():raise ValueError('Code/payload collision')
   shutil.copyfile(source,target)
 # Git-controlled runtime configuration takes precedence over archived references.
 configs={}
 for source in (here/'config-template').rglob('*.json'):
  rel=source.relative_to(here/'config-template');target=workspace/rel
  if not target.is_file():raise ValueError('Configuration target missing from verified payload: '+str(rel))
  json.loads(source.read_text());shutil.copyfile(source,target);configs[str(rel)]=digest(source)
 relocated=[]
 for p in workspace.rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.yaml','.yml','.xml','.ocio','.txt','.md','.sh','.toml']:
   try:s=p.read_text()
   except UnicodeDecodeError:continue
   if '@WORKSPACE@' in s:p.write_text(s.replace('@WORKSPACE@',str(workspace)));relocated.append(str(p.relative_to(workspace)))
 (workspace/'runtime/xr1-741/preflight').mkdir(parents=True,exist_ok=True)
 receipt={'scene_sha256':artifact['sha256'],'payload_files_verified':len(manifest['files']),'relocated_text_files':relocated,'workspace':str(workspace),'release':catalog['id'],'configuration_sha256':configs,'controllers_verified':catalog['controllers']}
 (workspace/'INSTALL.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--controllers',type=Path,help='Defaults to controllers/ beside the archive');a=p.parse_args();install(a.archive.resolve(),a.workspace.resolve(),a.controllers.resolve() if a.controllers else None)
