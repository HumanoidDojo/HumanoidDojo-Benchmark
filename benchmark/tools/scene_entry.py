"""Resolve public task IDs to frozen assets; optionally materialize verified selected models."""
import pathlib,json,copy,hashlib,tarfile,tempfile,shutil,os
import zstandard as zstd
from task_registry import TaskRegistry
B=pathlib.Path('/bundle');O=pathlib.Path('/output');registry=TaskRegistry();target=O/'scenes-resolved.json';target.unlink(missing_ok=True)
request=json.loads((O/'scene-request.json').read_text());version=registry.version(request.get('numbering_version'));ids=request.get('task_ids')
if not isinstance(ids,list) or not ids or any(not isinstance(x,str) for x in ids) or len(set(ids))!=len(ids):raise ValueError('task_ids must be a nonempty unique string list')
resolved=[registry.scene(t,version,request.get('trial_indices')) for t in ids]
materialize=request.get('materialize',False)
if type(materialize) is not bool:raise ValueError('materialize must be boolean')
if materialize:
 final=O/'scene-assets'
 if final.exists():raise ValueError('scene-assets already exists; choose a new output directory')
 with tempfile.TemporaryDirectory(prefix='scene-stage-',dir=O) as staging:
  stage=pathlib.Path(staging);wanted={t['model']['member']:t for t in resolved};found=set()
  with (B/'resources/scenes/full40.tar.zst').open('rb') as raw,zstd.ZstdDecompressor(max_window_size=2**31).stream_reader(raw) as stream,tarfile.open(fileobj=stream,mode='r|') as tar:
   for member in tar:
    p=pathlib.PurePosixPath(member.name)
    if p.is_absolute() or '..' in p.parts or p.parts[0]!='full40' or not (member.isdir() or member.isfile()):raise ValueError('unsafe archive member')
    if member.name not in wanted:continue
    if member.name in found or not member.isfile():raise ValueError('duplicate model member')
    t=wanted[member.name]
    if member.size!=t['model']['bytes']:raise ValueError('model size mismatch')
    dest=stage/t['task_id']/'model.mjb';dest.parent.mkdir(parents=True);h=hashlib.sha256()
    with dest.open('wb') as f:
     src=tar.extractfile(member)
     for chunk in iter(lambda:src.read(2**20),b''):h.update(chunk);f.write(chunk)
    if h.hexdigest()!=t['model']['sha256']:raise ValueError('model SHA256 mismatch')
    found.add(member.name)
  if found!=set(wanted):raise ValueError('missing models')
  for t in resolved:
   folder=stage/t['task_id']
   shutil.copyfile(B/t['runtime_definition']['path'],folder/'source-task.json')
   for c in t['initial_states']:
    for key,suffix in [('path','.npz'),('metadata_path','.source.json')]:
     src=B/c[key];hashkey='sha256' if key=='path' else 'metadata_sha256'
     if hashlib.sha256(src.read_bytes()).hexdigest()!=c[hashkey]:raise ValueError('initial state hash mismatch')
     shutil.copyfile(src,folder/f'initial-{c["trial_index"]:02d}{suffix}')
   (folder/'binding.json').write_text(json.dumps(t,ensure_ascii=False,indent=2)+'\n')
  os.rename(stage,final)
result={'numbering_version':registry.public_version,'materialized':materialize,'tasks':resolved,'scope':'frozen assets and initial states; no policy, rendering, or control execution'}
target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print('resolved',len(resolved),'tasks; materialized',materialize)
