import pathlib,json,hashlib,tarfile,tempfile,gc,datetime
import zstandard as zstd,numpy as np,mujoco
B=pathlib.Path('/bundle');O=pathlib.Path('/output')
from task_registry import TaskRegistry
registry=TaskRegistry()
def require(v,msg):
 if not v:raise RuntimeError(msg)
rows=json.loads((B/'manifests/scene-files.json').read_text())['files'];expected={r['path']:r for r in rows};seen=set();models=[]
archive=B/'resources/scenes/full40.tar.zst';require(archive.exists(),'scene archive not downloaded')
with archive.open('rb') as raw,zstd.ZstdDecompressor(max_window_size=2**31).stream_reader(raw) as stream,tarfile.open(fileobj=stream,mode='r|') as tar:
 for member in tar:
  p=pathlib.PurePosixPath(member.name)
  require(not p.is_absolute() and '..' not in p.parts,'unsafe archive path')
  require(p.parts[0]=='full40','unexpected archive root')
  if member.isdir():continue
  require(member.isfile(),'archive contains nonregular member')
  name=str(p.relative_to('full40'));require(name in expected and name not in seen,'unexpected/duplicate file '+name);row=expected[name]
  require(member.size==row['bytes'],'size mismatch '+name);h=hashlib.sha256();f=tar.extractfile(member)
  ismodel=name.endswith('/model.mjb');target=pathlib.Path('/tmp/model.mjb')
  out=target.open('wb') if ismodel else None
  try:
   for chunk in iter(lambda:f.read(2**20),b''):
    h.update(chunk)
    if out:out.write(chunk)
  finally:
   if out:out.close()
  require(h.hexdigest()==row['sha256'],'hash mismatch '+name);seen.add(name)
  if ismodel:
   task=p.parts[1];public_id=registry.public_id(task,registry.runtime_version);binding=registry.scene(public_id,registry.public_version);require(binding['model']['sha256']==row['sha256'] and binding['model']['member']==member.name,'public scene route mismatch');model=mujoco.MjModel.from_binary_path(str(target));data=mujoco.MjData(model);states=0
   for initial in sorted((B/'resources/scenes/full40'/task).glob('initial-*.npz')):
    with np.load(initial,allow_pickle=False) as state:
     model_fields=('body_pos','body_quat','geom_pos','geom_quat','geom_rgba','geom_group','geom_contype','geom_conaffinity')
     data_fields=('qpos','qvel','act','ctrl','qacc_warmstart','mocap_pos','mocap_quat','eq_active')
     for obj,prefix,names in ((model,'model_',model_fields),(data,'data_',data_fields)):
      for field in names:
       key=prefix+field;require(key in state,'missing state array '+key)
       require(state[key].shape==getattr(obj,field).shape,'state dimension mismatch '+task+'/'+key)
       require(np.isfinite(state[key]).all(),'nonfinite array '+key)
     states+=1
     if states==1:
      for field in model_fields:getattr(model,field)[:]=state['model_'+field]
      mujoco.mj_setConst(model,data)
      for field in data_fields:getattr(data,field)[:]=state['data_'+field]
      data.time=0.;mujoco.mj_forward(model,data);require(np.isfinite(data.qacc).all(),'forward acceleration invalid')
   require(states==20,'expected20states');models.append({'task_id':public_id,'runtime_task_id':task,'numbering_version':registry.public_version,'nq':model.nq,'nv':model.nv,'initial_states':states,'load_and_first_state_forward':'passed'});print('verified public scene',public_id,'runtime',task,flush=True)
   del data,model;gc.collect();target.unlink()
require(seen==set(expected),'archive incomplete');require(len(models)==40,'expected40models')
r={'status':'passed','time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'mujoco':mujoco.__version__,'archive_files_verified':len(seen),'uncompressed_bytes':sum(r['bytes'] for r in rows),'models':models,'scope':'all bytes,40MJB loads,800model/data state shapes/finite,40mj_forward; no rendering/control rollouts'}
(O/'scene-verification.json').write_text(json.dumps(r,indent=2)+'\n');print('SCENES_PASSED',len(models),flush=True)
