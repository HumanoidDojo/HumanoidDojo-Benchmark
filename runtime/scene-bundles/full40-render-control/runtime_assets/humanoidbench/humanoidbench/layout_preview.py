"""Local transient layout channel. Disk exports remain the persistent authority."""
import json,time,uuid,hashlib
from pathlib import Path
from .layout import snapshot_model,restore_model,refresh_constants,apply_layout
class Publisher:
 def __init__(self,root,scene,task,sha):
  self.path=Path(root)/'artifacts/live_reload'/(scene+'_preview.json');self.path.parent.mkdir(parents=True,exist_ok=True);self.session=uuid.uuid4().hex;self.task=task;self.sha=sha;self.next=0
 def send(self,changes,scope,force=False):
  if not force and time.monotonic()<self.next:return
  self.next=time.monotonic()+.1
  payload=dict(session=self.session,task=self.task,source_sha256=self.sha,scope=scope,changes=changes,time=time.time())
  tmp=self.path.with_suffix('.'+self.session+'.tmp');tmp.write_text(json.dumps(payload));tmp.replace(self.path)
 def close(self):
  try:
   if json.loads(self.path.read_text())['session']==self.session:self.path.unlink()
  except (OSError,ValueError,KeyError):pass
class Receiver:
 def __init__(self,env):
  from .env import ROOT
  self.e=env;self.path=ROOT/'artifacts/live_reload'/(env.scene+'_preview.json');self.sha=hashlib.sha256((ROOT/'source/blender_master'/f'{env.scene}.blend').read_bytes()).hexdigest();self.base=None;self.last=None
 def restore(self):
  if self.base:
   model,q,v,deleted=self.base;restore_model(self.e.model,model);self.e.data.qpos[:]=q;self.e.data.qvel[:]=v;self.e.layout_deleted=set(deleted);refresh_constants(self.e)
 def poll(self):
  try:
   p=json.loads(self.path.read_text());task=self.e.task['id'] if self.e.task else None
   valid=time.time()-p['time']<3 and p['source_sha256']==self.sha and (p['scope']=='scene' or task==p['task'])
  except (OSError,ValueError,KeyError):valid=False
  if not valid:
   if self.base:self.restore();self.base=None;self.last=None
   return False
  if self.base is None:self.base=(snapshot_model(self.e.model),self.e.data.qpos.copy(),self.e.data.qvel.copy(),set(self.e.layout_deleted))
  signature=json.dumps(p['changes'],sort_keys=True)
  if signature!=self.last:
   self.restore();existing=set(self.e.layout_deleted);apply_layout(self.e,p['changes']);self.e.layout_deleted.update(existing);self.last=signature
  return True
