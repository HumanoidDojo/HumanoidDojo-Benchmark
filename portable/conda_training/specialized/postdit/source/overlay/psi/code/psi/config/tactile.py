"""Identity preprocessing of already-normalized FP32 TacMap."""
import hashlib,json
from pathlib import Path
import numpy as np
from pydantic import PrivateAttr
from psi.config.transform_psi0_sonic import SonicRepackTransform
class TactileContract:
 def __init__(self,path):
  self.path=Path(path);raw=self.path.read_bytes();self.sha256=hashlib.sha256(raw).hexdigest();self.spec=json.loads(raw);c=self.spec
  if c['schema']!='wuji_margin_aware_contact_depth_v1' or c['shape']!=[2,1,24,32] or c['side_order']!=['left','right'] or c['d_max_m']!=.015 or c['force_input'] is not False or c['fps'] not in (30,50):raise ValueError('Unsupported TacMap contract')
  self.valid=np.asarray(c['valid_mask'],bool)
  if self.valid.shape!=(2,24,32):raise ValueError('Invalid geometry mask')
 def normalize(self,tacmap,present):
  x=np.asarray(tacmap);present=np.asarray(present)
  if x.dtype!=np.float32 or x.shape!=(2,1,24,32):raise ValueError('Expected FP32 TacMap [2,1,24,32]')
  if not np.isfinite(x).all() or x.min()<0 or x.max()>1:raise ValueError('TacMap outside [0,1]')
  if np.any(x[:,0][~self.valid]!=0):raise ValueError('Invalid geometry pixels')
  if present.shape!=(2,) or not np.isin(present,[0,1]).all():raise ValueError('Invalid presence mask')
  return np.where(present.astype(bool)[:,None,None,None],x,0).astype(np.float32),present.astype(bool)
 def request(self,payload,observation_time):
  if payload.get('contract_sha256')!=self.sha256:raise ValueError('Contract mismatch')
  if payload.get('unit')!='normalized_contact_depth' or payload.get('side_order')!=['left','right']:raise ValueError('Unit/site order mismatch')
  stamp=float(payload['timestamp']);obs=float(observation_time)
  if not np.isfinite([stamp,obs]).all() or abs(stamp-obs)>.005:raise ValueError('Unsynchronized observation')
  return self.normalize(np.asarray(payload['tacmap'],np.float32),payload['present'])
class WujiTactileRepackTransform(SonicRepackTransform):
 tactile_contract_path:str
 _contract:object=PrivateAttr(default=None)
 def delta_timestamps(self,fps):
  if TactileContract(self.tactile_contract_path).spec['fps']!=fps:raise ValueError('Contract/data fps mismatch')
  result=super().delta_timestamps(fps);result['observation.tactile.tacmap']=[0.0];return result
 def __call__(self,data,**kwargs):
  if self.state_temporal_jitter!=0:raise ValueError('Temporal jitter breaks alignment')
  if self._contract is None:self._contract=TactileContract(self.tactile_contract_path)
  result=super().__call__(data,**kwargs);x=np.asarray(data['observation.tactile.tacmap']).reshape(2,1,24,32)
  result['tactile'],result['tactile_present']=self._contract.normalize(x,np.ones(2,dtype=bool));return result
