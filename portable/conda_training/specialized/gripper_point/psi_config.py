"""Added point66 repack; native Psi0 Sonic normalization/model transforms."""
import numpy as np
from pydantic import PrivateAttr,model_validator
from psi.config.config import LaunchConfig
from psi.config.data_lerobot import LerobotDataConfig
from psi.config.model_psi0 import Psi0ModelConfig
from psi.config.transform import DataTransform,Psi0ModelTransform
from psi.config.transform_psi0_sonic import SonicRepackTransform,SonicActionStateTransform
from contracts import tactile_contract,validate_touch


class PointRepackTransform(SonicRepackTransform):
    tactile_contract_path:str
    source_state_indices:list[int]
    _contract:object=PrivateAttr(default=None)

    def delta_timestamps(self,fps):
        tactile_contract(self.tactile_contract_path,fps)
        delta=super().delta_timestamps(fps);delta['observation.tactile.tacmap']=[0.0]
        return delta

    def __call__(self,data,**kwargs):
        if self.state_temporal_jitter!=0:raise ValueError('Temporal jitter would break point/image alignment')
        if self._contract is None:self._contract=tactile_contract(self.tactile_contract_path,30)
        indices=self.source_state_indices
        if len(indices)!=43 or len(set(indices))!=43 or not all(0<=index<43 for index in indices):
            raise ValueError('Explicit body29/thumb-first14 index mapping is required; gravity3 is omitted')
        raw=np.asarray(data['observation.state'],dtype=np.float32)
        if raw.shape!=(1,46):raise ValueError('Expected original current-frame state46 before explicit Psi0 repack')
        mapped=dict(data);mapped['observation.state']=raw[...,indices]
        result=super().__call__(mapped,**kwargs)
        result['tactile']=validate_touch(np.asarray(data['observation.tactile.tacmap'],dtype=np.float32),self._contract)
        result['tactile_present']=np.ones(2,dtype=bool)
        if result['states'].shape!=(1,45) or result['actions'].shape!=(30,80):raise ValueError('Original Psi0 Main43→45/78→80 shape contract changed')
        if not result['actions_mask'][...,:78].all() or result['actions_mask'][...,78:].any():raise ValueError('All physical78 action dimensions must be supervised')
        return result


class PointDataTransform(DataTransform):
    repack:PointRepackTransform
    field:SonicActionStateTransform
    model:Psi0ModelTransform


class PointDataConfig(LerobotDataConfig):
    transform:PointDataTransform
    num_workers:int=4
    prefetch_factor:int=2


class PointModelConfig(Psi0ModelConfig):
    tactile_encoder_type:str='added_dex3_point66'


class DynamicLaunchConfig(LaunchConfig):
    data:PointDataConfig
    model:PointModelConfig

    @model_validator(mode='after')
    def check_point_contract(self):
        if not self.model.use_tactile or self.model.action_dim!=80 or self.model.odim!=45 or self.model.action_chunk_size!=30:
            raise ValueError('Added point recipe must preserve original Psi0 Main head45/80/h30')
        if self.data.transform.repack.pad_state_dim!=45 or self.data.transform.repack.pad_action_dim!=80:
            raise ValueError('Padded model inputs differ from original Main dimensions')
        return self
