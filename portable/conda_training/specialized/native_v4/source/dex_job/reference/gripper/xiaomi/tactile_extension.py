"""Isolated Xiaomi extension: current TacMap tokens fuse after DiT, before the action projection."""
from pathlib import Path
import json,os,sys
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,DistributedSampler
from mmengine import DATASETS
from mibot.models import MIMODEL
from mibot.models.VLA.XR1 import xr1
from mibot.models.runner.base_runner import BaseRunner
import mibot.data.datasets.sonic_json_dataset as dataset_module
import gripper_layout
dataset_module.wuji=gripper_layout
from mibot.data.datasets.sonic_json_dataset import SonicJsonDataset
from mibot.data.datamodule.sonic_datamodule import SonicDataModule
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'common'))
from tactile_token_encoder import TactileTokenEncoder
from bench2dex_fusion import Bench2DexPostFusion

@DATASETS.register_module()
class TactileSonicDataModule(SonicDataModule):
    def setup(self,stage=None):
        if stage in (None,'fit') and self.train_set is None:
            self.train_set=TactileSonicDataset(self.params)
    def train_dataloader(self):
        if self.train_set is None:self.setup('fit')
        return DataLoader(self.train_set,batch_size=self.batch_size,
            sampler=DistributedSampler(self.train_set,shuffle=True,seed=42),
            num_workers=0,collate_fn=self.collate_fn,pin_memory=True)

class TactileSonicDataset(SonicJsonDataset):
    def __init__(self,params):
        cfg=params['train_datasets']
        self.contact_frames=list(cfg['contact_frames'])
        self.tacmap=np.load(cfg['tactile_array'],mmap_mode='r')
        assert self.tacmap.ndim==5 and tuple(self.tacmap.shape[1:])==(2,1,3,11)
        super().__init__(params)
    def _samples(self):
        assert len(self.files)==1
        samples=[dict(file=self.files[0],frame_index=int(i)) for i in self.contact_frames]
        assert all(np.any(self.tacmap[s['frame_index']]>0) for s in samples)
        return (samples*((self.max_samples+len(samples)-1)//len(samples)))[:self.max_samples]
    def __getitem__(self,index):
        frame=self.samples[index]['frame_index']
        result=super().__getitem__(index)
        result['tactile']=torch.from_numpy(np.array(self.tacmap[frame],copy=True))
        result['tactile_frame_index']=frame
        return result

@MIMODEL.register_module()
class TactileXR1(xr1):
    def __init__(self,**kw):
        super().__init__(**kw)
        self.tactile_encoder=TactileTokenEncoder(num_sites=2,output_dim=1024,grid_size=2)
        # Small learned positional embeddings, a normal token initialization;
        # raw tactile values and CNN outputs are never multiplied by a gain.
        nn.init.normal_(self.tactile_encoder.sensor_embedding.weight,std=.02)
        nn.init.normal_(self.tactile_encoder.spatial_embedding.weight,std=.02)
        self.tactile_encoder.to(dtype=self.sink.weight.dtype)
        self.tactile_fusion=Bench2DexPostFusion(1024,1024).to(dtype=self.sink.weight.dtype)
        self.last_mask_audit={'stage':'post_dit','original_causal_mask_preserved':True,'tactile_prefix_tokens':0}
    def forward(self,batch,return_loss=False):
        batch=dict(batch)
        tactile=batch.pop('tactile')
        frames=batch.pop('tactile_frame_index')
        enabled=batch.pop('tactile_enabled',torch.ones(tactile.shape[0],dtype=torch.bool,device=tactile.device))
        assert tuple(tactile.shape[1:])==(2,1,3,11)
        self._tactile_tokens=self.tactile_encoder(tactile)
        self._tactile_enabled=enabled.bool()
        self.last_token_shape=list(self._tactile_tokens.shape)
        try:return super().forward(batch,return_loss=return_loss)
        finally:self._tactile_tokens=None;self._tactile_enabled=None
    def dit_forward(self,noisy_action,timestep,action_mask,state_embed,position_embeds,past_key_values,attn_mask,prefix_length):
        timestep=self.t_projector(self.t_embedder(timestep[:,0,0]*1000)).view(-1,6,1024)
        projected_action=self.action_projector(noisy_action*action_mask)
        sink=self.sink.weight[None].repeat(state_embed.shape[0],1,1)
        hidden=torch.cat([sink,state_embed,projected_action],dim=1).contiguous()
        hidden=self.dit(hidden,past_key_values,attn_mask,position_embeds,timestep)
        n=projected_action.shape[1]
        tokens=self._tactile_tokens
        assert hidden.shape[0]%tokens.shape[0]==0
        repeats=hidden.shape[0]//tokens.shape[0]
        tokens=tokens.repeat_interleave(repeats,dim=0)
        present=self._tactile_enabled.repeat_interleave(repeats,dim=0)[:,None].expand(-1,2)
        action_hidden=self.tactile_fusion(hidden[:,-n:],tokens,present)
        output=self.action_output_layer(action_hidden)
        if prefix_length:output[:,:prefix_length]=0.0
        self.last_prediction=output.detach()
        return output

@MIMODEL.register_module()
class TactileRunner(BaseRunner):
    def configure_model(self):
        self.model=MIMODEL.build(self._model)
        ckpt=torch.load(self._pretrained,map_location='cpu',mmap=True,weights_only=False)
        target=self.state_dict();weights=ckpt['module'];adaptations={}
        for key,value in list(weights.items()):
            if key in target and value.shape!=target[key].shape:
                assert any(part in key for part in ('action','state')), (key,value.shape,target[key].shape)
                fresh=target[key].detach().cpu().clone()
                if 'action' in key:
                    slices=tuple(slice(0,min(a,b,64) if a!=b else a) for a,b in zip(value.shape,fresh.shape))
                    fresh[slices]=value[slices]
                weights[key]=fresh
                adaptations[key]={'source_shape':list(value.shape),'target_shape':list(fresh.shape),'method':'keep common latent64 action coordinates; fresh changed hand/state coordinates'}
        incompatible=self.load_state_dict(weights,strict=False)
        assert incompatible.missing_keys and all(k.startswith(('model.tactile_encoder.','model.tactile_fusion.')) for k in incompatible.missing_keys)
        assert not incompatible.unexpected_keys
        self.new_parameters=list(incompatible.missing_keys)
        (Path(__file__).parent/('weight_adaptation_rank'+os.environ.get('RANK','0')+'.json')).write_text(json.dumps(adaptations,indent=2))
