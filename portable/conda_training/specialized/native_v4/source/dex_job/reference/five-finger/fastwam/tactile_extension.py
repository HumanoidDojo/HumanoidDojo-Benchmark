"""Isolated FastWAM extension: current-frame tactile residual cross attention after the action MoT."""
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq
import torch
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
from fastwam.models.wan22.fastwam import FastWAM
from fastwam.runtime import create_fastwam
from tactile_token_encoder import TactileTokenEncoder
from bench2dex_fusion import Bench2DexPostFusion


class AlignedProcessor:
    """Observe the actual row chosen by native retries, before normalization."""
    def __init__(self, processor, owner):
        self.processor=processor
        self.owner=owner

    def __getattr__(self,key):
        return getattr(self.processor,key)

    def preprocess(self,data):
        row=int(data['idx'])
        assert int(data['frame_index'])==row
        assert int(data['episode_index'])==0
        np.testing.assert_array_equal(data['state']['default'][0].numpy(),self.owner.states[row])
        np.testing.assert_array_equal(data['action']['default'][0].numpy(),self.owner.actions[row])
        assert abs(float(data['timestamp'])-self.owner.times[row])<1e-7
        self.owner.last_row=row
        return self.processor.preprocess(data)


class AlignedTactileDataset(RobotVideoDataset):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        paths=self.lerobot_dataset.dataset_dirs
        assert len(paths)==1
        root=Path(paths[0]);info=json.loads((root/'meta/info.json').read_text())
        contract=json.loads((root/'meta/tactile_contract.json').read_text())
        assert info['total_episodes']==1 and info['fps']==contract['fps']==50
        assert contract['shape']==[2,1,24,32] and contract['side_order']==['left','right']
        assert contract['d_max_m']==0.015 and contract['force_input'] is False
        self.contract=contract
        tab=pq.read_table(root/'data/chunk-000/episode_000000.parquet')
        self.states=np.asarray(tab['observation.state'].to_pylist(),np.float32)
        self.actions=np.asarray(tab['action'].to_pylist(),np.float32)
        self.times=np.asarray(tab['timestamp'],np.float32)
        self.tactile=np.asarray(tab['observation.tactile.tacmap'].to_pylist(),np.float32).reshape(-1,2,1,24,32)
        assert self.states.shape==(len(tab),72) and self.actions.shape==(len(tab),104)
        assert np.isfinite(self.tactile).all() and 0<=self.tactile.min()<=self.tactile.max()<=1
        mask=np.asarray(contract['valid_mask'],bool)
        assert mask.shape==(2,24,32) and np.all(self.tactile[:,:,0][:,~mask]==0)
        self.last_row=None
        self.lerobot_dataset.processor=AlignedProcessor(self.lerobot_dataset.processor,self)
        last_offset=(self.num_frames-1)*self.lerobot_dataset.global_sample_stride
        sums=self.tactile.reshape(len(tab),-1).sum(1)
        self.contact_indices=np.flatnonzero((sums>0)&(np.arange(len(tab))+last_offset<len(tab))).tolist()
        assert len(self.contact_indices)>=8
        self.probe_index=max(self.contact_indices,key=lambda i:float(sums[i]))

    def _get(self,idx):
        self.last_row=None
        out=super()._get(idx)
        assert self.last_row is not None
        row=self.last_row
        out['tactile']=torch.from_numpy(self.tactile[row].copy())
        out['tactile_present']=torch.ones(2,dtype=torch.bool)
        out['tactile_frame_index']=torch.tensor(row)
        out['tactile_timestamp']=torch.tensor(self.times[row])
        return out

    def __getitem__(self,idx):
        # Fail on decoding/alignment errors instead of silently changing the row.
        return self._get(idx)


class TactileFastWAM(FastWAM):
    def build_inputs(self,sample,tiled=False):
        inputs=super().build_inputs(sample,tiled=tiled)
        touch=sample['tactile'].to(device=self.device)
        present=sample['tactile_present'].to(device=self.device,dtype=torch.bool)
        self._postdit_context=(self.dit.tactile_encoder(touch),present)
        return inputs

    def _infer_with_tactile(self,method,args,kwargs,tactile,present):
        nested=getattr(self,'_inference_context_active',False)
        if not nested:
            if tactile is None or present is None:raise ValueError('Explicit tactile and tactile_present required for inference')
            self._postdit_context=(self.dit.tactile_encoder(tactile.to(self.device)),present.to(self.device).bool())
            self._inference_context_active=True
        try:return method(*args,**kwargs)
        finally:
            if not nested:self._inference_context_active=False;self._postdit_context=None
    @torch.no_grad()
    def infer_action(self,*args,tactile=None,tactile_present=None,**kwargs):
        return self._infer_with_tactile(super().infer_action,args,kwargs,tactile,tactile_present)
    @torch.no_grad()
    def infer_joint(self,*args,tactile=None,tactile_present=None,**kwargs):
        return self._infer_with_tactile(super().infer_joint,args,kwargs,tactile,tactile_present)
    @torch.no_grad()
    def infer(self,*args,tactile=None,tactile_present=None,**kwargs):
        return self._infer_with_tactile(super().infer,args,kwargs,tactile,tactile_present)

def create_tactile_fastwam(**kwargs):
    model=create_fastwam(**kwargs);model.__class__=TactileFastWAM
    width=model.action_expert.hidden_dim
    encoder=TactileTokenEncoder(num_sites=2,output_dim=width,grid_size=2).to(device=model.device,dtype=model.torch_dtype)
    fusion=Bench2DexPostFusion(width,width).to(device=model.device,dtype=model.torch_dtype)
    model.dit.add_module('tactile_encoder',encoder)
    model.dit.add_module('tactile_fusion',fusion)
    model._postdit_context=None
    def fuse(module,args):
        assert model._postdit_context is not None,'Current-frame tactile context required'
        return (model.dit.tactile_fusion(args[0],*model._postdit_context),*args[1:])
    # Both post() and post_dit() call this head, including cached action inference.
    model.action_expert.head.register_forward_pre_hook(fuse)
    return model
