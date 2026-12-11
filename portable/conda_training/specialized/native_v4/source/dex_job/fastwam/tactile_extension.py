"""Current-frame tactile tokens attached before native FastWAM optimization."""
from pathlib import Path
import sys,numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"common"))
from inputs import Frames
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
from fastwam.models.wan22.fastwam import FastWAM
from fastwam.runtime import create_fastwam
from tactile_token_encoder import TactileTokenEncoder

class Alignment:
    def __init__(self,processor,owner):self.processor=processor;self.owner=owner
    def __getattr__(self,name):return getattr(self.processor,name)
    def preprocess(self,data):
        index=int(data["idx"]);ep,frame=self.owner.frames.locate(index)
        np.testing.assert_array_equal(data["state"]["default"][0].numpy(),self.owner.frames.array(ep,"state")[frame])
        np.testing.assert_array_equal(data["action"]["default"][0].numpy(),self.owner.frames.array(ep,"action")[frame])
        self.owner.last=(ep,frame)
        return self.processor.preprocess(data)

class AlignedTactileDataset(RobotVideoDataset):
    def __init__(self,*a,use_tactile=True,**kw):
        super().__init__(*a,**kw);self.use_tactile=use_tactile
        assert len(self.lerobot_dataset.dataset_dirs)==1
        self.frames=Frames(self.lerobot_dataset.dataset_dirs[0]);self.last=None
        self.lerobot_dataset.processor=Alignment(self.lerobot_dataset.processor,self)
    def _get(self,index):
        self.last=None;sample=super()._get(index);assert self.last is not None
        ep,frame=self.last
        if self.use_tactile:
            sample["tactile"]=torch.from_numpy(np.array(self.frames.array(ep,"tactile")[frame],copy=True))
            sample["tactile_present"]=torch.ones(2,dtype=torch.bool)
        return sample


from bench2dex_fusion import Bench2DexPostFusion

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
