"""Bench2Dex post-DiT residual for GR00T N1.7; no VL token concatenation."""
from pathlib import Path
import sys,torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'common'))
from tactile_token_encoder import TactileTokenEncoder
from bench2dex_fusion import Bench2DexPostFusion
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead

class TactileActionHead(Gr00tN1d7ActionHead):
    def process_backbone_output(self, backbone_output):
        return super().process_backbone_output(backbone_output)
    def _context(self, action_input):
        self._postdit_context=(self.tactile_encoder(action_input['tactile']),action_input['tactile_present'])
    def forward(self, backbone_output, action_input):
        self._context(action_input)
        try:return super().forward(backbone_output,action_input)
        finally:self._postdit_context=None
    def get_action(self, backbone_output, action_input, options=None):
        self._context(action_input)
        try:return super().get_action(backbone_output,action_input,options)
        finally:self._postdit_context=None
    def get_action_with_features(self,*args,**kwargs):
        inp=kwargs.get('action_input',args[4] if len(args)>4 else None)
        own=self._postdit_context is None
        if own:self._context(inp)
        try:return super().get_action_with_features(*args,**kwargs)
        finally:
            if own:self._postdit_context=None

def install_tactile_head(model):
    head=model.action_head;head.__class__=TactileActionHead
    width=head.config.hidden_size
    head.tactile_encoder=TactileTokenEncoder(num_sites=2,output_dim=width,grid_size=2).to(next(head.parameters()).device)
    head.tactile_fusion=Bench2DexPostFusion(width,width).to(next(head.parameters()).device)
    head._postdit_context=None
    def fuse(module,args):
        h,embodiment=args
        assert head._postdit_context is not None
        n=head.config.action_horizon
        h_action=head.tactile_fusion(h[:,-n:],*head._postdit_context)
        head.last_fusion=dict(stage='post_dit',width=width,tokens=8,calls=head.tactile_fusion.calls)
        return torch.cat([h[:,:-n],h_action],dim=1),embodiment
    head.action_decoder.register_forward_pre_hook(fuse)
    return head.tactile_encoder
