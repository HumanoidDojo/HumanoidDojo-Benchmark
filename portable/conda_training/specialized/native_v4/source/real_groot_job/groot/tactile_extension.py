"""Add spatial tactile context to the native GR00T N1.7 action head.

All model source files remain unchanged. The native flow-matching forward,
noise schedule, loss, decoder, and inference integrator are inherited.
"""
from pathlib import Path
import sys
import torch
from transformers.feature_extraction_utils import BatchFeature
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'common'))
from tactile_token_encoder import TactileTokenEncoder

class TactileActionHead(Gr00tN1d7ActionHead):
    def process_backbone_output(self, backbone_output):
        output = super().process_backbone_output(backbone_output)
        tactile, present = self._tactile_context
        features = output['backbone_features']
        assert tactile.ndim==5 and tactile.shape[1:3]==(2,1)
        assert present.shape == (tactile.shape[0],2)
        tokens = self.tactile_encoder(tactile)
        visible = present.to(torch.bool).repeat_interleave(4,dim=1)
        # Fuse AFTER native VL layer norm/self attention. Masked tactile tokens
        # cannot contaminate the other tokens through VL self attention.
        output['backbone_features'] = torch.cat([features,tokens.to(features.dtype)],dim=1)
        output['backbone_attention_mask'] = torch.cat([output['backbone_attention_mask'].bool(),visible],dim=1)
        # GR00T alternates image and non-image cross attention. Touch is a
        # non-image observation: visible in the non-image attention blocks.
        output['image_mask'] = torch.cat([output['image_mask'].bool(),torch.zeros_like(visible)],dim=1)
        self.last_fusion = {'original_context_length':features.shape[1], 'tactile_tokens':tokens.shape[1],
            'width':tokens.shape[-1], 'visible_tokens':int(visible.sum()), 'encoder_output_dtype':str(tokens.dtype),
            'fused_dtype':str(output['backbone_features'].dtype), 'mask_dtype':str(output['backbone_attention_mask'].dtype)}
        return output

    def forward(self, backbone_output, action_input):
        self._tactile_context = (action_input['tactile'],action_input['tactile_present'])
        try:
            return super().forward(backbone_output,action_input)
        finally:
            self._tactile_context = None

    def get_action(self, backbone_output, action_input, options=None):
        self._tactile_context = (action_input['tactile'],action_input['tactile_present'])
        try:
            return super().get_action(backbone_output,action_input,options)
        finally:
            self._tactile_context = None

def install_tactile_head(model):
    head = model.action_head
    assert type(head) is Gr00tN1d7ActionHead
    head.__class__ = TactileActionHead
    width = head.config.backbone_embedding_dim
    encoder = TactileTokenEncoder(num_sites=2,output_dim=width,grid_size=2)
    encoder = encoder.to(device=next(head.parameters()).device,dtype=torch.float32)
    head.add_module('tactile_encoder',encoder)
    head._tactile_context = None
    return encoder
