"""Bench2Dex post-DiT tactile residual, adapted to explicit sensor masks.

Keep prior training regularization unchanged: no new tactile dropout.
"""
import torch
from torch import nn

class Bench2DexPostFusion(nn.Module):
    def __init__(self, query_dim, tactile_dim, heads=8):
        super().__init__()
        self.query_norm = nn.LayerNorm(query_dim)
        self.key_norm = nn.LayerNorm(tactile_dim)
        self.cross_attn = nn.MultiheadAttention(query_dim, heads,
            kdim=tactile_dim, vdim=tactile_dim, batch_first=True, dropout=0.0)
        nn.init.zeros_(self.cross_attn.out_proj.weight)
        nn.init.zeros_(self.cross_attn.out_proj.bias)
        self.enabled = True
        self.calls = 0

    def forward(self, action, tokens, present):
        self.calls += 1
        if not self.enabled:
            return action
        assert tokens.shape[1] == 8 and present.shape == (action.shape[0], 2)
        keep = present.bool().repeat_interleave(4, dim=1)
        any_present = keep.any(dim=1)
        # Avoid all-masked MHA rows; suppress the resulting residual completely.
        safe_keep = keep.clone()
        safe_keep[~any_present, 0] = True
        tokens = tokens.to(action.dtype)
        delta, _ = self.cross_attn(self.query_norm(action), self.key_norm(tokens), tokens,
            key_padding_mask=~safe_keep, need_weights=False)
        delta = torch.where(any_present[:, None, None], delta, torch.zeros_like(delta))
        return action + delta.to(action.dtype)

def install(model, model_name):
    head = model.action_header if model_name == 'psi0' else model.stage2_model
    qdim = head.action_proj_out.linear.in_features if model_name == 'psi0' else head.action_out_proj.in_features
    tdim = head.tactile_encoder.output_projection.out_features
    parameter = next(head.tactile_encoder.parameters())
    head.tactile_fusion = Bench2DexPostFusion(qdim, tdim).to(device=parameter.device, dtype=parameter.dtype)
    return head.tactile_fusion
