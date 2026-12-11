import torch
from torch import nn
from mibot.models import MIMODEL
from mibot.models.VLA.XR1 import xr1
from tactile_token_encoder import TactileTokenEncoder
from bench2dex_fusion import Bench2DexPostFusion
@MIMODEL.register_module()
class TactileXR1(xr1):

    def __init__(self, **kw):
        super().__init__(**kw)
        self.tactile_encoder = TactileTokenEncoder(num_sites=2, output_dim=1024, grid_size=2)
        nn.init.normal_(self.tactile_encoder.sensor_embedding.weight, std=0.02)
        nn.init.normal_(self.tactile_encoder.spatial_embedding.weight, std=0.02)
        self.tactile_encoder.to(dtype=self.sink.weight.dtype)
        self.tactile_fusion = Bench2DexPostFusion(1024, 1024).to(dtype=self.sink.weight.dtype)
        self.last_mask_audit = {'stage': 'post_dit', 'original_causal_mask_preserved': True, 'tactile_prefix_tokens': 0}

    def forward(self, batch, return_loss=False):
        batch = dict(batch)
        tactile = batch.pop('tactile')
        frames = batch.pop('tactile_frame_index')
        enabled = batch.pop('tactile_enabled', torch.ones(tactile.shape[0], dtype=torch.bool, device=tactile.device))
        assert tuple(tactile.shape[1:]) == (2, 1, 3, 11)
        self._tactile_tokens = self.tactile_encoder(tactile)
        self._tactile_enabled = enabled.bool()
        self.last_token_shape = list(self._tactile_tokens.shape)
        try:
            return super().forward(batch, return_loss=return_loss)
        finally:
            self._tactile_tokens = None
            self._tactile_enabled = None

    def dit_forward(self, noisy_action, timestep, action_mask, state_embed, position_embeds, past_key_values, attn_mask, prefix_length):
        timestep = self.t_projector(self.t_embedder(timestep[:, 0, 0] * 1000)).view(-1, 6, 1024)
        projected_action = self.action_projector(noisy_action * action_mask)
        sink = self.sink.weight[None].repeat(state_embed.shape[0], 1, 1)
        hidden = torch.cat([sink, state_embed, projected_action], dim=1).contiguous()
        hidden = self.dit(hidden, past_key_values, attn_mask, position_embeds, timestep)
        n = projected_action.shape[1]
        tokens = self._tactile_tokens
        assert hidden.shape[0] % tokens.shape[0] == 0
        repeats = hidden.shape[0] // tokens.shape[0]
        tokens = tokens.repeat_interleave(repeats, dim=0)
        present = self._tactile_enabled.repeat_interleave(repeats, dim=0)[:, None].expand(-1, 2)
        action_hidden = self.tactile_fusion(hidden[:, -n:], tokens, present)
        output = self.action_output_layer(action_hidden)
        if prefix_length:
            output[:, :prefix_length] = 0.0
        self.last_prediction = output.detach()
        return output
