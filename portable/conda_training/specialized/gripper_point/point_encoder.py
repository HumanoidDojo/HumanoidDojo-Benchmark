"""Added Dex3 point encoder: 33 recorded taxels per hand, no spatial resampling."""
import torch
from torch import nn


class PointTactileTokenEncoder(nn.Module):
    def __init__(self,*,num_sites=2,output_dim,grid_size=2,encoder_dim=256,num_heads=8):
        super().__init__()
        if num_sites!=2 or grid_size!=2:raise ValueError('Dex3 point adapter keeps two hands and four tokens per hand')
        self.num_sites=2;self.num_spatial_tokens=4
        self.point_mlp=nn.Sequential(nn.Linear(1,128),nn.GELU(),nn.Linear(128,encoder_dim))
        self.taxel_embedding=nn.Embedding(33,encoder_dim)
        self.sensor_embedding=nn.Embedding(2,encoder_dim)
        self.queries=nn.Parameter(torch.empty(4,encoder_dim));nn.init.normal_(self.queries,std=.02)
        self.point_attention=nn.MultiheadAttention(encoder_dim,num_heads,batch_first=True,dropout=0.)
        self.output_projection=nn.Linear(encoder_dim,output_dim)

    def forward(self,tactile):
        if tactile.ndim==5 and tuple(tactile.shape[1:])==(2,1,3,11):
            tactile=tactile.reshape(len(tactile),2,33)  # Original lossless packing only.
        if tactile.ndim!=3 or tuple(tactile.shape[1:])!=(2,33):
            raise ValueError('Dex3 point input must contain exactly the original66 taxels, not Wuji1536')
        if not torch.is_floating_point(tactile) or not torch.isfinite(tactile).all() or (tactile<0).any() or (tactile>1).any():
            raise ValueError('Dex3 input must retain already-normalized finite contact depths in[0,1]')
        b=len(tactile);dtype=self.output_projection.weight.dtype
        points=self.point_mlp(tactile.to(dtype).reshape(b*2,33,1))
        ids=torch.arange(33,device=points.device)
        hands=torch.arange(2,device=points.device).repeat(b)
        points=points+self.taxel_embedding(ids)[None]+self.sensor_embedding(hands)[:,None]
        queries=self.queries[None].expand(b*2,-1,-1)
        tokens,_=self.point_attention(queries,points,points,need_weights=False)
        return self.output_projection(tokens).reshape(b,8,-1)


# Original post-DiT constructors import this symbol; the isolated added profile
# injects this module without changing either original CNN source file.
TactileTokenEncoder=PointTactileTokenEncoder
