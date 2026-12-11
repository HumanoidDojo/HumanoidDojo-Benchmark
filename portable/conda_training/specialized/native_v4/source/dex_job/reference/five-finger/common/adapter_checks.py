import copy,torch
from pathlib import Path

def verify_adapter(encoder,fusion,tactile,present,path):
    enc=copy.deepcopy(encoder).cpu().float().eval();f=copy.deepcopy(fusion).cpu().float().eval()
    touch=tactile.detach().cpu().float();mask=present.detach().cpu().bool()
    h=torch.randn(touch.shape[0],4,f.cross_attn.embed_dim,generator=torch.Generator().manual_seed(440))
    with torch.no_grad():
        real=f(h,enc(touch),mask);zero=f(h,enc(torch.zeros_like(touch)),mask)
        missing=f(h,enc(touch),torch.zeros_like(mask))
        assert torch.equal(h,missing)
        delta=float((real-zero).abs().max());assert delta>0,delta
    state={'encoder':{k:v.detach().cpu().clone() for k,v in encoder.state_dict().items()},'fusion':{k:v.detach().cpu().clone() for k,v in fusion.state_dict().items()}}
    torch.save(state,path);loaded=torch.load(path,weights_only=True,map_location='cpu')
    enc.load_state_dict(loaded['encoder'],strict=True);f.load_state_dict(loaded['fusion'],strict=True)
    with torch.no_grad():again=f(h,enc(touch),mask)
    assert torch.equal(real,again)
    return dict(stage='post_dit',fp32_real_zero_delta=delta,all_missing_identity=True,strict_adapter_roundtrip=True,query_dim=f.cross_attn.embed_dim,tactile_dim=f.cross_attn.kdim,heads=8,tactile_dropout=0.0)
