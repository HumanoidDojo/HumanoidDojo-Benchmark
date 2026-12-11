"""Instrument the real policy encoder and compare against byte-identical upstream."""
from pathlib import Path
import copy,hashlib,importlib.util,torch
UPSTREAM=Path(__file__).resolve().parent/'tacmap_update/upstream_tactile_token_encoder.py'
class PrecisionProbe:
 def __init__(self,encoder,width):
  self.encoder=encoder;self.width=width;self.rows=[];self.ops={};self.handles=[]
  def conv(name):
   def hook(m,args,out):
    assert m.weight.dtype==torch.float32,(name,m.weight.dtype)
    assert out.dtype==torch.bfloat16,(name,out.dtype)
    self.ops[name]={'weight':str(m.weight.dtype),'output':str(out.dtype)}
   return hook
  def output(m,args,out):
   x=args[0];assert x.dtype==torch.float32 and x.shape[1:]==(2,1,24,32),(x.dtype,x.shape)
   assert out.dtype==torch.float32 and out.shape==(len(x),8,width),(out.dtype,out.shape)
   assert torch.isfinite(out).all()
   self.rows.append({'input':str(x.dtype),'input_shape':list(x.shape),'output':str(out.dtype),'output_shape':list(out.shape),'operators':dict(self.ops),'autocast_dtype':str(torch.get_autocast_dtype('cuda'))})
  self.handles=[encoder.shared_cnn[0].register_forward_hook(conv('conv')),encoder.output_projection.register_forward_hook(conv('projection')),encoder.register_forward_hook(output)]
 def finish(self,x):
  for h in self.handles:h.remove()
  assert self.rows
  spec=importlib.util.spec_from_file_location('pinned_bench2dex_encoder',UPSTREAM);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  actual_source=Path(__import__(self.encoder.__class__.__module__,fromlist=['x']).__file__)
  assert actual_source.read_bytes()==UPSTREAM.read_bytes()
  device=x.device;x=x[:2].detach().float()
  reference=mod.TactileTokenEncoder(num_sites=2,output_dim=self.width,grid_size=2).to(device);reference.load_state_dict(self.encoder.state_dict(),strict=True)
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   expected=reference(x);actual=self.encoder(x)
  torch.testing.assert_close(actual,expected,rtol=0,atol=0)
  inference=copy.deepcopy(self.encoder).to(dtype=torch.bfloat16).eval();reference.to(dtype=torch.bfloat16).eval();inp=x.to(torch.bfloat16)
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
   a=inference(inp);b=reference(inp)
  assert a.dtype==torch.bfloat16 and a.shape==(len(inp),8,self.width) and torch.isfinite(a).all();torch.testing.assert_close(a,b,rtol=0,atol=0)
  return {'passed':True,'upstream_sha256':hashlib.sha256(UPSTREAM.read_bytes()).hexdigest(),'training_observed':self.rows,'training_bitwise_match':True,'inference_input_dtype':str(inp.dtype),'inference_weight_dtype':str(next(inference.parameters()).dtype),'inference_output_dtype':str(a.dtype),'inference_output_shape':list(a.shape),'inference_bitwise_match':True,'tf32':torch.backends.cuda.matmul.allow_tf32,'identity_preprocessing':True}
