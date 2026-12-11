"""Native Xiaomi XR-1 Dex3 tactile inference with the saved training extension."""
from pathlib import Path
import json,sys,time,os
import numpy as np
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
class XiaomiPolicy:
 horizon=30
 def __init__(self):
  import torch,yaml
  sys.path[:0]=[str(ROOT/'source'),str(ROOT/'model/runtime_contract/common')]
  from mibot.models import MIMODEL
  from transformers import AutoProcessor
  import tactile_native
  self.torch=torch;torch.set_num_threads(4)
  spec=json.loads((ROOT/'model/final_model/model_config.json').read_text());assert (spec['state'],spec['action'],spec['fps'],spec['horizon'],spec['steps'],spec['tactile'])==(46,78,30,30,40000,True)
  cfg=yaml.safe_load((ROOT/'model/effective_config.yaml').read_text())['model']['params']['model']
  # Every persistent tensor is strictly restored below; skip unused VLM random initialization.
  from transformers.modeling_utils import no_init_weights
  with no_init_weights():self.model=MIMODEL.build(cfg).to(torch.bfloat16)
  saved=torch.load(ROOT/'model/final_model/model_states.pt',map_location='cpu',mmap=True,weights_only=True);weights=saved['module'];assert all(k.startswith('model.') for k in weights)
  assert len(weights)==1153 and any(k.startswith('model.tactile_encoder.') for k in weights)
  self.model.load_state_dict({k.removeprefix('model.'):v for k,v in weights.items()},strict=True);del saved,weights
  self.model.eval().requires_grad_(False).to('cuda:0')
  self.processor=AutoProcessor.from_pretrained('Qwen/Qwen3-VL-4B-Instruct',local_files_only=True);self.processor.tokenizer.padding_side='right'
  stats=json.loads((ROOT/'model/final_model/normalization.json').read_text());self.mean=torch.tensor(stats['mean'],device='cuda');self.std=torch.tensor(stats['std'],device='cuda');self.q01=np.asarray(stats['q01'],np.float32);self.q99=np.asarray(stats['q99'],np.float32)
  assert tuple(self.mean.shape)==(30,78) and self.q01.shape==(46,)
  prompts=[json.loads(x)['task'] for x in (ROOT/'model/input_meta/tasks.jsonl').read_text().splitlines()];self.prompt=prompts[3];assert self.prompt==json.loads((ROOT/'tasks.json').read_text())['R06']['prompt']
  self.metadata=dict(model='Xiaomi XR-1 Dex3 with TAC',step=40000,horizon=30,state_dim=46,action_dim=78,action_hz=30,tactile=True,tactile_shape=[2,1,3,11],precision='bfloat16',flow_steps=self.model.num_steps,attention='torch_sdpa',strict_weight_load=True,tensors=1153,normalization='training state quantiles and per-step action mean/std')
 def infer(self,rgb,state,tactile,enabled=True):
  from PIL import Image
  from mibot.utils.io import resize_image,normalize_quantile
  t=self.torch;tactile=np.asarray(tactile,np.float32)
  assert rgb.shape==(480,640,3) and state.shape==(46,) and tactile.shape==(2,1,3,11) and np.isfinite(tactile).all() and tactile.min()>=0 and tactile.max()<=1
  image=resize_image(Image.fromarray(rgb),factor=32,max_pixels=160000)
  messages=[{'role':'user','content':[{'type':'text','text':'The following observations are captured from multiple views.\n# Ego View\n'},{'type':'image','image':image},{'type':'text','text':f'\nGenerate robot actions for the task:\n{self.prompt} /no_cot'}]},{'role':'assistant','content':[{'type':'text','text':'<cot></cot>'}]}]
  batch=self.processor.apply_chat_template([messages],tokenize=True,return_dict=True,return_tensors='pt',padding=True,images_kwargs={'do_resize':False});batch={k:v.to('cuda') if t.is_tensor(v) else v for k,v in dict(batch).items()}
  state=normalize_quantile(state[None],self.q01[None],self.q99[None]);batch.update(state=t.from_numpy(state)[None].to('cuda'),action=t.zeros((1,30,78),device='cuda',dtype=t.bfloat16),action_mask=t.ones((1,30,78),device='cuda',dtype=t.bfloat16),tactile=t.from_numpy(tactile[None]).to('cuda'),tactile_frame_index=t.zeros(1,device='cuda',dtype=t.int64),tactile_enabled=t.tensor([enabled],device='cuda',dtype=t.bool))
  with t.inference_mode():
   before=self.model.tactile_fusion.calls;raw=self.model.generate(batch);assert self.model.tactile_fusion.calls-before==self.model.num_steps
   result=(raw*(self.std+1e-6)+self.mean)[0].float().cpu().numpy()
  assert result.shape==(30,78) and np.isfinite(result).all()
  return result

def main():
 import argparse
 from common import atomic_npz,write_json,validate_observation
 from trial_plan import seed_generators
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();start=time.monotonic();policy=XiaomiPolicy();write_json(a.run/'policy_ready.json',dict(**policy.metadata,load_seconds=time.monotonic()-start));last=None;stamp=None;seeded=None
 while not (a.run/'stop').exists():
  path=a.run/'observation.npz'
  if not path.exists():time.sleep(.002);continue
  current=path.stat().st_mtime_ns
  if current==stamp:time.sleep(.002);continue
  with np.load(path,allow_pickle=False) as z:
   epoch=str(z['epoch']);ident=int(z['request_id']);frame=int(z['frame']);rgb=z['rgb'].copy();state=z['state'].copy();tactile=z['tactile'].copy();seed=int(z['seed']) if 'seed' in z else None;camera_s=float(z['camera_s'])
  stamp=current
  if (epoch,ident)==last:continue
  validate_observation(rgb,state)
  if ident<0:policy.infer(rgb,state,tactile);last=(epoch,ident);continue
  if seeded!=epoch:
   assert seed is not None;seed_generators(seed,policy.torch);seeded=epoch
  started=time.monotonic();action=policy.infer(rgb,state,tactile);elapsed=time.monotonic()-started
  atomic_npz(a.run/'prediction.npz',epoch=epoch,request_id=ident,frame=frame,action=action,inference_s=elapsed,camera_s=camera_s)
  print(json.dumps(dict(epoch=epoch,request_id=ident,frame=frame,inference_s=elapsed,tactile_input=True,tactile_max=float(tactile.max()))),flush=True);last=(epoch,ident)
if __name__=='__main__':main()
