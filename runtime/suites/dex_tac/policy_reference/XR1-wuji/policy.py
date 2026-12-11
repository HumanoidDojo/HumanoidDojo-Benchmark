"""Exact Beijing XR-1 40k inference, preserving trained parameter precision."""
import argparse,json,sys,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from common import CODE,HERE,TASKS,atomic_npz,write_json,validate_observation
sys.path[:0]=[str(CODE/'source'),str(CODE)]

class DexPolicy:
 def __init__(self,model_dir,task,device='cuda:0'):
  import torch,draccus
  from accelerate import init_empty_weights
  from safetensors import safe_open
  from transformers import AutoTokenizer,PaliGemmaConfig,PaliGemmaForConditionalGeneration
  from lerobot.common.policies.xr1.configuration_xr1_stage2 import Xr1Stage2Config
  from lerobot.common.policies.xr1.modeling_xr1_stage2 import Xr1Stage2Policy
  from tactile_token_encoder import TactileTokenEncoder
  self.torch=torch;self.device=device;self.model_dir=Path(model_dir);self.prompt=TASKS[task]['prompt']
  training=json.loads((self.model_dir/'config.json').read_text());self.tactile=training['use_tactile']
  assert (training['fps'],training['horizon'],training['state_dim'],training['action_dim'])==(50,30,72,104)
  raw=json.loads((self.model_dir/'pretrained_model/config.json').read_text());raw.pop('type',None)
  cfg=draccus.decode(Xr1Stage2Config,raw)
  assert (cfg.max_state_dim,cfg.max_action_dim,cfg.n_action_steps,cfg.num_steps,cfg.stage1_supervised)==(72,104,30,10,False)
  tokenizer=AutoTokenizer.from_pretrained(HERE/'processor',local_files_only=True)
  backbone=PaliGemmaConfig.from_pretrained(HERE/'processor',local_files_only=True)
  torch.manual_seed(training['seed']);torch.set_num_threads(4)
  torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
  with init_empty_weights(),patch.object(AutoTokenizer,'from_pretrained',return_value=tokenizer),patch.object(PaliGemmaForConditionalGeneration,'from_pretrained',side_effect=lambda *a,**k:PaliGemmaForConditionalGeneration(backbone)):
   self.model=Xr1Stage2Policy(cfg)
   self.model.stage2_model.use_tactile=self.tactile
   if self.tactile:
    self.model.stage2_model.tactile_encoder=TactileTokenEncoder(num_sites=2,output_dim=2048,grid_size=2)
    from bench2dex_fusion import install
    install(self.model,'xr1')
  self.model.stage2_model.paligemma_with_expert.paligemma.tie_weights()
  target=self.model.state_dict();mapping={};tensors={}
  with safe_open(str(self.model_dir/'pretrained_model/model.safetensors'),framework='pt',device='cpu') as src:
   keys=set(src.keys())
   for name,tensor in target.items():
    source=name
    if source not in keys and name.endswith('.model.embed_tokens.weight'):source=name.replace('.model.embed_tokens.weight','.lm_head.weight')
    if source not in keys and name.endswith('.lm_head.weight'):source=name.replace('.lm_head.weight','.model.embed_tokens.weight')
    if source not in keys:raise ValueError('Missing checkpoint tensor '+name)
    value=src.get_tensor(source)
    if value.shape!=tensor.shape:raise ValueError('Shape mismatch '+name)
    tensors[name]=value;mapping[name]=source
   if keys-set(mapping.values()):raise ValueError('Unexpected checkpoint tensors')
   aliases=[k for k in keys if k.endswith('.paligemma.language_model.model.embed_tokens.weight')]
   for k in aliases:
    other=k.replace('.model.embed_tokens.weight','.lm_head.weight')
    if other in keys and not torch.equal(tensors[k],tensors[other]):raise ValueError('Tied training weights disagree')
   self.model.load_state_dict(tensors,strict=True,assign=True)
  self.model.stage2_model.paligemma_with_expert.paligemma.tie_weights()
  if any(t.is_meta for t in (*self.model.parameters(),*self.model.buffers())):raise ValueError('Unloaded meta tensors')
  expected=torch.float32 if self.tactile else torch.bfloat16
  if any(p.dtype!=expected for p in self.model.parameters()):raise ValueError('Training parameter precision mismatch')
  self.model.eval().requires_grad_(False).to(device)
  self.stats={k:{n:torch.tensor(v,dtype=torch.float32,device=device) for n,v in d.items()} for k,d in json.loads((self.model_dir/'stats.json').read_text()).items()}
  for k in ['state','action']:
   if not torch.all(self.stats[k]['std']>=1e-6):raise ValueError('Invalid training std')
  if self.tactile:self.valid=np.asarray(json.loads((self.model_dir/'tactile_contract.json').read_text())['valid_mask'],bool)
  self.load_report=dict(fusion='bench2dex_postdit_pre_action_projection',strict=True,checkpoint_tensors=len(keys),parameter_dtype=str(expected),nonpersistent_buffers={n:str(b.dtype) for n,b in self.model.named_buffers()},horizon=30,flow_steps=10,policy_hz=50)

 def infer(self,rgb,state,tactile=None,noise=None):
  torch=self.torch;state=validate_observation(rgb,state)
  s=torch.from_numpy(state.copy()).to(self.device)
  batch={'observation.state':((s-self.stats['state']['mean'])/self.stats['state']['std'])[None],
   'observation.images.image_0':torch.from_numpy(rgb.copy()).to(self.device).permute(2,0,1)[None].float()/255,'task':[self.prompt]}
  extra={}
  if self.tactile:
   tac=np.asarray(tactile)
   if tac.dtype!=np.float32 or tac.shape!=(2,1,24,32) or not np.isfinite(tac).all() or (tac<0).any() or (tac>1).any() or (tac[:,0][~self.valid]!=0).any():raise ValueError('Expected synchronized normalized FP32 TacMap [2,1,24,32]')
   extra=dict(tactile=torch.from_numpy(tac.copy())[None].to(self.device),tactile_present=torch.ones((1,2),dtype=torch.bool,device=self.device))
  # AMP cache disabled to keep original FP32 tactile model within a 24GB GPU.
  # This affects caching only; original parameters and BF16 arithmetic are preserved.
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
   images,masks=self.model.prepare_images(batch);tokens,tm=self.model.prepare_language(batch);s=self.model.prepare_state(batch)
   normalized=self.model.stage2_model.sample_actions_no_latent_token(images,masks,tokens,tm,s,noise=noise,**extra)
   action=(normalized[0].float()*self.stats['action']['std']+self.stats['action']['mean']).cpu().numpy()
  if action.shape!=(30,104) or not np.isfinite(action).all():raise ValueError('Invalid XR1 action chunk')
  return action

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--task',choices=TASKS,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--run',type=Path);p.add_argument('--input',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
 if bool(a.run)==bool(a.input) or (a.input and not a.output):p.error('Choose --run or --input with --output')
 policy=DexPolicy(a.model_dir,a.task,a.device)
 if a.input:
  with np.load(a.input,allow_pickle=False) as z:rgb,state,tactile=z['rgb'].copy(),z['state'].copy(),z['tactile'].copy() if 'tactile' in z else None
  times=[]
  for _ in range(3):
   t=time.monotonic();action=policy.infer(rgb,state,tactile);times.append(time.monotonic()-t)
  atomic_npz(a.output,action=action,inference_seconds=np.array(times));print(json.dumps(dict(shape=list(action.shape),finite=True,inference_seconds=times,load=policy.load_report)),flush=True);return
 write_json(a.run/'policy_ready.json',dict(model=str(a.model_dir),step=40000,action_dim=104,state_dim=72,prompt=policy.prompt,**policy.load_report))
 last=None;stamp=None;seeded_epoch=None
 while not (a.run/'stop').exists():
  path=a.run/'observation.npz'
  if not path.exists():time.sleep(.005);continue
  current_stamp=path.stat().st_mtime_ns
  if current_stamp==stamp:time.sleep(.002);continue
  with np.load(path,allow_pickle=False) as z:
   ident,epoch,frame=int(z['request_id']),str(z['epoch']),int(z['frame'])
   rgb,state=z['rgb'].copy(),z['state'].copy();tactile=z['tactile'].copy() if 'tactile' in z else None
   seed=int(z['seed']) if 'seed' in z else None;camera_s=float(z['camera_s']) if 'camera_s' in z else 0.
  stamp=current_stamp
  if (epoch,ident)==last:time.sleep(.002);continue
  if ident<0:
   for _ in range(2):policy.infer(rgb,state,tactile)
   print('Warmed original XR1 sampler before reseeding formal trial.',flush=True);last=(epoch,ident);continue
  if epoch!=seeded_epoch:
   if seed is None:raise ValueError('Live trial requires explicit seed')
   from trial_plan import seed_generators
   seed_generators(seed,policy.torch);seeded_epoch=epoch
   print(json.dumps(dict(event='trial_seed',epoch=epoch,seed=seed)),flush=True)
  t=time.monotonic();action=policy.infer(rgb,state,tactile);elapsed=time.monotonic()-t
  atomic_npz(a.run/'prediction.npz',request_id=ident,epoch=epoch,frame=frame,action=action,inference_s=elapsed,camera_s=camera_s)
  print(json.dumps(dict(epoch=epoch,request_id=ident,frame=frame,inference_s=elapsed,rtc=False)),flush=True);last=(epoch,ident)
if __name__=='__main__':
 try:main()
 except KeyboardInterrupt:print('XR1 policy stopped.',flush=True)
