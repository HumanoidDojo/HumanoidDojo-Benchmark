"""Xiaomi native SONIC training loss, FusedAdam update, strict reload and inference."""
import copy,hashlib,importlib.util,json,os,shutil,sys,time
from pathlib import Path
import torch
from data_view import create
O=Path('/output');mode=sys.argv[2];started=time.time();torch.manual_seed(42);torch.set_num_threads(2)
def write(n,v):(O/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
source=O/'source';shutil.copytree('/source',source)
patched=[]
for rel in ['mibot/models/VLA/XR1.py','mibot/data/collate/custom_collate.py']:
 p=source/rel;s=p.read_text();assert s.count('"Qwen/Qwen3-VL-4B-Instruct"')==1
 p.write_text(s.replace('"Qwen/Qwen3-VL-4B-Instruct"','"/qwen"'));patched.append(dict(path=rel,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
sys.path.insert(0,str(source));write('source-overlay.json',dict(patches='explicit local Qwen model configuration/tokenizer',files=patched))
from mibot.models import MIMODEL
from mibot.data.datasets.sonic_json_dataset import SonicJsonDataset
from mibot.data.collate.custom_collate import CustomCollate
from omegaconf import OmegaConf
import pyarrow.parquet as pq
view=create('/data',O/'view');converter=load('sonic_converter',source/'scripts/data/locomanilab_sonic_to_xr1_json.py');stats=load('sonic_stats',source/'scripts/data/compute_xr1_stats.py')
episodes=O/'episodes';episodes.mkdir();task=json.loads((view/'meta/tasks.jsonl').read_text().splitlines()[0])['task'];info=json.loads((view/'meta/info.json').read_text())
assert info['fps']==30
for p in sorted((view/'data').rglob('*.parquet')):
 index=int(p.stem.split('_')[-1]);video=view/info['video_path'].format(episode_index=index,episode_chunk=index//1000,video_key='observation.images.ego_view')
 payload=converter.convert_episode(p,video,task);(episodes/(p.stem+'.json')).write_text(json.dumps(payload,allow_nan=False))
mean,std,q01,q99,frames,count=stats.accumulate(episodes,30);assert count==50
params=dict(max_steps=3,train_datasets=dict(paths=[str(episodes)],batch_size=1,action_length=30,mean=mean.tolist(),std=std.tolist(),q01=q01.tolist(),q99=q99.tolist()))
write('normalization.json',params);ds=SonicJsonDataset(params);collator=CustomCollate()
# Bind deterministic real frames while retaining the native data and normalization path.
def sample(frame):
 ds.samples=[dict(file=str(episodes/'episode_000000.json'),frame_index=frame)]
 return ds[0]
batch=collator([sample(100)]);assert batch['action'].shape==(1,30,80) and batch['state'].shape==(1,1,60)
assert not batch['action_mask'][...,78:].any()
write('data.json',dict(status='passed',dataset='Dataset.v4',task='H01',episodes=count,frames=frames,fps=30,state_dim=43,action_dim=78,model_state_dim=60,model_action_dim=80,sample_shapes={k:list(v.shape) for k,v in batch.items() if torch.is_tensor(v)}))
if mode=='convert':raise SystemExit(0)
cfg=OmegaConf.to_container(OmegaConf.load(source/'configs/model/posttrain_sonic.yaml'),resolve=False)['model']
cfg['params']['pretrained']='/weights/model_states_sonic80.pt' if mode=='train' else '/checkpoint/model_states.pt'
runner=MIMODEL.build(cfg);runner.configure_model();runner=runner.cuda();model=runner.model
write('model-config.json',cfg)
def cuda(b):return {k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items()}
if mode=='train':
 sys.path.insert(0,'/adam');import fused_adam
 from deepspeed.ops.op_builder import FusedAdamBuilder
 FusedAdamBuilder.load=lambda self,verbose=True:fused_adam
 optcfg=OmegaConf.to_container(OmegaConf.load(source/'configs/trainer/deepspeed.yaml'),resolve=False)['trainer']['optimizer'];optcfg['params']['lr']=2e-5
 opt=runner.build_optimizer(optcfg,runner.named_parameters());model.train()
 name,probe=[(n,p) for n,p in model.named_parameters() if p.requires_grad and 0<p.numel()<100000 and 'action_output_layer' in n][-1];before=probe.detach().float().cpu().clone()
 loss_dict=model(cuda(batch),return_loss=True);loss=loss_dict['loss'];assert torch.isfinite(loss);loss.backward()
 grad=float(torch.nn.utils.clip_grad_norm_(runner.parameters(),1.0));assert grad>0 and torch.isfinite(torch.tensor(grad));opt.step();opt.zero_grad()
 delta=float((probe.detach().float().cpu()-before).abs().max());assert delta>0
 target=O/'checkpoint';target.mkdir();torch.save({'module':{k:v.detach().cpu() for k,v in runner.state_dict().items()}},target/'model_states.pt')
 shutil.copyfile(O/'normalization.json',target/'normalization.json');shutil.copyfile(O/'model-config.json',target/'model-config.json')
 write('training.json',dict(status='passed',optimizer_updates=1,loss=float(loss.detach()),gradient_norm=grad,parameter_max_delta=delta,probe=name,optimizer=optcfg,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),checkpoint='checkpoint/model_states.pt',elapsed_seconds=time.time()-started,formal_baseline=False))
else:
 model.eval();checks=[]
 for frame in [100,200]:
  item=sample(frame)
  # Remove the training-only state/action/score dialogue turns, keeping image and task.
  messages=item['messages'][:-2]
  inp=collator.processor.apply_chat_template(messages,tokenize=True,return_dict=True,return_tensors='pt',do_resize=False)
  inp=dict(inp);inp['state']=item['state'].unsqueeze(0);inp['action']=torch.zeros(1,30,80);inp['action_mask']=item['action_mask'].unsqueeze(0);inp['prefix_length']=0
  with torch.inference_mode():action=model.generate(cuda(inp))
  assert action.shape==(1,30,80) and torch.isfinite(action).all()
  physical=action.detach().float().cpu().numpy()[...,:78]*(std[None,:,:78]+1e-6)+mean[None,:,:78]
  import numpy as np
  assert np.isfinite(physical).all();checks.append(dict(frame=frame,padded_shape=list(action.shape),action_shape=list(physical.shape),finite=True))
 write('reload.json',dict(status='passed',strict_loading=True,predictions=checks,elapsed_seconds=time.time()-started,closed_loop='not_run'))
