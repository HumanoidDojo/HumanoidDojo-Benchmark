"""FastWAM native optimizer and action inference on real H01 V4 data."""
import hashlib,json,math,os,shutil,sys,time
from pathlib import Path
import numpy as np
import torch
from hydra import compose,initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.misc import register_work_dir
from fastwam.utils.pytorch_utils import set_global_seed
from fastwam.trainer import Wan22Trainer
O=Path('/output');mode=sys.argv[2];rank=int(os.environ.get('RANK','0'));started=time.time()
def write(n,v):(O/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
view=O/'view'
if rank==0:
 from data_view import create
 create('/data',view)
 (O/'view.ready').touch()
else:
 while not (O/'view.ready').exists():time.sleep(1)
register_default_resolvers();register_work_dir(O);set_global_seed(42)
overrides=['task=custom_1cam_1e-4','output_dir=/output','wandb.enabled=false','model.model_id=/foundation','model.tokenizer_model_id=/foundation','model.redirect_common_files=false','model.action_dit_pretrained_path=/action-weights/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt','max_steps=1','batch_size=1','gradient_accumulation_steps=1','save_every=0','+save_training_state=false','eval_every=0','log_every=1','num_workers=0','+data.train.optimize_input_pipeline=true','+data.train.video_backend=pyav','data.train.dataset_dirs=[/output/view]','data.train.text_embedding_cache_dir=/text-cache','seed=42','resume=null']
with initialize_config_dir(version_base='1.3',config_dir='/source/configs'):cfg=compose(config_name='train',overrides=overrides)
if rank==0:OmegaConf.save(cfg,O/'config.yaml')
ds=instantiate(cfg.data.train);raw=ds[100]
assert raw['action'].shape==(32,78) and raw['proprio'].shape==(32,43)
if rank==0:write('data.json',dict(status='passed',dataset='Dataset.v4',task='H01',episodes=50,fps=50,sample_shapes={k:list(v.shape) for k,v in raw.items() if torch.is_tensor(v)}))
if mode=='convert':raise SystemExit(0)
model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda:'+str(os.environ.get('LOCAL_RANK','0')))
if mode=='train':
 class Recorded(Wan22Trainer):
  def _wandb_log(self,payload):
   if self.accelerator.is_main_process:
    with (O/'steps.jsonl').open('a') as f:f.write(json.dumps(payload)+'\n')
   return super()._wandb_log(payload)
 trainer=Recorded(cfg=cfg,model=model,train_dataset=torch.utils.data.Subset(ds,list(range(100,108))),val_dataset=None)
 name,probe=[(n,p) for n,p in model.action_expert.named_parameters() if p.requires_grad and p.numel()<100000][-1];before=probe.detach().float().cpu().clone()
 trainer.train();delta=float((probe.detach().float().cpu()-before).abs().max());assert trainer.global_step==1 and delta>0
 trainer.save_checkpoint()
 if rank==0:
  steps=[json.loads(x) for x in (O/'steps.jsonl').read_text().splitlines()];assert all(math.isfinite(x['train/loss']) for x in steps)
  write('training.json',dict(status='passed',optimizer_updates=1,parameter_max_delta=delta,probe=name,steps=steps,world_size=trainer.accelerator.num_processes,checkpoint='checkpoints/weights/step_000001.pt',elapsed_seconds=time.time()-started,formal_baseline=False))
else:
 ckpt=torch.load('/checkpoint/step_000001.pt',map_location='cpu',weights_only=False,mmap=True)
 model.mot.load_state_dict(ckpt['mot'],strict=True)
 if model.proprio_encoder is not None:model.proprio_encoder.load_state_dict(ckpt['proprio_encoder'],strict=True)
 assert ckpt['step']==1
 del ckpt;model.eval();checks=[]
 for index in [100,200]:
  sample=ds[index]
  result=model.infer_action(prompt=None,input_image=sample['video'][:,0],action_horizon=32,proprio=sample['proprio'][0],context=sample['context'],context_mask=sample['context_mask'],num_inference_steps=20,seed=42)
  action=result['action'];assert action.shape[-2:]==(32,78) and np.isfinite(np.asarray(action.cpu() if torch.is_tensor(action) else action)).all()
  checks.append(dict(frame=index,shape=list(action.shape),finite=True))
 write('reload.json',dict(status='passed',strict_load=True,predictions=checks,elapsed_seconds=time.time()-started,closed_loop='not_run'))
