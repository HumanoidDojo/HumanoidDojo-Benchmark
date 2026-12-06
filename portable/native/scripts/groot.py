"""One native GR00T H01 update and separate-process reload/inference acceptance."""
import copy,gc,hashlib,json,math,shutil,time
from pathlib import Path
import torch
from transformers import TrainerCallback,TrainingArguments,set_seed
from gr00t.configs.base_config import get_default_config
from gr00t.model import MODEL_REGISTRY
from gr00t.experiment.trainer import Gr00tTrainer
from gr00t.data.stats import generate_stats
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.types import EmbodimentTag
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
import sys
mode=sys.argv[2]
O=Path('/output');started=time.time();set_seed(42);torch.set_num_threads(2)
def write(n,v):(O/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
view=O/'view';shutil.copytree('/data',view)
if (view/'meta/stats.json').exists():(view/'meta/stats.json').rename(view/'meta/source-stats.json')
generate_stats(view)
base=O/'base';base.mkdir()
origin=Path('/weights') if mode=='train' else Path('/checkpoint')
for p in origin.iterdir():
 if p.is_file() and p.name in ['config.json','processor_config.json','model.safetensors.index.json','embodiment_id.json','statistics.json']:
  shutil.copyfile(p,base/p.name)
 elif p.is_file() and p.suffix=='.safetensors':(base/p.name).symlink_to(p)
config=json.loads((base/'config.json').read_text());config['model_name']='/nvidia/Cosmos-Reason2-2B';(base/'config.json').write_text(json.dumps(config))
c=get_default_config().load_dict({'data':{'download_cache':False,'datasets':[{'dataset_paths':[str(view)],'mix_ratio':1.0,'embodiment_tag':'unitree_g1_sonic'}]}})
c.load_config_path=None;m=c.model
m.model_name='/nvidia/Cosmos-Reason2-2B';m.tune_llm=True;m.tune_visual=True;m.tune_projector=True;m.tune_diffusion_model=True;m.tune_vlln=True
m.action_horizon=64;m.num_inference_timesteps=4;m.max_state_dim=m.max_action_dim=132
m.load_bf16=False;m.backbone_trainable_params_fp32=True
c.data.modality_configs={'unitree_g1_sonic':MODALITY_CONFIGS['unitree_g1_sonic']}
c.data.override_pretraining_statistics=True;c.data.seed=42;c.data.shard_size=1024;c.data.episode_sampling_rate=1.0
t=c.training;t.output_dir=str(O/'train');t.start_from_checkpoint=str(base);t.num_gpus=1;t.global_batch_size=1;t.max_steps=1;t.optim='adamw_torch';t.learning_rate=1e-4;t.warmup_ratio=0;t.dataloader_num_workers=0;t.use_wandb=False;t.transformers_local_files_only=True;t.transformers_trust_remote_code=False
t.gradient_checkpointing=True
c.save(O/'config.yaml');(O/'pipeline').mkdir()
pipeline=MODEL_REGISTRY.get(type(c.model))(c,O/'pipeline');pipeline.setup();model=pipeline.return_model();dataset,_=pipeline.return_dataset();single=dataset.datasets[0]
def batch(index):return pipeline.return_collator()([single.get_datapoint(single.episode_loader[0],index)])
b=batch(100);assert b['inputs']['action'].shape[-1]==132
write('sample.json',{'shapes':{k:list(v.shape) for k,v in b['inputs'].items() if torch.is_tensor(v)},'dataset':'Dataset.v4','task':'H01','episodes':50,'fps':50})
if mode=='train':
 class Fixed(torch.utils.data.IterableDataset):
  def __iter__(self):
   while True:yield copy.deepcopy(b)
 class Health(TrainerCallback):
  def on_train_begin(self,args,state,control,model=None,**kw):
   self.p=model.action_head.action_decoder.layer2.b;self.before=self.p.detach().float().cpu().clone()
  def on_log(self,args,state,control,logs=None,**kw):
   if logs and 'loss' in logs:
    assert math.isfinite(logs['loss']);print('TRAIN_PROGRESS',logs,flush=True)
  def on_train_end(self,args,state,control,**kw):
   self.delta=float((self.p.detach().float().cpu()-self.before).abs().max());assert state.global_step==1 and self.delta>0
 health=Health()
 args=TrainingArguments(output_dir=str(O/'train'),max_steps=1,per_device_train_batch_size=1,gradient_accumulation_steps=1,learning_rate=1e-4,lr_scheduler_type='constant',warmup_ratio=0,max_grad_norm=.8,logging_steps=1,save_strategy='no',bf16=True,tf32=True,gradient_checkpointing=True,optim='adamw_torch',dataloader_num_workers=0,report_to='none',seed=42,remove_unused_columns=False)
 trainer=Gr00tTrainer(model=model,args=args,train_dataset=Fixed(),data_collator=lambda xs:copy.deepcopy(xs[0]));trainer.add_callback(health);trainer.train()
 target=O/'checkpoint';trainer.save_model(str(target));pipeline.processor.save_pretrained(target)
 files=[{'path':p.name,'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(target.iterdir()) if p.is_file()]
 write('training.json',dict(status='passed',optimizer_updates=trainer.state.global_step,parameter_max_delta=health.delta,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),loss_history=trainer.state.log_history,checkpoint_files=files,elapsed_seconds=time.time()-started,formal_baseline=False))
else:
 model=model.cuda().eval();checks=[]
 for index in [100,200]:
  inputs=batch(index)['inputs'];inputs.pop('action',None);inputs.pop('action_mask',None)
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):result=model.get_action(inputs)
  pred=result['action_pred'];assert pred.shape==(1,model.config.action_horizon,132) and torch.isfinite(pred).all()
  import numpy as np
  original=extract_step_data(single.episode_loader[0],index,MODALITY_CONFIGS['unitree_g1_sonic'],EmbodimentTag('unitree_g1_sonic'),allow_padding=True)
  decoded=pipeline.processor.decode_action(pred.float().cpu().numpy(),EmbodimentTag('unitree_g1_sonic'),state={k:np.expand_dims(v,0) for k,v in original.states.items()})
  physical=np.concatenate([decoded[k] for k in MODALITY_CONFIGS['unitree_g1_sonic']['action'].modality_keys],axis=-1)
  assert physical.shape==(1,40,78) and np.isfinite(physical).all()
  checks.append({'frame':index,'padded_shape':list(pred.shape),'action_shape':list(physical.shape),'finite':True})
 write('reload.json',dict(status='passed',predictions=checks,checkpoint_files=[{'path':p.name,'sha256':sha(p)} for p in sorted(Path('/checkpoint').glob('*.safetensors'))],elapsed_seconds=time.time()-started,closed_loop='not_run'))
