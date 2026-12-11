"""Four-task Psi0: existing training pipeline with bounded smoke mode."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='offline',TOKENIZERS_PARALLELISM='false')
import argparse,json,sys,time,copy
from pathlib import Path
P=Path(__file__).resolve().parent;J=P.parent
sys.path.insert(0,str(J))
from precision_probe import PrecisionProbe
sys.path.insert(0,str(P/'code'));sys.path.insert(0,'/gaozt-test1/guoerxin/guobench/models/Psi0')
import numpy as np,torch
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
from psi.trainers.finetune import FinetuneTrainer
from psi.trainers.qwen3vl_mixin import PaddedCollatorForTogether
from psi.data.lerobot.compat import LeRobotDataset

def load_config(path):
 v=json.loads(Path(path).read_text())
 if v['model']['use_tactile']:
  from psi.config.train.finetune_wuji20_tactile_psi0_config import DynamicLaunchConfig
 else:
  from psi.config.train.finetune_wuji20_psi0_config import DynamicLaunchConfig
 return DynamicLaunchConfig.model_validate(v)

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--mode',choices=['validate','loader','smoke','step','train'],default='validate');a=p.parse_args();cfg=load_config(a.config);name=cfg.exp;fps=int(name.split('_')[-1][:-2]);tactile=cfg.model.use_tactile;do_update=a.mode=='step'
 if a.mode=='train':
  if os.environ.get('START_FORMAL_TRAINING')!='yes':raise RuntimeError('Explicit START_FORMAL_TRAINING=yes required')
  if Path(cfg.train.output_dir).exists() and os.environ.get('DEX_FRESH_OUTPUT')!=cfg.train.output_dir:raise FileExistsError('Use a fresh run output via deployment launcher')
  import train_wuji20
  from train_core import train
  from wuji20_runtime import report
  try:
   train(cfg);report(int(os.environ.get('RANK','0')),status='completed',latest_step=40000)
  except BaseException as error:
   report(int(os.environ.get('RANK','0')),status='failed',error=repr(error));raise
  return
 os.environ['PSI_SMOKE']='1';os.environ.setdefault('RANK','0')
 from wuji20_runtime import apply
 apply();torch.set_num_threads(2);torch.manual_seed(292285);start=time.time();rank=int(os.environ['RANK']);world=int(os.environ.get('WORLD_SIZE','1'));local=int(os.environ.get('LOCAL_RANK','0'))
 if a.mode=='validate':
  assert len(cfg.data.train_repo_ids)==4
  for repo in cfg.data.train_repo_ids:
   info=json.loads((Path(cfg.data.root_dir)/repo/'meta/info.json').read_text());assert info['fps']==fps and info['total_episodes']==50
   cfg.data.transform.repack.delta_timestamps(fps)
  print('CONFIG_PASS',name);return
 if a.mode=='loader':
  from transformers import AutoProcessor
  trainer=FinetuneTrainer.__new__(FinetuneTrainer);trainer.cfg=cfg;trainer.device=torch.device('cpu');trainer.vlm_processor=AutoProcessor.from_pretrained(cfg.model.model_name_or_path);trainer.tokenizer=trainer.vlm_processor.tokenizer
  train,val=trainer.create_datasets();dl,vl=trainer.create_dataloaders(train,val);it=iter(dl);b=next(it)
  assert b['actions'].shape==(16,64,104) and b['states'].shape==(16,1,72)
  if tactile:assert b['tactile'].shape==(16,2,1,24,32)
  it._shutdown_workers();report={'passed':True,'frames':len(train),'workers':dl.num_workers,'batch_size':16,'augmentation':True,'tactile':tactile}
 else:
  if world>1:
   import torch.distributed as dist
   dist.init_process_group('nccl')
  torch.cuda.set_device(local);device=f'cuda:{local}'
  cfg.train.train_batch_size=16 if do_update else 1;cfg.train.output_dir=str(J/'smoke'/name/f'rank{rank}');cfg.model.pooled_cache_path=str(Path(cfg.train.output_dir)/'clip.pt')
  trainer=FinetuneTrainer(cfg,device);trainer.init_models();model=trainer.model.to(device);model.train();model.vlm_model.eval();optimizer=trainer.create_optimizers()
  def forbidden_step(*args,**kwargs):raise RuntimeError('Optimizer updates forbidden in smoke mode')
  if not do_update:optimizer.step=forbidden_step
  if tactile:
   enc=list(model.action_header.tactile_encoder.parameters());ids={id(p) for g in optimizer.param_groups for p in g['params']};assert all(id(p) in ids for p in enc)
  if world>1:
   from torch.nn.parallel import DistributedDataParallel
   wrapped=DistributedDataParallel(model,device_ids=[local],find_unused_parameters=False)
  else:wrapped=model
  audit=json.loads((J/'data_audit.json').read_text())['rates'][str(fps)];samples=[];checks=[]
  for repo in cfg.data.train_repo_ids:
   task=repo.split('/')[0];ds=LeRobotDataset(repo,root=Path(cfg.data.root_dir)/repo,delta_timestamps=cfg.data.transform.repack.delta_timestamps(fps),video_backend='pyav')
   index=audit['samples'][task]['index'];raw=ds[index];f=cfg.data.transform.field(cfg.data.transform.repack(raw),no_aug=True)
   assert np.allclose(cfg.data.transform.field.reverse_call(f['actions']),f['raw_actions'],atol=1e-5)
   samples.append(cfg.data.transform.model(f,vlm_processor=trainer.vlm_processor,no_aug=True));checks.append({'task':task,'frames':len(ds),'sample':index,'last_action_shape':list(ds[len(ds)-1]['action'].shape)})
  collate=PaddedCollatorForTogether(trainer.tokenizer.model_max_length,trainer.tokenizer.pad_token_id)
  if world>1:chosen=[samples[rank%4]]
  else:chosen=samples
  if do_update:chosen=(chosen*16)[:16]
  batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in collate(chosen).items()};batch['instruction']=[s['instruction'] for s in chosen]
  precision=PrecisionProbe(model.action_header.tactile_encoder,1536) if tactile else None
  losses=[];gradients=[]
  for iteration in range(2):
   if iteration and tactile:batch['tactile_present'].zero_()
   with torch.autocast('cuda',dtype=torch.bfloat16):result=trainer.forward_and_loss(wrapped,batch)
   assert torch.isfinite(result['loss']);result['loss'].backward()
   trainable=[p for p in model.parameters() if p.requires_grad];assert all(p.grad is None or torch.isfinite(p.grad).all() for p in trainable)
   assert all(p.grad is None for p in model.vlm_model.parameters())
   if tactile:
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in enc)
    norm=sum(float(p.grad.float().norm()) for p in enc);assert norm>0 if iteration==0 else norm==0
   else:norm=None
   losses.append(float(result['loss']));gradients.append(norm)
   if do_update and iteration==0:
    probe=model.action_header.action_proj_out.linear.weight;before=probe.detach().clone()
    if tactile:encoder_before=enc[0].detach().clone()
    torch.nn.utils.clip_grad_norm_(model.action_header.parameters(),1.0);optimizer.step();assert (probe.detach()-before).abs().max()>0
    if tactile:assert (enc[0].detach()-encoder_before).abs().max()>0
   model.zero_grad(set_to_none=True)
  precision_report=precision.finish(batch['tactile']) if tactile else None
  effect=None
  if tactile and do_update:
   model.eval();batch['tactile_present'].fill_(True)
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16),torch.random.fork_rng(devices=[local]):
    torch.manual_seed(39317);actual=trainer.forward_and_loss(model,batch)['loss'];batch['tactile']=torch.zeros_like(batch['tactile'])
    torch.manual_seed(39317);blank=trainer.forward_and_loss(model,batch)['loss'];effect=float((actual-blank).abs());assert effect>0
  # Strict head checkpoint roundtrip after backward: verifies tactile keys are retained.
  from safetensors.torch import save_file,load_file
  ck=J/'smoke'/name/f'head_rank{rank}.safetensors';ck.parent.mkdir(parents=True,exist_ok=True)
  if rank==0:
   state={k:v.detach().cpu().contiguous() for k,v in model.action_header.state_dict().items()};save_file(state,str(ck));loaded=load_file(str(ck));model.action_header.load_state_dict(loaded,strict=True);assert all(torch.equal(state[k],loaded[k]) for k in state);ck.unlink()
  row={'rank':rank,'losses':losses,'encoder_gradient_norms':gradients,'peak_gpu_gib':torch.cuda.max_memory_allocated()/1024**3}
  rows=[row]
  if world>1:
   rows=[None]*world;dist.all_gather_object(rows,row);dist.barrier();dist.destroy_process_group()
  report={'passed':True,'model':'Psi0','fps':fps,'tactile':tactile,'world_size':world,'tasks':checks,'backward_passes':2,'ranks':rows,'encoder_precision':precision_report,'strict_head_roundtrip':True,'tactile_loss_delta':effect,'encoder_updated':bool(tactile and do_update),'encoder_in_optimizer':tactile,'vlm_frozen':True,'optimizer_steps':int(do_update),'per_gpu_batch_size':len(chosen),'formal_training_started':False}
 report['elapsed_s']=time.time()-start
 if rank==0:
  out=J/'results'/f'{name}_{a.mode}_w{world}.json';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(report,indent=2));print('PASS',json.dumps(report),flush=True)
if __name__=='__main__':main()
