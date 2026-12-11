"""Open-X-Humanoid XR-1 four-task entry, using the installed full-finetuning pipeline."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled')
import argparse,json,sys,time
from pathlib import Path
X=Path(__file__).resolve().parent;J=X.parent;BASE=Path('/gaozt-test1/guoerxin/guobench/models/XR-1')
sys.path.insert(0,str(J))
from precision_probe import PrecisionProbe
sys.path.insert(0,str(BASE/'source'));sys.path.insert(0,str(X/'source'));sys.path.insert(0,str(X));os.chdir(BASE/'source')
import torch,numpy as np
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
from h01_data import H01Dataset
from h01_training import build_policy
from tactile_token_encoder import TactileTokenEncoder

def build(cfg):
 model,report=build_policy()
 model.config.n_action_steps=cfg['horizon'];model.config.action_chunk_size=cfg['horizon']
 model.stage2_model.use_tactile=cfg['use_tactile']
 if cfg['use_tactile']:
  width=model.stage2_model.paligemma_with_expert.paligemma.config.text_config.hidden_size
  model.stage2_model.tactile_encoder=TactileTokenEncoder(num_sites=2,output_dim=width,grid_size=2)
  report.update(tactile_tokens=8,tactile_width=width)
 return model,report

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--mode',choices=['validate','loader','smoke','step','train'],default='validate');a=p.parse_args();cfg=json.loads(Path(a.config).read_text());start=time.time();torch.set_num_threads(2);torch.manual_seed(cfg['seed'])
 rank=int(os.environ.get('RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'));local=int(os.environ.get('LOCAL_RANK','0'));tactile=cfg['use_tactile'];name=cfg['name'];do_update=a.mode=='step'
 ds=H01Dataset(cfg['datasets'],horizon=cfg['horizon'],tactile=tactile,contract=cfg['tactile_contract'])
 assert len(ds.episodes)==200;assert ds.metadata()['state_dim']==72
 if a.mode=='validate':
  expected=json.loads(Path(cfg['stats']).read_text())
  for k,field in [('state','observation.state'),('action','action')]:
   for m in ('mean','std'):np.testing.assert_allclose(ds.stats[k][m].numpy(),expected[field][m],rtol=1e-5,atol=2e-6)
  assert ds.fps==50 and len(ds)==231618 and cfg['horizon']==30 and cfg['effective_batch_size']==128
  print('CONFIG_DATA_PASS',name,len(ds),flush=True);return
 if a.mode=='loader':
  from torch.utils.data import DataLoader
  dl=DataLoader(ds,batch_size=16,num_workers=4,shuffle=True,persistent_workers=True);it=iter(dl);batch=next(it);it._shutdown_workers();assert batch['action'].shape==(16,cfg['horizon'],104)
  if tactile:assert batch['tactile'].shape==(16,2,1,24,32)
  report={'passed':True,'frames':len(ds),'batch_size':16,'workers':4,'tactile':tactile}
 else:
  formal=a.mode=='train'
  if formal:
   if os.environ.get('START_FORMAL_TRAINING')!='yes':raise RuntimeError('Explicit START_FORMAL_TRAINING=yes required')
   if world!=8:raise RuntimeError('Expected 8 GPUs')
   if Path(cfg['output_dir']).exists() and os.environ.get('DEX_FRESH_OUTPUT')!=cfg['output_dir']:raise FileExistsError('Use fresh output via deployment launcher')
  from accelerate.utils import set_seed
  set_seed(cfg['seed'])
  torch.cuda.set_device(local);device=f'cuda:{local}';model,weights=build(cfg)
  import setuptools
  from accelerate import Accelerator,DeepSpeedPlugin
  plugin=DeepSpeedPlugin(hf_ds_config={'train_batch_size':world*(16 if (formal or do_update) else 1),'train_micro_batch_size_per_gpu':16 if (formal or do_update) else 1,'gradient_accumulation_steps':1,'bf16':{'enabled':not tactile},'fp16':{'enabled':False},'torch_autocast':{'enabled':tactile,'dtype':'bfloat16','lower_precision_safe_modules':[]},'zero_optimization':{'stage':2,'overlap_comm':True,'contiguous_gradients':True,'ignore_unused_parameters':True},'zero_allow_untested_optimizer':True,'gradient_clipping':1.0,'steps_per_print':1000000})
  # Distributed smoke uses the same ZeRO-2 accelerator as formal XR1 training.
  acc=Accelerator(mixed_precision='no' if tactile else 'bf16',deepspeed_plugin=plugin if world>1 else None)
  model=model.float() if tactile else model.to(dtype=torch.bfloat16)
  optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],betas=(.9,.95),eps=1e-8,weight_decay=1e-10)
  encoder=list(model.stage2_model.tactile_encoder.parameters()) if tactile else []
  ids={id(p) for g in optimizer.param_groups for p in g['params']};assert all(id(p) in ids for p in encoder)
  from torch.utils.data import DataLoader,default_collate
  if formal:
   from h01_training import cosine_lr_factor,save_checkpoint,write_json,event_time
   scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:cosine_lr_factor(s,cfg['steps']))
   dl=DataLoader(ds,batch_size=cfg['per_gpu_batch_size'],shuffle=True,num_workers=cfg['data_workers'],pin_memory=True,persistent_workers=True,prefetch_factor=cfg['prefetch_factor'])
   model,optimizer,dl=acc.prepare(model,optimizer,dl)
   out=Path(cfg['output_dir']);metadata=ds.metadata();cfg['data']=metadata
   if acc.is_main_process:
    out.mkdir(parents=True);write_json(out/'config.json',cfg);write_json(out/'data_features.json',metadata)
    print(json.dumps({'event':'training_started','step':0,'target_steps':cfg['steps'],'time':event_time()}),flush=True)
   acc.wait_for_everyone();step=0;model.train()
   while step<cfg['steps']:
    for b in dl:
     with acc.accumulate(model):
      with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=model(b)
      finite=torch.isfinite(loss.detach()).to(dtype=torch.int32)
      if acc.reduce(finite,reduction='sum').item()!=acc.num_processes:raise FloatingPointError('Nonfinite loss')
      acc.backward(loss)
      if acc.sync_gradients:acc.clip_grad_norm_(model.parameters(),1.0)
      optimizer.step()
      if acc.sync_gradients and not acc.optimizer_step_was_skipped:scheduler.step()
      optimizer.zero_grad()
     if not acc.sync_gradients:continue
     if acc.optimizer_step_was_skipped:raise FloatingPointError('Optimizer update skipped')
     step+=1
     if step%10==0:
      mean_loss=acc.reduce(loss.detach().float(),reduction='mean').item()
      if acc.is_main_process:
       progress={'step':step,'loss':mean_loss,'lr':scheduler.get_last_lr()[0],'target_steps':cfg['steps'],'time':event_time()}
       print(json.dumps(progress),flush=True);write_json(out/'progress.json',progress)
     if step==cfg['steps']:break
   save_checkpoint(acc,model,step,cfg)
   if acc.is_main_process:
    import shutil
    target=out/f'checkpoint-{step}'
    write_json(target/'config.json',cfg);write_json(target/'stats.json',metadata['normalization'])
    if tactile:shutil.copy2(cfg['tactile_contract'],target/'tactile_contract.json')
   acc.wait_for_everyone();acc.end_training();return
  model,optimizer=acc.prepare(model,optimizer);base=acc.unwrap_model(model);model.train()
  def forbidden_step(*args,**kwargs):raise RuntimeError('Optimizer updates forbidden in smoke mode')
  if not do_update:
   optimizer.step=forbidden_step
   if world>1:model.step=forbidden_step

  audit=json.loads((J/'data_audit.json').read_text())['rates'][str(cfg['fps'])];samples=[];checks=[];offset=0
  for task,source in zip(['S01','S02','S03','S04'],ds.sources):
   ix=offset+audit['samples'][task]['index'];samples.append(ds[ix]);last=ds[offset+source['frames']-1];assert not last['action_is_pad'][0] and last['action_is_pad'][1:].all();checks.append({'task':task,'frames':source['frames'],'sample':ix});offset+=source['frames']
  chosen=[samples[rank%4]] if world>1 else [samples[0]]
  if do_update:chosen=(chosen*16)[:16]
  batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in default_collate(chosen).items()}
  precision=PrecisionProbe(base.stage2_model.tactile_encoder,2048) if tactile else None
  rows=[]
  # Single GPU covers every task; distributed ranks jointly cover all four, twice.
  for i in range(2 if world>1 else 4):
   if world==1:batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in default_collate([samples[i]]).items()}
   if world>1 and i==1 and tactile:batch['tactile_present'].zero_()
   with torch.autocast('cuda',dtype=torch.bfloat16):loss,metrics=model(batch)
   assert torch.isfinite(loss)
   if world>1:
    # Accelerator.backward calls engine.step in Accelerate; use engine.backward
    # directly so smoke performs ZERO optimizer updates.
    model.backward(loss)
   else:acc.backward(loss)
   if world>1:
    from deepspeed.utils import safe_get_full_grad
    grads=[safe_get_full_grad(p) for p in encoder]
   else:grads=[p.grad for p in encoder]
   if tactile:
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    norm=sum(float(g.float().norm()) for g in grads);assert norm>0 if not(world>1 and i==1) else norm==0
   else:norm=None
   rows.append({'iteration':i,'loss':float(loss),'encoder_gradient_norm':norm})
   if do_update and i==0:
    probe=base.stage2_model.action_out_proj.weight;before=probe.detach().clone()
    if tactile:encoder_before=encoder[0].detach().clone()
    if world>1:model.step()
    else:optimizer.step()
    if tactile:assert (encoder[0].detach()-encoder_before).abs().max()>0
    assert (probe.detach()-before).abs().max()>0
   if world>1:model.zero_grad();model.optimizer.zero_grad()
   else:optimizer.zero_grad(set_to_none=True)
  precision_report=precision.finish(batch['tactile']) if tactile else None
  if world==1:
   base.to(dtype=torch.bfloat16)
   # Fixed-noise masked baseline and tactile sensitivity on a contact frame.
   base.eval();b={k:v.to(device) if torch.is_tensor(v) else v for k,v in default_collate([samples[1]]).items()};noise=torch.randn((1,cfg['horizon'],104),device=device);tt=torch.tensor([.5],device=device)
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    real=base(dict(b),noise=noise,time=tt)[0];delta=None;err=None
    if tactile:
     b['tactile_present'].zero_();masked=base(dict(b),noise=noise,time=tt)[0];base.stage2_model.use_tactile=False;baseline=base(dict(b),noise=noise,time=tt)[0];base.stage2_model.use_tactile=True
     err=float((masked-baseline).abs());assert err<.02,err
     b['tactile_present'].fill_(True);b['tactile'].zero_();zero=base(dict(b),noise=noise,time=tt)[0];delta=float((real-zero).abs());assert delta>0
    if tactile:b['tactile']=b['tactile'].to(torch.bfloat16)
    images,masks=base.prepare_images(b);tokens,tm=base.prepare_language(b);state=base.prepare_state(b)
    actions=base.stage2_model.sample_actions_no_latent_token(images,masks,tokens,tm,state,noise=noise,tactile=b.get('tactile'),tactile_present=b.get('tactile_present'))
    assert actions.shape==(1,cfg['horizon'],104) and torch.isfinite(actions).all()
   if tactile:
    from safetensors.torch import save_file,load_file
    ck=J/'smoke'/f'{name}_encoder.safetensors';ck.parent.mkdir(exist_ok=True,parents=True);sd={k:v.cpu().contiguous() for k,v in base.stage2_model.tactile_encoder.state_dict().items()};save_file(sd,str(ck));base.stage2_model.tactile_encoder.load_state_dict(load_file(str(ck)),strict=True);ck.unlink()
   # Test the complete safetensors export, including tied backbone weights.
   from safetensors.torch import save_model,load_model
   checkpoint=Path('/root/.cache')/f'dex_xr1_{name}_smoke.safetensors';checkpoint.parent.mkdir(parents=True,exist_ok=True)
   save_model(base,str(checkpoint))
   missing,unexpected=load_model(base,str(checkpoint),strict=True,device=device)
   assert not missing and not unexpected
   checkpoint.unlink()
  else:
   err=delta=None
   if tactile:
    # Fixed flow noise and time isolate the contribution of real TacMap input.
    base.eval();b={k:v.to(device) if torch.is_tensor(v) else v for k,v in default_collate([samples[rank%4]]).items()}
    noise=torch.randn((1,cfg['horizon'],104),device=device);tt=torch.tensor([.5],device=device)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
     actual=base(dict(b),noise=noise,time=tt)[0];b['tactile']=torch.zeros_like(b['tactile']);blank=base(dict(b),noise=noise,time=tt)[0]
     delta=float((actual-blank).abs());assert delta>0
   from tempfile import TemporaryDirectory
   from safetensors.torch import save_file,load_file
   layer=base.stage2_model.tactile_encoder if tactile else base.stage2_model.action_out_proj
   with TemporaryDirectory(dir='/dev/shm') as scratch:
    dst=str(Path(scratch)/'probe.safetensors');sd={k:v.detach().cpu().contiguous() for k,v in layer.state_dict().items()};save_file(sd,dst);loaded=load_file(dst);layer.load_state_dict(loaded,strict=True);assert all(torch.equal(v,loaded[k]) for k,v in sd.items())
   from h01_training import cosine_lr_factor
   assert cosine_lr_factor(0,40000)==1/2000 and abs(cosine_lr_factor(40000,40000)-.01)<1e-8
  row={'rank':rank,'iterations':rows,'peak_gpu_gib':torch.cuda.max_memory_allocated()/1024**3};gathered=[row]
  if world>1:
   import torch.distributed as dist
   gathered=[None]*world;dist.all_gather_object(gathered,row)
  report={'passed':True,'model':'Open-X-Humanoid/XR-1','fps':cfg['fps'],'tactile':tactile,'world_size':world,'distributed':'DeepSpeed ZeRO-2' if world>1 else 'single GPU','tasks':checks,'weights':weights,'ranks':gathered,'encoder_precision':precision_report,'checkpoint_component_roundtrip':True,'encoder_updated':bool(tactile and do_update),'full_checkpoint_roundtrip':world==1,'masked_baseline_loss_error':err,'tactile_loss_delta':delta,'optimizer_steps':int(do_update),'per_gpu_batch_size':len(chosen),'formal_training_started':False}
  if world>1:assert model.global_steps==int(do_update)
  acc.end_training()
 report['elapsed_s']=time.time()-start
 if rank==0:
  out=J/'results'/f'{name}_{a.mode}_w{world}.json';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(report,indent=2));print('PASS',json.dumps(report),flush=True)
if __name__=='__main__':main()
