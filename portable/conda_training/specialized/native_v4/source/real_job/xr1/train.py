"""Beijing Open-X-Humanoid XR-1; native full-model recipe and full ZeRO-2 state."""
from pathlib import Path
import argparse
import json
import math
import os
import sys
import time
import uuid
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from common import BASE,JOB,specification,read,write
from inputs import Frames
from progress import Progress
from sampling import BalancedSampler,DeterministicDataset
from checkpoint_support import publish_checkpoint


def main():
    os.environ["SETUPTOOLS_USE_DISTUTILS"]="local"
    import setuptools
    import torch
    import torch.distributed as dist
    from accelerate import Accelerator,DeepSpeedPlugin
    from accelerate.utils import set_seed,GradientAccumulationPlugin
    from native.h01_training import build_policy,cosine_lr_factor
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,required=True);p.add_argument('--resume');p.add_argument('--checkpoint-every',type=int,default=5000);a=p.parse_args()
    spec=specification('BeijingXR1',a.group)
    torch.set_num_threads(2)
    config={'train_batch_size':128,'train_micro_batch_size_per_gpu':16,'gradient_accumulation_steps':1,'gradient_clipping':1.,'bf16':{'enabled':True},'zero_optimization':{'stage':2,'overlap_comm':True,'contiguous_gradients':True,'ignore_unused_parameters':True},'zero_allow_untested_optimizer':True}
    acc=Accelerator(mixed_precision='bf16',deepspeed_plugin=DeepSpeedPlugin(hf_ds_config=config),gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=1,sync_with_dataloader=False))
    assert acc.num_processes==8
    set_seed(spec['seed'])
    os.chdir(BASE/"models/XR-1/source")
    model,report=build_policy()
    assert report['trainable_parameters']==report['total_parameters']
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,betas=(.9,.95),eps=1e-8,weight_decay=1e-10)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:cosine_lr_factor(step,40000))
    class Data(torch.utils.data.Dataset):
        def __init__(self):
            self.frames=Frames(spec['view'])
            stats=read(Path(spec['view'])/'meta/stats.json')
            self.stats={k:{n:torch.tensor(v[n],dtype=torch.float32) for n in ['mean','std']} for k,v in stats.items()}
            for v in self.stats.values():v['std'].clamp_min_(1e-6)
        def __len__(self):return len(self.frames)
        def __getitem__(self,index):
            d=self.frames.sample(index,30)
            state=(torch.from_numpy(d['state'])-self.stats['observation.state']['mean'])/self.stats['observation.state']['std']
            action=(torch.from_numpy(d['actions'])-self.stats['action']['mean'])/self.stats['action']['std']
            return {'observation.state':state,'observation.images.image_0':torch.from_numpy(d['image'].copy()).permute(2,0,1).float()/255.,'task':d['prompt'],'action':action,'action_mask':torch.ones_like(action,dtype=torch.bool),'action_is_pad':torch.from_numpy(d['action_is_pad'])}
    dataset=Data();sampler=BalancedSampler(dataset,spec['seed'],global_batch=128,micro_batch=16,auto_epoch=True)
    step=0
    if a.resume:step=read(Path(a.resume)/'complete.json')['step'];sampler.set_step(step)
    loader=torch.utils.data.DataLoader(DeterministicDataset(dataset,spec['seed']),batch_size=16,sampler=sampler,num_workers=4,pin_memory=True,persistent_workers=True)
    model,optimizer,loader=acc.prepare(model,optimizer,loader)
    if step and hasattr(loader,'iteration'):loader.iteration=step//(sampler.total_size//128)
    acc.register_for_checkpointing(scheduler)
    if a.resume:
        acc.load_state(a.resume)
        assert scheduler.last_epoch==step
        if acc.is_main_process:write(a.output/'resume_verified.json',dict(passed=True,step=step,optimizer_scheduler_rng_restored=True))
    if acc.is_main_process:
        write(a.output/'weight_loading.json',report)
        write(a.output/'effective_config.json',dict(model='Beijing Open-X-Humanoid XR-1',global_batch=128,micro_batch=16,gradient_accumulation=1,optimizer='AdamW',lr=1e-4,betas=[.9,.95],eps=1e-8,weight_decay=1e-10,schedule_steps=40000,scope='full_model',checkpoint_interval=a.checkpoint_every,specification=spec))
    monitor=Progress(a.output,a.steps,'BeijingXR1',a.group)
    iterator=iter(loader);model.train()
    while step<a.steps:
        try:batch=next(iterator)
        except StopIteration:iterator=iter(loader);batch=next(iterator)
        with acc.accumulate(model):
            with acc.autocast():loss,_=model(batch)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite XR-1 loss')
            acc.backward(loss)
            if acc.sync_gradients:
                grad=acc.clip_grad_norm_(model.parameters(),1.)
                if grad is not None:assert math.isfinite(float(grad))
                optimizer.step()
                if not acc.optimizer_step_was_skipped:scheduler.step()
                optimizer.zero_grad(set_to_none=True);step+=1
        if step%10==0 or step==a.steps:
            value=float(acc.gather(loss.detach().float().reshape(1)).mean())
            if acc.is_main_process:monitor.update(step,value)
        if step%a.checkpoint_every==0 or step==a.steps:
            root=a.output/'checkpoints';root.mkdir(exist_ok=True)
            path=str(root/('.step-%08d-'%step+uuid.uuid4().hex+'.pending')) if acc.is_main_process else None
            obj=[path];dist.broadcast_object_list(obj,src=0);pending=Path(obj[0]);pending.mkdir(exist_ok=True)
            acc.save_state(str(pending));acc.wait_for_everyone()
            if acc.is_main_process:
                write(pending/'sampling.json',dict(global_step=step,global_batch=128,seed=spec['seed']))
                final=root/('step-%08d'%step);assert not final.exists();pending.rename(final)
                publish_checkpoint(final,step,spec)
            acc.wait_for_everyone()
    acc.wait_for_everyone()
    if acc.is_main_process:
        final=a.output/'final_model';acc.save_model(model,final,max_shard_size='20GB');acc.unwrap_model(model).config.save_pretrained(final)
        write(final/'normalization.json',read(Path(spec['view'])/'meta/stats.json'))
        write(final/'input_contract.json',spec)
        write(a.output/'result.json',dict(passed=True,step=step,global_batch=128,scope='full_model',checkpoint_interval=a.checkpoint_every,model='Beijing Open-X-Humanoid XR-1'))
    acc.wait_for_everyone();acc.end_training()


if __name__=='__main__':main()
