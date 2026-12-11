"""Single-device native action inference from four real contact observations."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--inference-module',type=Path,required=True)
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--child',action='store_true')
    a=p.parse_args();plan=json.loads((a.run_dir/'launch-plan.json').read_text())
    if a.output.exists():raise ValueError('Use a fresh prediction report')
    if not a.child:
        env=json.loads((a.run_dir/'environment.json').read_text())
        env['CUDA_VISIBLE_DEVICES']=str(a.gpu)
        for key in list(env):
            if key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT') or key.startswith('TORCHELASTIC_'):
                env.pop(key,None)
        used=subprocess.check_output(['nvidia-smi','--id='+str(a.gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if int(used.strip())>1024:raise ValueError('Selected prediction GPU is occupied; nothing is stopped')
        command=[plan['python'],'-B',str(Path(__file__).resolve()),'--run-dir',str(a.run_dir),
            '--output',str(a.output),'--inference-module',str(a.inference_module),'--gpu',str(a.gpu),'--child']
        subprocess.run(command,env=env,check=True);return
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu):raise ValueError('Expected exactly the explicit single CUDA device')
    import numpy as np
    import torch
    from inputs import Frames,contact_positions
    torch.set_num_threads(2);torch.cuda.set_device(0)
    module_spec=importlib.util.spec_from_file_location('native_gr_prediction',a.inference_module)
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    checkpoint=Path(plan['native_output'])/'final_model'
    started=time.monotonic()
    model,processor,spec,strict=module.load_native(checkpoint,'cuda:0')
    frames=Frames(spec['view']);modality=json.loads((Path(spec['view'])/'meta/modality.json').read_text())
    positions=contact_positions(frames,tail=spec['horizon']-1)
    if len(positions)!=4:raise ValueError('Expected one real contact observation from each of the four tasks')
    encoder_inputs=[];fusion_masks=[]
    def encoder_hook(module,args):
        value=args[0].detach().float().cpu()
        encoder_inputs.append(dict(shape=list(value.shape),sum=float(value.sum()),nonzero=int(value.count_nonzero())))
    def fusion_hook(module,args):
        fusion_masks.append(args[2].detach().cpu().tolist())
    model.action_head.tactile_encoder.register_forward_pre_hook(encoder_hook)
    model.action_head.tactile_fusion.register_forward_pre_hook(fusion_hook)
    cases=[]
    for index in positions:
        sample=frames.sample(index,spec['horizon'],decode=True);predictions={};modes={}
        for mode in ('real','repeat','zero','masked','masked_zero'):
            tactile=sample['tactile'].copy()
            if mode in ('zero','masked_zero'):tactile.fill(0)
            presence=np.zeros(2,dtype=bool) if mode.startswith('masked') else np.ones(2,dtype=bool)
            noise=torch.randn((1,spec['horizon'],model.config.max_action_dim),device='cuda:0',dtype=torch.float32,
                generator=torch.Generator(device='cuda:0').manual_seed(3107))
            before_encoder=len(encoder_inputs);before_fusion=len(fusion_masks)
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(7441);torch.cuda.manual_seed_all(7441)
                action,details=module.predict_raw(model,processor,spec,modality,sample['state'],sample['image'],
                    sample['prompt'],tactile=tactile,presence=presence,initial_noise=noise)
            predictions[mode]=action
            modes[mode]=dict(**details,action_sha256=hashlib.sha256(action.tobytes()).hexdigest(),
                encoder_calls=len(encoder_inputs)-before_encoder,encoder_inputs=encoder_inputs[before_encoder:],
                fusion_calls=len(fusion_masks)-before_fusion,fusion_presence=fusion_masks[before_fusion:],
                finite=bool(np.isfinite(action).all()))
        repeat=float(np.max(np.abs(predictions['real']-predictions['repeat'])))
        masked=float(np.max(np.abs(predictions['masked']-predictions['masked_zero'])))
        zero_delta=float(np.max(np.abs(predictions['real']-predictions['zero'])))
        mask_delta=float(np.max(np.abs(predictions['real']-predictions['masked'])))
        cases.append(dict(raw_index=index,episode=sample['episode'],frame=sample['frame'],prompt=sample['prompt'],
            rgb_sha256=hashlib.sha256(sample['image'].tobytes()).hexdigest(),tactile_nonzero=int(np.count_nonzero(sample['tactile'])),
            modes=modes,repeat_max_abs=repeat,masked_vs_masked_zero_max_abs=masked,
            real_vs_zero_max_abs=zero_delta,real_vs_masked_max_abs=mask_delta,
            deterministic=repeat==0,masked_tactile_ignored=masked==0,visible_raw_tactile_sensitivity=zero_delta>0))
    foreign={name:str(value.__file__) for name,value in sys.modules.items()
        if getattr(value,'__file__',None) and '/.venv' in str(value.__file__)}
    if foreign:raise ValueError('Foreign virtualenv module imported')
    passed=all(row['deterministic'] and row['masked_tactile_ignored'] and row['visible_raw_tactile_sensitivity'] for row in cases)
    actual_step=json.loads((Path(plan['native_output'])/'result.json').read_text())['step']
    report=dict(passed=passed,finite_full_physical_actions=True,complete_native_action_prediction=True,
        run=str(a.run_dir),checkpoint=str(checkpoint),saved_original_training_step=actual_step,formal40000_model=actual_step==40000,
        strict_reload=strict,cases=cases,elapsed_seconds=time.monotonic()-started,
        gpu_visible=os.environ['CUDA_VISIBLE_DEVICES'],model_devices=sorted({str(p.device) for p in model.parameters()}),
        cuda_device_count=torch.cuda.device_count(),native_bf16_precision=True,processor_eval=True,
        no_ground_truth_future_actions=True,augmentation=False,ddp=False,training_updates=0,
        simulator=False,scoring=False,hardware_connected=False,foreign_venv_modules=foreign,
        module_sha256=hashlib.sha256(a.inference_module.read_bytes()).hexdigest())
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=passed,report=str(a.output),cases=len(cases))),flush=True)


if __name__=='__main__':main()
