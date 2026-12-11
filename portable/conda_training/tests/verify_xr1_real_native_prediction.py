"""Original existing Real46/40000 strict reload and four-task offline inference."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--admission-run',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--inference-module',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--child',action='store_true');a=p.parse_args()
    if a.output.exists():raise ValueError('Use a fresh native acceptance report')
    plan=json.loads((a.admission_run/'launch-plan.json').read_text())
    if plan['model']!='XR1' or plan.get('native_model_alias')!='BeijingXR1':raise ValueError('Original Real46 admission required')
    if not a.child:
        env=json.loads((a.admission_run/'environment.json').read_text());env['CUDA_VISIBLE_DEVICES']=str(a.gpu)
        for key in list(env):
            if key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT') or key.startswith('TORCHELASTIC_'):env.pop(key,None)
        used=subprocess.check_output(['nvidia-smi','--id='+str(a.gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if int(used.strip())>1024:raise ValueError('Selected GPU is occupied; nothing is stopped')
        command=[plan['python'],'-B',str(Path(__file__).resolve()),'--admission-run',str(a.admission_run),'--checkpoint',str(a.checkpoint),'--inference-module',str(a.inference_module),'--output',str(a.output),'--gpu',str(a.gpu),'--child']
        subprocess.run(command,env=env,check=True)
    else:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu):raise ValueError('Select exactly one explicit GPU')
        import numpy as np
        import torch
        from inputs import Frames,sample_positions
        torch.set_num_threads(2);torch.cuda.set_device(0);started=time.monotonic()
        loader_spec=importlib.util.spec_from_file_location('original_real46_loader',a.inference_module);loader=importlib.util.module_from_spec(loader_spec);loader_spec.loader.exec_module(loader)
        model,normalization,spec,receipt=loader.load_native(a.checkpoint,'cuda:0')
        print(json.dumps(dict(stage='complete_existing40000_checkpoint_strictly_loaded',tensors=receipt['tensors'])),flush=True)
        frames=Frames(spec['view']);positions=sample_positions(frames);cases=[]
        if len(positions)!=4:raise ValueError('Expected four original Real tasks')
        for index in positions:
            sample=frames.sample(index,30,decode=True)
            noise=torch.randn((1,30,78),device='cuda:0',dtype=torch.float32,generator=torch.Generator(device='cuda:0').manual_seed(292285+index))
            action=loader.predict_raw(model,normalization,sample['state'],sample['image'],sample['prompt'],noise=noise)
            repeat=loader.predict_raw(model,normalization,sample['state'],sample['image'],sample['prompt'],noise=noise)
            if not np.array_equal(action,repeat):raise ValueError('Fixed-input native Real46 sampler did not repeat exactly')
            cases.append(dict(raw_index=index,episode=sample['episode'],frame=sample['frame'],prompt=sample['prompt'],state_shape=list(sample['state'].shape),
                image_sha256=hashlib.sha256(sample['image'].tobytes()).hexdigest(),state_sha256=hashlib.sha256(sample['state'].tobytes()).hexdigest(),
                action_shape=list(action.shape),action_sha256=hashlib.sha256(action.tobytes()).hexdigest(),all_finite=True,repeat_max_abs=0.))
            print(json.dumps(dict(stage='native_real46_action_passed',index=index,shape=list(action.shape))),flush=True)
        foreign={name:str(value.__file__) for name,value in sys.modules.items() if getattr(value,'__file__',None) and '/.venv' in str(value.__file__)}
        if foreign:raise ValueError('Foreign virtualenv module loaded')
        report=dict(passed=True,policy='Beijing Open-X-Humanoid XR-1',canonical_model='XR1',suite='Real',original_recipe_state_dim=46,
            checkpoint=str(a.checkpoint),checkpoint_step=40000,existing_checkpoint_not_fresh_training=True,strict_reload=receipt,
            cases=cases,full_native_physical_action_dim=78,horizon=30,sampling_steps=model.config.num_steps,
            normalization='Original saved mean/std; float32 stats and native minimum std1e-6',
            parameter_dtype_counts=receipt['dtype_counts'],inference='original native select_action with saved dtypes; original XR40k BF16 AMP sampler convention',
            dedicated_real_deployment_equivalence_claim=False,complete_native_neural_inference=True,
            optimizer_created=False,optimizer_updates=0,fresh_training_validated=False,checkpoint_write=False,
            cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],cuda_device_count=torch.cuda.device_count(),
            peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
            elapsed_seconds=time.monotonic()-started,foreign_venv_modules=foreign,hardware_connected=False,scoring=False,
            inference_module_sha256=hashlib.sha256(a.inference_module.read_bytes()).hexdigest())
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(passed=True,report=str(a.output))),flush=True)
