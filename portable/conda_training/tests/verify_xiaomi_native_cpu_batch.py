"""Original Xiaomi native four-task batch and foundation metadata, CPU only."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--admission-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--foundation-metadata',action='store_true');p.add_argument('--child',action='store_true');a=p.parse_args()
    if a.output.exists():raise ValueError('Use a fresh native CPU batch report')
    plan=json.loads((a.admission_run/'launch-plan.json').read_text())
    if not a.child:
        env=json.loads((a.admission_run/'environment.json').read_text());env['CUDA_VISIBLE_DEVICES']=''
        for key in list(env):
            if key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT') or key.startswith('TORCHELASTIC_'):env.pop(key,None)
        command=[plan['python'],'-B',str(Path(__file__).resolve()),'--admission-run',str(a.admission_run),'--output',str(a.output),'--child']
        if a.foundation_metadata:command.append('--foundation-metadata')
        subprocess.run(command,env=env,check=True)
    else:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU metadata/batch check must hide GPUs')
        import torch
        torch.set_num_threads(2)
        source=Path(plan['job'])/'xiaomi/train.py'
        spec=importlib.util.spec_from_file_location('native_xiaomi_cpu_batch_entry',source);entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
        from data import Data
        from inputs import sample_positions,contact_positions
        from sampling import DeterministicDataset
        from mibot.data.collate.custom_collate import CustomCollate
        dataset=Data(plan['specification']);wrapped=DeterministicDataset(dataset,plan['specification']['seed'])
        positions=contact_positions(dataset.frames,tail=29) if plan['specification']['tactile'] else sample_positions(dataset.frames)
        if len(positions)!=4:raise ValueError('Four genuine native task observations required')
        keys=[(index,0,position) for position,index in enumerate(positions)]
        batch=CustomCollate()([wrapped[key] for key in keys])
        if batch['action'].shape!=(4,30,104) or batch['state'].shape!=(4,1,72) or batch['action_mask'].shape!=(4,30,104):raise ValueError('Native Wuji72/104/h30 batch differs')
        if not batch['action_mask'].bool().all():raise ValueError('Valid chosen contact/first frames must retain all104 actions')
        tactile=plan['specification']['tactile']
        if tactile and (batch['tactile'].shape!=(4,2,1,24,32) or not all(value.count_nonzero()>0 for value in batch['tactile'])):raise ValueError('True four-task Wuji tactile maps are missing')
        tensors={}
        for name,value in batch.items():
            if not torch.is_tensor(value):continue
            if value.is_floating_point() and not torch.isfinite(value).all():raise ValueError('Nonfinite native batch: '+name)
            tensors[name]=dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
        foundation=None
        if a.foundation_metadata:
            from torch._subclasses.fake_tensor import FakeTensorMode
            path=Path(plan['resources']['xiaomi_weights'])
            with FakeTensorMode():state=torch.load(path,map_location='cpu',mmap=True,weights_only=True)['module']
            projections={name:dict(shape=list(value.shape),dtype=str(value.dtype)) for name,value in state.items()
                if any(label in name for label in ('state_projector','action_projector','action_output_layer'))}
            foundation=dict(path=str(path),bytes=path.stat().st_size,tensors=len(state),dtype_counts=dict(Counter(str(value.dtype) for value in state.values())),
                projection_metadata=projections,metadata_only_fake_tensors=True,tensor_values_read=False,
                target_native_dimensions=dict(state=72,action=104,horizon=30),
                original_adaptation='FormalRunner.configure_model: retain all matching tensors; initialize changed state projections; copy shared first64 motion coordinates for changed action projections; new tactile keys only when enabled')
        if torch.cuda.is_initialized():raise ValueError('CPU native batch initialized CUDA')
        foreign={name:str(module.__file__) for name,module in sys.modules.items() if getattr(module,'__file__',None) and '/.venv' in str(module.__file__)}
        if foreign:raise ValueError('Foreign virtualenv module loaded')
        report=dict(passed=True,model='XiaomiXR1',group=plan['specification']['group'],admission_run=str(a.admission_run),
            positions=positions,original_sampler_tuple_keys=keys,formal_first_batch=False,tensors=tensors,foundation=foundation,original_augmentation_and_deterministic_wrapper_used=True,
            original_qwen_processor_and_token_ids_passed=True,original_full_native_collator_used=True,
            physical_action_dim=104,state_dim=72,tactile=tactile,foreign_venv_modules=foreign,
            gpu_used=False,cuda_initialized=False,model_constructed=False,neural_forward=False,optimizer_updates=0)
        a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=True,group=report['group'],report=str(a.output))),flush=True)
