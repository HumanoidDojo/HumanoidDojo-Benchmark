"""Added Real XR1: actual pretrained load, native loss/backward/action, no updates."""
import argparse
from collections import OrderedDict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):value.update(block)
    return value.hexdigest()


def audit_loaded_weights(model,original,weights):
    import torch
    from safetensors import safe_open
    target=model.state_dict();header=original.weight_header(weights)
    matched=[];expanded=[];used=set()
    with safe_open(str(weights/'model.safetensors'),framework='pt',device='cpu') as source:
        for name,tensor in target.items():
            key=name
            if key not in header and name.endswith('.model.embed_tokens.weight'):
                key=name.replace('.model.embed_tokens.weight','.lm_head.weight')
            if key not in header and name.endswith('.lm_head.weight'):
                key=name.replace('.lm_head.weight','.model.embed_tokens.weight')
            if key not in header:raise ValueError('Actual initialized tensor has no pretrained source: '+name)
            value=source.get_tensor(key);used.add(key)
            if tensor.dtype!=value.dtype or tensor.is_meta or not torch.isfinite(tensor).all():
                raise ValueError('Pretrained load changed dtype, stayed meta or was nonfinite: '+name)
            if tensor.shape==value.shape:
                if not torch.equal(tensor,value):raise ValueError('Initialized tensor differs from actual pretrained weights: '+name)
                matched.append(name)
            else:
                if name not in original.PROJECTIONS or any(x>y for x,y in zip(value.shape,tensor.shape)):
                    raise ValueError('Unexpected nonnative projection expansion: '+name)
                old=tuple(slice(0,size) for size in value.shape)
                if not torch.equal(tensor[old],value):raise ValueError('Expanded original region differs: '+name)
                remaining=tensor.numel()-value.numel()
                # Each native projection enlarges one axis only. Explicitly
                # verify its complete new region instead of assuming zeros.
                axes=[i for i,(x,y) in enumerate(zip(value.shape,tensor.shape)) if x!=y]
                if len(axes)!=1:raise ValueError('Unexpected expansion in multiple axes')
                new=[slice(None)]*tensor.ndim;new[axes[0]]=slice(value.shape[axes[0]],None)
                if torch.count_nonzero(tensor[tuple(new)]).item()!=0:raise ValueError('New projection region is not original zero expansion')
                expanded.append(dict(name=name,original_shape=list(value.shape),initialized_shape=list(tensor.shape),
                    retained_source_exact=True,new_region_exact_zero=True,new_elements=remaining))
    ignored=sorted(set(header)-used)
    allowed=('stage1_model.','stage2_model.latent_queries.','stage2_model.latent_action_queries.',
             'stage2_model.latent_img_queries.','stage2_model.latent_token_out_proj.')
    if any(not name.startswith(allowed) for name in ignored):raise ValueError('Unaccounted actual pretrained tensors')
    return dict(passed=True,state_tensors=len(target),same_shape_exact_tensors=len(matched),
        expanded=expanded,ignored_source_tensors=len(ignored),ignored_source_prefixes=list(allowed),
        all_loaded_regions_exact=True,all_saved_dtypes_retained=True,no_meta_tensors=True,
        arbitrary_missing_or_randomly_initialized_parameters=False)


def real_samples(config,data):
    """Use prior accepted normalization and original decoder; no new stats run."""
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    metadata=config['data'];offset=0
    for record,mapping in zip(metadata['datasets'],metadata['state_mappings']):
        root=Path(record['dataset_path']);info_path=root/'meta/info.json'
        if digest(info_path)!=mapping['source_info_sha256']:raise ValueError('Previously accepted dataset metadata changed')
        info=json.loads(info_path.read_text());episode=data.base.H01Dataset._lines(root,'episodes')[0]
        ep=episode['episode_index'];fields=dict(episode_index=ep,episode_chunk=ep//info['chunks_size'],video_key='observation.images.ego_view')
        parquet=root/info['data_path'].format(**fields);video=root/info['video_path'].format(**fields)
        table=pq.read_table(parquet,columns=['observation.state','action','task_index'])
        raw=data.base.column_array(table['observation.state'])
        actions=np.ascontiguousarray(data.base.column_array(table['action']),dtype=np.float32)
        state=np.ascontiguousarray(raw[:,data.state_indices(info)],dtype=np.float32)
        task_table={row['task_index']:row['task'] for row in data.base.H01Dataset._lines(root,'tasks')}
        dataset=data.H01Dataset.__new__(data.H01Dataset)
        dataset.horizon=30;dataset._decoders=OrderedDict();dataset.ends=[len(raw)]
        dataset.episodes=[dict(state=torch.from_numpy(state),action=torch.from_numpy(actions.copy()),video=str(video),
            episode_index=ep,tasks=[task_table[i] for i in data.base.column_array(table['task_index']).tolist()])]
        dataset.stats={key:{name:torch.tensor(values,dtype=torch.float32) for name,values in stats.items()}
            for key,stats in metadata['normalization'].items()}
        sample=dataset[0]
        yield sample,dict(dataset=str(root),episode=ep,frame=0,parquet=str(parquet),video=str(video),
            state_sha256=hashlib.sha256(sample['observation.state'].numpy().tobytes()).hexdigest(),
            action_sha256=hashlib.sha256(sample['action'].numpy().tobytes()).hexdigest(),
            original_decoder_inherited=True,accepted_statistics_reused=True)
        offset+=record['frames']


def child(a):
    import torch
    torch.set_num_threads(2);torch.cuda.set_device(0)
    root=a.cpu_run;cfg=json.loads((root/'native-config.json').read_text())
    accepted=json.loads((root/'cpu-validation.json').read_text())
    if not accepted['passed'] or accepted['optimizer_updates']!=0:raise ValueError('Expected successful prior CPU receipt')
    source=root/'runtime/worker.py'
    worker_spec=importlib.util.spec_from_file_location('accepted_added_real_xr1',source)
    worker=importlib.util.module_from_spec(worker_spec);worker_spec.loader.exec_module(worker)
    cpu_command=json.loads((root/'cpu-command.json').read_text())['command']
    option=lambda name:Path(cpu_command[cpu_command.index(name)+1])
    frozen,weights,tokenizer=[option(name) for name in ('--frozen','--weights','--tokenizer')]
    original,data,binding=worker.bootstrap(frozen,weights,tokenizer,30)
    samples=list(real_samples(cfg,data))
    for number,(sample,details) in enumerate(samples):
        expected=accepted['cases'][number]
        if details['state_sha256']!=expected['first_state_sha256'] or details['action_sha256']!=expected['first_action_sha256']:
            raise ValueError('Actual neural sample differs from the accepted CPU sample')
    print(json.dumps(dict(stage='prior_cpu_sample_hashes_verified',cases=len(samples))),flush=True)
    started=time.monotonic();model,loading=original.build_policy(weights,load_weights=True)
    audit=audit_loaded_weights(model,original,weights)
    a.output.with_suffix('.pretrained-load.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(dict(stage='actual_pretrained_load_verified',state_tensors=audit['state_tensors'],expanded=len(audit['expanded']))),flush=True)
    parameter_dtype=sorted({str(p.dtype) for p in model.parameters()})
    versions={name:p._version for name,p in model.named_parameters()}
    model.to('cuda:0')
    cases=[];backward=None
    for number,(sample,details) in enumerate(samples):
        batch={key:([value] if key=='task' else value.unsqueeze(0).to('cuda:0')) for key,value in sample.items()}
        generator=torch.Generator(device='cuda:0').manual_seed(292285+number)
        noise=torch.randn((1,30,78),device='cuda:0',dtype=torch.float32,generator=generator)
        time_value=torch.tensor([0.5],device='cuda:0',dtype=torch.float32)
        model.train()
        if number==0 and a.backward:
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,losses=model(batch,noise=noise.clone(),time=time_value)
            if not torch.isfinite(loss):raise ValueError('Nonfinite native added Real XR1 loss')
            loss.backward()
            grad_count=grad_elements=0;missing=[];selected={}
            for name,param in model.named_parameters():
                if param.grad is None:missing.append(name);continue
                gradient=param.grad.detach()
                if not torch.isfinite(gradient).all():raise ValueError('Nonfinite native backward gradient: '+name)
                grad_count+=1;grad_elements+=gradient.numel()
                if name in original.PROJECTIONS:
                    selected[name]=dict(shape=list(gradient.shape),norm=float(gradient.float().norm()),
                        extra_dimension_norm=float(gradient[:,32:].float().norm()) if name.endswith('state_proj.weight') or name.endswith('action_in_proj.weight')
                            else float(gradient[32:].float().norm()))
            backward=dict(passed=True,native_loss=float(loss.detach()),gradient_tensors=grad_count,
                gradient_elements=grad_elements,missing_gradient_parameters=missing,projection_gradients=selected,
                batch_size=1,optimizer_created=False,optimizer_steps=0,formal_eight_gpu_training=False)
            model.zero_grad(set_to_none=True)
        else:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):loss,losses=model(batch,noise=noise.clone(),time=time_value)
        if not torch.isfinite(loss):raise ValueError('Nonfinite native Real XR1 loss')
        inference={key:value for key,value in batch.items() if key not in ('action','action_mask','action_is_pad')}
        model.eval();model.reset(action_horizon=30,ensemble=False)
        # Original deployment keeps loaded F32 parameters and calls
        # select_action without an inference autocast or a global BF16 cast.
        with torch.inference_mode():
            queue=model.select_action(inference,action_horizon=30,noise=noise.clone())
            normalized=torch.stack(list(queue)).transpose(0,1).float()
        mean=torch.tensor(cfg['data']['normalization']['action']['mean'],device='cuda:0')
        std=torch.tensor(cfg['data']['normalization']['action']['std'],device='cuda:0')
        physical=normalized*std+mean
        if physical.shape!=(1,30,78) or not torch.isfinite(physical).all():raise ValueError('Invalid full native Real action78')
        cases.append(dict(**details,native_loss=float(loss.detach()),loss_components=losses,
            normalized_action_shape=list(normalized.shape),physical_action_shape=list(physical.shape),
            physical_action_sha256=hashlib.sha256(physical.cpu().numpy().tobytes()).hexdigest(),actions_finite=True,
            loss_autocast='native training BF16',inference_autocast=False,physical_action_dimensions_truncated=False))
        print(json.dumps(dict(stage='native_loss_action_case_passed',case=number,loss=float(loss.detach()),action_shape=list(physical.shape))),flush=True)
    if any(p._version!=versions[name] for name,p in model.named_parameters()):raise ValueError('Parameters were mutated during no-update verification')
    origins={name:str(module.__file__) for name,module in sys.modules.items()
        if getattr(module,'__file__',None) and '/.venv' in str(module.__file__)}
    if origins:raise ValueError('Foreign virtualenv modules imported')
    return dict(passed=True,added_support=True,same_state43_recipe_baseline=False,original_native_v4_real46_baseline_exists=True,actual_pretrained_load=audit,
        original_loading_report=loading,weight_file=str(weights/'model.safetensors'),
        source_worker_sha256=digest(source),accepted_cpu_report_sha256=digest(root/'cpu-validation.json'),
        cpu_run=str(root),cases=cases,backward=backward,parameter_dtypes=parameter_dtype,
        parameter_versions_unchanged=True,startup_binding=binding,
        nonpersistent_buffers={name:dict(dtype=str(value.dtype),shape=list(value.shape)) for name,value in model.named_buffers()
            if name not in model.state_dict()},peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
        peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,elapsed_seconds=time.monotonic()-started,
        cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],cuda_device_count=torch.cuda.device_count(),
        optimizer_steps=0,formal_training_passed=False,checkpoint_saved=False,checkpoint_reload_validated=False,
        hardware_connected=False,scoring=False,foreign_venv_modules=origins)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpu-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',type=int,required=True);p.add_argument('--backward',action='store_true');p.add_argument('--child',action='store_true')
    a=p.parse_args()
    if a.output.exists():raise ValueError('Use a fresh neural acceptance report')
    if a.child:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu):raise ValueError('Expected exactly selected single GPU')
        report=child(a);a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(passed=report['passed'],report=str(a.output))),flush=True)
    else:
        config=json.loads((a.cpu_run/'cpu-command.json').read_text());python=config['command'][0]
        used=subprocess.check_output(['nvidia-smi','--id='+str(a.gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if int(used.strip())>1024:raise ValueError('Selected GPU occupied; no process is stopped')
        env=dict(os.environ)
        for key in list(env):
            if key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT') or key.startswith('TORCHELASTIC_'):
                env.pop(key,None)
        env.update(CUDA_VISIBLE_DEVICES=str(a.gpu),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        command=[python,'-B',str(Path(__file__).resolve()),'--cpu-run',str(a.cpu_run),'--output',str(a.output),'--gpu',str(a.gpu),'--child']
        if a.backward:command.append('--backward')
        subprocess.run(command,env=env,check=True)
