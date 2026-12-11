"""Single-GPU admission of an exact original XR1/Psi0 Wuji 40000-step export.

Every case runs in a new selected Conda process. Original policy definitions and
their cast/autocast rules are called directly; no optimizer is constructed.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from unittest.mock import patch


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
    return digest.hexdigest()


def model_view(case,output):
    root=Path(case['run'])
    if case['model']=='XR1':return root
    view=output/'model';view.mkdir()
    checkpoint=root/'checkpoints/ckpt_40000'
    for name in ('run_config.json','stats.json','tactile_contract.json'):
        path=checkpoint/name
        if path.is_file():(view/name).symlink_to(path)
    (view/'clip.pt').symlink_to(Path(case['clip']))
    (view/'checkpoints').mkdir();(view/'checkpoints/ckpt_40000').symlink_to(checkpoint,target_is_directory=True)
    return view


def audit_weights(policy,payload):
    import torch
    from safetensors import safe_open
    actual=policy.model.state_dict();mapped=set();rows=[]
    with safe_open(str(payload),framework='pt',device='cpu') as saved:
        for name in saved.keys():
            if name not in actual:raise ValueError('Original model does not expose saved tensor: '+name)
            expected=saved.get_tensor(name);value=actual[name].detach().cpu()
            if value.shape!=expected.shape or not torch.isfinite(expected).all() or not torch.isfinite(value).all():
                raise ValueError('Saved/loaded tensor shape or finite contract differs: '+name)
            equal=torch.equal(value,expected.to(value.dtype))
            if not equal:raise ValueError('Original loader failed exact restoration after its intentional dtype conversion: '+name)
            rows.append(dict(name=name,shape=list(value.shape),saved_dtype=str(expected.dtype),
                loaded_dtype=str(value.dtype),equal_after_original_dtype_conversion=equal,
                saved_dtype_preserved=value.dtype==expected.dtype))
            mapped.add(name)
    extra=[]
    for name in set(actual)-mapped:
        aliases=[name.replace('.model.embed_tokens.weight','.lm_head.weight'),
                 name.replace('.lm_head.weight','.model.embed_tokens.weight')]
        if name=='vlm_model.lm_head.weight':aliases.append('vlm_model.model.language_model.embed_tokens.weight')
        match=next((key for key in aliases if key!=name and key in mapped and torch.equal(actual[name],actual[key])),None)
        if match is None:raise ValueError('Unaccounted persistent model tensor: '+name)
        extra.append(dict(name=name,original_tied_alias_of=match))
    return dict(saved_tensors=len(rows),all_saved_keys_restored=True,all_saved_values_finite=True,
        no_ignored_saved_keys=True,extra_model_tensors_only_original_tied_aliases=extra,
        exact_after_original_loader_cast=True,saved_dtypes_preserved=all(r['saved_dtype_preserved'] for r in rows),
        saved_dtype_counts=dict(Counter(r['saved_dtype'] for r in rows)),
        loaded_dtype_counts=dict(Counter(r['loaded_dtype'] for r in rows)),
        intentional_casts=[r for r in rows if not r['saved_dtype_preserved']],tensors=rows)


def child(case,args):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':raise ValueError('Only assigned physical GPU1 may be visible')
    import numpy as np
    import torch
    if torch.cuda.device_count()!=1:raise ValueError('Expected only one visible GPU')
    started=time.monotonic();torch.set_num_threads(2);torch.cuda.set_device(0)
    source=load_module('original_wuji_source_prepare',Path(args.sources)/'prepare.py')
    original_code,source_rows=source.verified(case['model'])
    runtime=load_module('original_wuji_profile_runtime',Path(args.runtime)/'native_policy.py')
    resources=Path(case['resources']);view=model_view(case,args.output)
    # The runtime may itself live in a standalone acceptance toolkit rather than
    # the repository tree. Rebind only its code resource resolver, after checking
    # every byte of the exact selected original version.
    bound_code=(resources/'code').resolve(strict=True)
    extension=json.loads((Path(args.sources)/'postdit_extension/provenance.json').read_text())
    for row in source_rows:
        relative=Path(*Path(row['path']).parts[1:]);expected=row['sha256']
        if case['postdit_psi'] and relative.as_posix()=='psi/models/psi0.py':
            expected=next(r['sha256'] for r in extension['files'] if r['path']=='psi0.py')
        if sha(bound_code/relative)!=expected:raise ValueError('Bound original inference CODE differs: '+str(relative))
    if case['postdit_psi']:
        fusion=next(r for r in extension['files'] if r['path']=='bench2dex_fusion.py')
        if sha(bound_code/'bench2dex_fusion.py')!=fusion['sha256']:raise ValueError('Original post-DiT fusion source differs')
    runtime.bundled_code=lambda profile:(bound_code,source_rows)
    sys.path.insert(0,str(bound_code))
    if case['model']=='XR1':sys.path.insert(0,str(bound_code/'source'))
    sys.path.insert(0,str(Path(args.data_job)))
    from inputs import Frames,sample_positions,contact_positions
    frames=Frames(case['data_view'])
    positions=contact_positions(frames,tail=63) if case['tactile'] else sample_positions(frames)
    if len(positions)!=4:raise ValueError('Four genuine task observations required')
    postdit_prompts=None;shared_policy=None
    with runtime.source_module(case['profile'],resources) as (module,profile):
        if case['postdit_psi']:
            postdit_prompts=json.loads((Path(args.sources)/'evidence/psi0-postdit-fourtask-prompts.json').read_text())
            if sha(postdit_prompts['original_clip'])!=postdit_prompts['original_clip_sha256']:
                raise ValueError('Original postdit CLIP cache differs')
            module.TASKS=postdit_prompts['tasks']
            if args.api_module:
                public=load_module('stable_original_psi_postdit_api',args.api_module)
                shared_policy=public.load_policy(resources,view,'S01','cuda:0',
                    runtime_path=Path(args.runtime)/'native_policy.py',
                    prompts_path=Path(args.sources)/'evidence/psi0-postdit-fourtask-prompts.json')
                policy=shared_policy
            else:
                from psi.models.psi0 import Psi0Model
                from bench2dex_fusion import install
                original=Psi0Model.__init__
                def initialize(self,*positional,**kwargs):
                    original(self,*positional,**kwargs);install(self,'psi0')
                with patch.object(Psi0Model,'__init__',initialize):
                    policy=module.DexPolicy(view,'ODEN','cuda:0')
        else:policy=module.DexPolicy(view,'ODEN','cuda:0')
    weights=shared_policy.load_report if shared_policy else audit_weights(policy,Path(case['payload']))
    if weights['saved_tensors']!=case['expected_tensors']:raise ValueError('Actual complete checkpoint tensor count differs')
    (args.output/'strict-load.json').write_text(json.dumps(weights,indent=2)+'\n')
    versions={name:value._version for name,value in policy.model.named_parameters()}
    buffers={name:dict(dtype=str(value.dtype),shape=list(value.shape)) for name,value in policy.model.named_buffers()}
    encoder=getattr(policy.model.stage2_model if case['model']=='XR1' else policy.model.action_header,'tactile_encoder',None)
    calls=[];encoder_outputs=[];presence_calls=[];fusion_calls=[];attention_calls=[]
    def encoder_hook(module,values):
        x=values[0].detach().float();calls.append(dict(shape=list(x.shape),sum=float(x.sum()),nonzero=int(x.count_nonzero())))
    if encoder is not None:
        encoder.register_forward_pre_hook(encoder_hook)
        def encoded_hook(module,inputs,value):encoder_outputs.append(value.detach().float().cpu().clone())
        encoder.register_forward_hook(encoded_hook)
    if case['tactile']:
        head=policy.model.stage2_model if case['model']=='XR1' else policy.model.action_header
        if hasattr(head,'tactile_fusion'):
            def fusion_hook(module,values):fusion_calls.append(dict(presence=values[2].detach().cpu().tolist(),token_shape=list(values[1].shape)))
            head.tactile_fusion.register_forward_pre_hook(fusion_hook)
        if case['model']=='Psi0':
            def head_hook(module,positional,kwargs):
                payload=kwargs.get('joint_attention_kwargs',{});present=payload.get('tactile_present')
                tokens=payload.get('tactile_tokens')
                presence_calls.append(dict(presence=None if present is None else present.detach().cpu().tolist(),
                    tokens_sha256=None if tokens is None else hashlib.sha256(tokens.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
                    tokens_dtype=None if tokens is None else str(tokens.dtype),
                    tokens_shape=None if tokens is None else list(tokens.shape)))
            head.register_forward_pre_hook(head_hook,with_kwargs=True)
            def attention_hook(module,positional,kwargs):
                mask=kwargs.get('obs_token_mask')
                attention_calls.append(None if mask is None else dict(shape=list(mask.shape),last8=mask[...,-8:].detach().cpu().tolist()))
            head.transformer_blocks[0].register_forward_pre_hook(attention_hook,with_kwargs=True)
    cases=[];actions={}
    tasks=dict(module.TASKS)
    task_extension=None
    if case['model']=='XR1':
        metadata=Path(args.sources)/'evidence/xr1-original-fourtask-tasks.provenance.json'
        task_extension=json.loads(metadata.read_text());path=metadata.parent/task_extension['path']
        if sha(path)!=task_extension['sha256']:raise ValueError('Original four-task XR configuration identity differs')
        additional=json.loads(path.read_text())
        for name in ('S02','S03','COFFEE'):
            if name not in tasks:tasks[name]=additional[name]
    for task,index in zip(('ODEN','S02','S03','COFFEE'),positions):
        if args.only_task and task!=args.only_task:continue
        observation=frames.sample(index,64 if case['model']=='Psi0' else 30)
        if shared_policy:shared_policy.set_task(task)
        else:policy.prompt=tasks[task]['prompt']
        if case['model']=='Psi0' and not shared_policy:
            cache=torch.load(view/'clip.pt',map_location='cpu',weights_only=True)
            policy.pooled=cache[policy.prompt.lower()].reshape(1,768).to('cuda:0')
        predictions={};details={};tokens={}
        modes=('real','repeat','zero','masked','masked_zero') if case['tactile'] else ('real','repeat')
        for mode in modes:
            torch.manual_seed(92731);torch.cuda.manual_seed_all(92731);random.seed(92731);np.random.seed(92731)
            tactile=observation['tactile'].copy() if case['tactile'] else None
            if mode in ('zero','masked_zero'):tactile.fill(0)
            before=len(calls)
            before_tokens=len(encoder_outputs)
            before_presence=len(presence_calls);before_fusion=len(fusion_calls);before_attention=len(attention_calls)
            if mode in ('masked','masked_zero'):
                if shared_policy:prediction=shared_policy.infer(observation['image'],observation['state'],tactile,enabled=False)
                else:
                    owner=policy.model.stage2_model if case['model']=='XR1' else policy.model
                    method='sample_actions_no_latent_token' if case['model']=='XR1' else 'predict_action'
                    original=getattr(owner,method)
                    def masked(*positional,**kwargs):
                        kwargs['tactile_present']=torch.zeros_like(kwargs['tactile_present']);return original(*positional,**kwargs)
                    with patch.object(owner,method,masked):prediction=policy.infer(observation['image'],observation['state'],tactile)
            else:prediction=policy.infer(observation['image'],observation['state'],tactile)
            expected=(30 if case['model']=='XR1' else 64,104)
            if prediction.shape!=expected or not np.isfinite(prediction).all():raise ValueError('Invalid complete physical action')
            predictions[mode]=prediction
            if len(encoder_outputs)>before_tokens:tokens[mode]=encoder_outputs[-1].numpy()
            details[mode]=dict(action_sha256=hashlib.sha256(prediction.tobytes()).hexdigest(),shape=list(prediction.shape),finite=True,
                tactile_encoder_calls=calls[before:],native_head_presence=presence_calls[before_presence:],
                native_fusion_calls=fusion_calls[before_fusion:],native_first_attention_masks=attention_calls[before_attention:],
                original_presence_argument='all_false' if mode.startswith('masked') else 'original_all_true' if case['tactile'] else None)
        distance=lambda a,b:float(np.abs(predictions[a]-predictions[b]).max())
        if distance('real','repeat')!=0:raise ValueError('Same observation/noise was not deterministic')
        extra={}
        if case['tactile']:
            if not np.count_nonzero(observation['tactile']):raise ValueError('Actual real tactile observation has no contact')
            extra=dict(real_zero_max_abs=distance('real','zero'),masked_maskedzero_max_abs=distance('masked','masked_zero'),
                actual_tactile_nonzero=int(np.count_nonzero(observation['tactile'])),
                actual_tactile_sha256=hashlib.sha256(observation['tactile'].tobytes()).hexdigest(),
                mask_values_ignored=distance('masked','masked_zero')==0,visible_tactile_effect=distance('real','zero')>0)
        np.savez(args.output/(task+'-all-modes.npz'),**predictions)
        if tokens:
            np.savez(args.output/(task+'-encoder-tokens.npz'),**tokens)
            extra['real_zero_encoder_token_max_abs']=float(np.abs(tokens['real']-tokens['zero']).max())
        actions[task]=predictions['real']
        cases.append(dict(task=task,index=index,source_prompt=observation['prompt'],original_profile_prompt=policy.prompt,
            task_configuration_source='original_postdit_training_prompts' if postdit_prompts else 'frozen_profile' if task in module.TASKS else 'explicit_original_fourtask_extension',
            source_prompt_matches_profile=observation['prompt']==policy.prompt,
            rgb_sha256=hashlib.sha256(observation['image'].tobytes()).hexdigest(),
            state_sha256=hashlib.sha256(observation['state'].tobytes()).hexdigest(),
            modes=details,repeat_max_abs=0.0,**extra))
        (args.output/'completed-observations.json').write_text(json.dumps(cases,indent=2)+'\n')
        print(json.dumps(dict(case=case['id'],task=task,full_action_shape=list(predictions['real'].shape),passed=True)),flush=True)
    if versions!={name:value._version for name,value in policy.model.named_parameters()}:raise ValueError('Prediction changed a parameter')
    artifact=args.output/'physical_actions.npz';np.savez(artifact,**actions)
    foreign={name:str(value.__file__) for name,value in sys.modules.items() if getattr(value,'__file__',None) and '/.venv' in str(value.__file__)}
    if foreign:raise ValueError('Foreign virtualenv imported')
    mask_passed=all(row.get('mask_values_ignored',True) for row in cases)
    visible=all(row.get('visible_tactile_effect',True) for row in cases)
    result=dict(passed=mask_passed and visible,diagnostic_completed=True,
        all_complete_finite_action_forwards_passed=True,same_input_noise_repeats_exact=True,
        all_mask_checks_passed=mask_passed,all_observations_have_visible_tactile_effect=visible,
        completed_observations=len(cases),four_task_admission=len(cases)==4,
        stable_public_api_module=str(args.api_module) if args.api_module else None,
        selected_task=args.only_task,case=case,original_profile=profile,actual_saved_training_step=40000,
        strict_complete_weights=weights,original_buffers=buffers,observations=cases,
        parameter_versions_unchanged=True,inference_optimizer_updates=0,fresh_training=False,
        original_policy_sha256=sha(Path(args.runtime)/'policy_reference'/case['profile']/'policy.py'),
        task_configuration_extension=task_extension,
        original_postdit_training_prompt_binding=postdit_prompts,
        verifier_sha256=sha(Path(__file__)),source_binding=json.loads((resources/'source-binding.json').read_text()),
        actual_model_source=str(Path(sys.modules[type(policy.model).__module__].__file__).resolve()),
        actual_model_source_sha256=sha(Path(sys.modules[type(policy.model).__module__].__file__)),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,
        physical_gpu='1',visible_cuda_devices=1,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),elapsed_seconds=time.monotonic()-started,
        actions_artifact=str(artifact),actions_sha256=sha(artifact),foreign_venv_modules=foreign,
        inference_mode='Original normal sampler; original RTC guidance path not exercised in this test.',
        simulator=False,scoring=False,hardware_connected=False,
        scope='Existing actual40000step original model strict reconstruction and '+str(len(cases))+' real observation action/ablation cases, zero training updates; not fresh training or closed-loop scoring.')
    (args.output/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=result['passed'],case=case['id'],report=str(args.output/'report.json'))),flush=True)
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','output','sources','runtime','data-job'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--case',required=True);p.add_argument('--child',action='store_true')
    p.add_argument('--only-task',choices=['ODEN','S02','S03','COFFEE'])
    p.add_argument('--api-module',type=Path);args=p.parse_args()
    cases=json.loads(args.plan.read_text());case=next(row for row in cases if row['id']==args.case)
    if not args.child:
        if args.output.exists():raise ValueError('Use a fresh independent output')
        occupied=subprocess.check_output(['nvidia-smi','--id=1','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if int(occupied.strip())>1024:raise ValueError('Assigned GPU1 is occupied; no process is stopped')
        args.output.mkdir(parents=True)
        prefix=Path(case['conda']);environment=dict(os.environ,CUDA_VISIBLE_DEVICES='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        for key in list(environment):
            if key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT') or key.startswith('TORCHELASTIC_'):environment.pop(key,None)
        environment['PATH']=str(prefix/'bin')+':'+environment.get('PATH','')
        runtime=Path(case['native_runtime'])
        environment['LD_PRELOAD']=str(runtime/'lib/libstdc++.so.6')
        environment['LD_LIBRARY_PATH']=str(runtime/'lib')+':'+str(prefix/'lib')
        command=[str(prefix/'bin/python'),'-B',str(Path(__file__).resolve()),*sys.argv[1:],'--child']
        print(json.dumps(dict(case=case['id'],physical_gpu=1,command=command)),flush=True)
        with (args.output/'inference.log').open('w') as log:
            code=subprocess.call(command,env=environment,stdout=log,stderr=subprocess.STDOUT)
        (args.output/'exit.json').write_text(json.dumps(dict(returncode=code))+'\n')
        raise SystemExit(code)
    else:child(case,args)
