"""Own XR1/Psi0 Wuji checkpoints: actual step, saved assets and native factory.

Original frozen inference classes remain unchanged. Prompts and statistics come
from this checkpoint, not another artifact. CPU admission imports no ML package.
"""
import argparse
import json
from pathlib import Path
import struct
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import native_policy
from native_groot import header,sha,read,module,REPO

ALIASES={'S01':'ODEN','S02':'S02','S03':'S03','S04':'COFFEE'}


def xr_native_config(raw):
    """The shared training config can save an unused null resource field.

    Original Wuji inference binds its own verified processor explicitly. Only
    this null metadata field may be omitted from the old dataclass decoder;
    checkpoint bytes, hyperparameters and model constructor remain unchanged.
    """
    value=dict(raw)
    if 'tokenizer_path'in value:
        if value['tokenizer_path']is not None:raise ValueError('Review a non-null XR tokenizer resource binding explicitly')
        value.pop('tokenizer_path')
    return value


def inspect(model,resources,checkpoint,step,suite):
    if model not in ('XR1','Psi0') or suite not in ('dex','tac') or type(step) is not int or not 0<step<=40000:raise ValueError('Select explicit model/suite and actual native step1..40000')
    checkpoint=Path(checkpoint).resolve(strict=True);resources=Path(resources).resolve(strict=True)
    profile=read(checkpoint/'native-profile.json')
    expected=dict(schema='humanoiddojo-selftrained-native-assets-v1',model=model,variant='fivefinger',actual_completed_updates=step,
        configured_target_updates=40000,state_dim=72,model_action_dim=104,physical_action_dim=104,horizon=30 if model=='XR1' else 64,tactile=suite=='tac')
    if any(profile.get(key)!=value for key,value in expected.items()) or type(profile.get('actual_completed_updates')) is not int or type(profile.get('tactile')) is not bool:raise ValueError('Own saved native profile differs from actual checkpoint contract')
    if str(profile.get('suite','')).lower()!=suite:raise ValueError('Saved logical suite differs')
    name=f'checkpoint-{step}' if model=='XR1' else f'ckpt_{step}'
    if checkpoint.name!=name:raise ValueError('Use actual native checkpoint-N/ckpt_N, never a40000 path alias')
    integrity=read(checkpoint/'integrity.json')
    if type(integrity.get('step')) is not int or integrity['step']!=step:raise ValueError('Actual native integrity step differs')
    assets=[]
    for name,digest in profile['inference_assets'].items():
        if Path(name).name!=name:raise ValueError('Checkpoint asset escapes its directory')
        path=checkpoint/name
        if not path.is_file() or sha(path)!=digest:raise ValueError('Own saved inference asset differs: '+name)
        assets.append(dict(path=name,bytes=path.stat().st_size,sha256=digest))
    required={'native-config.json','stats.json','training-prompts.json'}|({'run_config.json','clip.pt'} if model=='Psi0' else set())|({'tactile_contract.json'} if suite=='tac' else set())
    if not required.issubset(profile['inference_assets']):raise ValueError('Complete own saved preprocessing assets are required')
    prompts=read(checkpoint/'training-prompts.json')['tasks']
    if set(prompts)!=set(ALIASES.values()) or any(not isinstance(prompts[alias].get('prompt'),str) or not prompts[alias]['prompt'] or prompts[alias].get('public_task')!=public for public,alias in ALIASES.items()):raise ValueError('Four explicit own saved task prompt bindings are required')
    if model=='XR1':
        source=native_policy.inspect('XR1-wuji',resources)
        if not source['top_level_resources_present']:raise ValueError('Own XR1 original processor resources are missing')
        cfg=read(checkpoint/'config.json');raw=read(checkpoint/'pretrained_model/config.json')
        if (cfg['fps'],cfg['state_dim'],cfg['action_dim'],cfg['horizon'],cfg['use_tactile'])!=(50,72,104,30,suite=='tac'):raise ValueError('Own XR1 native inference shape/frequency differs')
        if any(raw.get(k)!=v for k,v in dict(max_state_dim=72,max_action_dim=104,n_action_steps=30,num_steps=10,stage1_supervised=False).items()):raise ValueError('Own saved XR1 architecture differs from supported original model')
        configured=read(checkpoint/'native-config.json')
        if any(cfg[key]!=configured[key] for key in ('fps','state_dim','action_dim','horizon','use_tactile','steps','seed')):raise ValueError('Own saved XR1 inference/training configuration differs')
        stats=read(checkpoint/'stats.json')
        import math
        f32=lambda value:struct.unpack('<f',struct.pack('<f',value))[0]
        for key,width in [('state',72),('action',104)]:
            if any(len(stats[key][name])!=width or not all(type(v) in (int,float) and math.isfinite(v) for v in stats[key][name]) for name in ('mean','std')) or any(f32(v)<f32(1e-6) for v in stats[key]['std']):raise ValueError('Own XR1 original saved normalization differs')
        feature=read(checkpoint/'data_features.json')
        names=[f'body_{i}' for i in range(29)]+[f'{side}_finger{finger}_joint{joint}' for side in ('left','right') for finger in range(1,6) for joint in range(1,5)]
        if feature.get('state_joint_names')!=names or feature.get('state_order')!=['left_leg','right_leg','waist','left_arm','right_arm','left_hand','right_hand','projected_gravity'] or feature.get('action_order')!=['motion_token','left_hand_joints','right_hand_joints'] or feature.get('action_dimensions')!=[64,20,20]:raise ValueError('Own XR1 saved full state/action order differs from original Wuji contract')
        payload=checkpoint/'pretrained_model/model.safetensors';expected_keys=835 if suite=='tac' else 815
        implementation=HERE/'policy_reference/XR1-wuji/policy.py'
    else:
        helper=native_policy.postdit_helper();_,code,rows,core=helper.validate_source(resources)
        if not all((resources/'processor'/name).is_file() for name in ('config.json','tokenizer_config.json')):raise ValueError('Own Psi0 processor resources are missing')
        source=dict(code=str(code),source_files_verified=len(rows)+1,original_core_sha256=core['sha256'])
        cfg=read(checkpoint/'run_config.json')
        if (cfg['model']['odim'],cfg['model']['action_dim'],cfg['model']['action_chunk_size'],cfg['model']['use_tactile'])!=(72,104,64,suite=='tac'):raise ValueError('Own Psi0 complete native model dimensions differ')
        configured=read(checkpoint/'native-config.json')
        if any(cfg['model'][key]!=configured['model'][key] for key in ('odim','action_dim','action_chunk_size','use_tactile','eval_diffusion_steps')):raise ValueError('Own Psi0 saved model configuration differs')
        payload=checkpoint/'model.safetensors';expected_keys=979 if suite=='tac' else 961
        implementation=native_policy.INFERENCE_SOURCE/'psi_postdit_policy.py'
    tensors=header(payload)
    if len(tensors)!=expected_keys:raise ValueError('Complete own saved native tensor inventory differs')
    if suite=='tac':
        contract=read(checkpoint/'tactile_contract.json')
        if contract['shape']!=[2,1,24,32] or contract['fps']!=(50 if model=='XR1' else 30):raise ValueError('Own saved complete Wuji tactile contract differs')
    checkpoint_files=[dict(path=str(payload.relative_to(checkpoint)),bytes=payload.stat().st_size,sha256=sha(payload))]+assets
    for name in ('integrity.json','progress.json','config.json','data_features.json','pretrained_model/config.json') if model=='XR1' else ('integrity.json',):
        path=checkpoint/name
        if path.is_file() and name not in profile['inference_assets']:checkpoint_files.append(dict(path=name,bytes=path.stat().st_size,sha256=sha(path)))
    return dict(schema='humanoiddojo-selftrained-wuji-admission-v1',profile=model+'-trained-wuji',model=model,suite=suite,
        actual_training_step=step,checkpoint=str(checkpoint),resources=str(resources),native_profile_sha256=sha(checkpoint/'native-profile.json'),
        state_dim=72,action_dim=104,horizon=expected['horizon'],policy_hz=50 if model=='XR1' else 30,tactile=suite=='tac',
        implementation_sha256=sha(implementation),source=source,prompts=prompts,files=checkpoint_files,
        saved_tensor_header_count=len(tensors),strict_tensor_load_performed=False,ml_packages_imported=False,gpu_used=False,
        scope='Own original-native checkpointN and byte-exact own inference assets/source/header only. No model construction, full parameter reload or neural/closed-loop claim.')


def validate_external(row,spec):
    expected=dict(schema='humanoiddojo-selftrained-wuji-admission-v1',profile=spec['profile'],model=spec['model'],suite=spec['suite'],
        actual_training_step=spec['actual_checkpoint_step'],state_dim=72,action_dim=104,horizon=spec['horizon'],policy_hz=spec['policy_hz'],tactile=spec['tactile'],ml_packages_imported=False,gpu_used=False)
    if any(row.get(key)!=value for key,value in expected.items()) or type(row.get('actual_training_step')) is not int or type(row.get('tactile')) is not bool:raise ValueError('Explicit own-native remote receipt identity differs')
    implementation=HERE/'policy_reference/XR1-wuji/policy.py' if spec['model']=='XR1' else native_policy.INFERENCE_SOURCE/'psi_postdit_policy.py'
    if row.get('implementation_sha256')!=sha(implementation) or not row.get('files'):raise ValueError('Own-native remote source or evidence is missing/different')
    seen=set()
    for item in row['files']:
        name=Path(item['path']);digest=item.get('sha256','')
        if name.is_absolute() or '..' in name.parts or str(name) in seen or type(item.get('bytes')) is not int or item['bytes']<=0 or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('Own-native remote file identity is invalid')
        seen.add(str(name))
    prompts=row.get('prompts',{})
    if set(prompts)!=set(ALIASES.values()) or any(prompts[alias].get('public_task')!=task or not isinstance(prompts[alias].get('prompt'),str) or not prompts[alias]['prompt'] for task,alias in ALIASES.items()):raise ValueError('Own-native remote saved task prompts are incomplete')
    return row


def prepare_resources(model,resources,output):
    binder=module('_selftrained_source_resource_binder',HERE/'evaluate.py')
    return binder.prepare_policy_resources('XR1-wuji' if model=='XR1' else 'Psi0-wuji-postdit',resources,output)


def load(admission,resources,view_root,task,device='cuda:0'):
    checkpoint=Path(admission['checkpoint']);model=admission['model'];step=admission['actual_training_step']
    fresh=inspect(model,resources,checkpoint,step,admission['suite'])
    if any(fresh[key]!=admission[key] for key in ('files','native_profile_sha256','actual_training_step','prompts')):raise ValueError('Own checkpoint/assets changed after CPU admission')
    if model=='Psi0':
        helper=native_policy.postdit_helper();view=helper.prepare_model_view(checkpoint.parent.parent,checkpoint/'clip.pt',view_root,training_step=step)
        policy=helper.load_selftrained_policy(resources,view,task,device)
        implementation=native_policy.INFERENCE_SOURCE/'psi_postdit_policy.py'
    else:
        import draccus
        native_decode=draccus.decode
        def decode(cls,value,*args,**kwargs):
            return native_decode(cls,xr_native_config(value)if getattr(cls,'__name__',None)=='Xr1Stage2Config'else value,*args,**kwargs)
        with native_policy.source_module('XR1-wuji',resources) as (original,_):
            original.TASKS=admission['prompts']
            with patch.object(draccus,'decode',decode):policy=original.DexPolicy(checkpoint,ALIASES[task],device)
        auditor=module('_selftrained_xr_complete_saved_tensor_audit',native_policy.INFERENCE_SOURCE/'weights.py')
        receipt=auditor.audit_weights(policy,checkpoint/'pretrained_model/model.safetensors')
        receipt.update(actual_completed_updates=step,configured_target_updates=40000,cache_reencoded=False,legacy_artifact_api_modified=False,
            own_saved_prompts_sha256=sha(checkpoint/'training-prompts.json'),original_inference_implementation_sha256=admission['implementation_sha256'])
        policy.load_report=receipt;implementation=HERE/'policy_reference/XR1-wuji/policy.py'
    policy.dojo_task_binding=dict(version='selftrained-native-own-prompts-v1',actual_completed_updates=step,
        own_prompt_metadata_sha256=sha(checkpoint/'training-prompts.json'),old_artifact_task_prompts_used=False)
    return policy,implementation


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=['XR1','Psi0'],required=True);p.add_argument('--resources',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--step',type=int,required=True);p.add_argument('--suite',choices=['dex','tac'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Use a new admission report')
    row=inspect(a.model,a.resources,a.checkpoint,a.step,a.suite);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(dict(status='passed_cpu_assets_header_scope',actual_training_step=row['actual_training_step'],gpu_used=False)))
