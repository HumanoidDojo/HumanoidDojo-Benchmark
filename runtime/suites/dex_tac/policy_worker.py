"""One original Wuji neural policy in its selected Conda Python; no controls."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate import REPO,PROTOCOL,ALIASES,contract,read,write,sha,module
import native_policy
sys.path.insert(0,str(REPO/'portable/evaluation'))
from policy_api import send,receive


def checkpoint_identity(spec,resources,checkpoint):
    root=Path(checkpoint) if checkpoint else resources/'model'
    if spec['model']=='XR1':
        if read(root/'progress.json').get('global_step')!=40000 or read(root/'integrity.json').get('step')!=40000:
            raise ValueError('Original XR1 step40000 profile requires saved progress/integrity for actual step40000')
        selected=[root/'pretrained_model/model.safetensors']
    elif spec['model']=='Psi0':
        saved=root/'checkpoints/ckpt_40000'
        receipts=[p for p in [root/'integrity.json',saved/'integrity.json'] if p.is_file()]
        if not receipts or any(read(p).get('step')!=40000 for p in receipts):raise ValueError('Original Psi0 step40000 integrity is required')
        selected=[saved/'model.safetensors',root/'clip.pt']
    elif spec['model']=='FastWAM':selected=[root/'checkpoints/weights/step_040000.pt']
    else:
        if read(root/'checkpoints/40000/integrity.json').get('step')!=40000:raise ValueError('Original pi05 step40000 integrity is required')
        selected=sorted(p for p in (root/'checkpoints/40000/params').rglob('*') if p.is_file())
    if not selected or any(not p.is_file() or p.stat().st_size==0 for p in selected):raise ValueError('Complete original checkpoint weights are missing')
    selected.extend(p for p in root.rglob('*') if p.is_file() and p.suffix in ('.json','.yaml','.yml','.txt','.model')
                    and not any(part in ('cache','.cache','__pycache__') for part in p.relative_to(root).parts))
    selected=sorted(set(selected))
    rows=[dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=sha(p)) for p in selected]
    return dict(root=str(root.resolve()),step=40000,files=rows,
                fingerprint_sha256=__import__('hashlib').sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())


def imported_sources(resources):
    """Record imported original model/extension code, without changing imports."""
    roots=[p.resolve() for p in [resources/'source',resources/'code',resources/'model/runtime_contract'] if p.is_dir()]
    files={}
    for value in list(sys.modules.values()):
        name=getattr(value,'__file__',None)
        if not isinstance(name,(str,os.PathLike)):continue
        path=Path(name).resolve()
        if path.suffix=='.py' and path.is_file() and any(path.is_relative_to(root) for root in roots):
            files[str(path)]=dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))
    return sorted(files.values(),key=lambda row:row['path'])


def saved_pi_task_prompt(resources,spec):
    path=resources/'model/input_meta/tasks.jsonl'
    prompts=[json.loads(line)['task'] for line in path.read_text().splitlines() if line.strip()]
    expected=[row['prompt'] for row in read(REPO/'extensions/scoring/scene-tasks.json')['tasks']]
    if prompts!=expected:raise ValueError('Native saved four-task prompt order differs from frozen Wuji tasks')
    return prompts[spec['tasks'].index(spec['task'])],dict(version='pi05-wuji-fourtask-saved-prompt-shim-v1',
        original_profile=spec['original_profile'],constructor_task='S04',actual_task=spec['task'],
        source_metadata_sha256=sha(path),original_neural_implementation_unchanged=True,
        original_fourtask_runtime_equivalence=False)


def serve(plan_path,address):
    import numpy as np
    plan=read(plan_path);spec=contract(plan['profile'],plan['suite'],plan['task'],plan['checkpoint_step'],plan.get('execution'))
    resources=Path(plan['resources']);checkpoint=plan.get('checkpoint')
    if spec['model'] in ('XR1','Psi0') and not checkpoint:raise ValueError('This native policy requires a checkpoint directory')
    if spec['model']=='XR1':
        config=read(Path(checkpoint)/'config.json')
        if config.get('steps')!=40000:raise ValueError('Original XR1 profile requires its original 40000-step config, without rewriting it')
    if spec.get('own_native'):
        helper=module('_worker_own_native_v4',HERE.parent/'trained_policy.py')
        prepared=plan['own_native_admission']
        admission=helper.admit(resources,spec['model'],spec['suite'],'fivefinger',spec['actual_checkpoint_step'])
        if admission!=prepared:raise ValueError('Own native run changed after admission')
        policy=helper.NativePolicy(admission,spec['task']);policy_source=HERE.parent/'trained_policy.py'
        weights=dict(root=admission['training_run'],step=admission['actual_training_step'],files=admission['files']);seed_profile='XR1-wuji'
    elif spec.get('self_trained'):
        import self_trained
        prepared=plan['self_admission']
        policy,policy_source=self_trained.load(prepared,resources,Path(address).parent/'own-model-view',spec['task'])
        weights=dict(root=prepared['checkpoint'],step=prepared['actual_training_step'],files=prepared['files'])
        seed_profile='XR1-wuji' if spec['model']=='XR1' else 'Psi0-wuji'
    elif spec.get('native_v4'):
        if spec.get('native_kind')=='xiaomi':
            from native_xiaomi import inspect,NativeXiaomiPolicy as NativeGrootPolicy,PACKAGE
        else:from native_groot import inspect,NativeGrootPolicy,PACKAGE
        admission=inspect(resources,checkpoint,spec['actual_checkpoint_step'],spec['suite'])
        prepared=plan.get('native_admission')
        if prepared and any(admission[k]!=prepared[k] for k in ('source_manifest_sha256','shards','metadata','actual_training_step','modality_sha256')):raise ValueError('Native export/source changed after CPU admission')
        weights=dict(root=admission['checkpoint'],step=admission['actual_training_step'],files=admission['shards'],metadata=admission['metadata'])
        prompt=next(row['prompt'] for row in read(REPO/'extensions/scoring/scene-tasks.json')['tasks'] if row['id']==spec['task'])
        policy=NativeGrootPolicy(admission,prompt)
        policy_source=PACKAGE/('xiaomi_inference.py' if spec.get('native_kind')=='xiaomi' else 'groot_inference.py');seed_profile='XR1-wuji';native_policy.reference(seed_profile)
    elif spec.get('postdit'):
        weights=checkpoint_identity(spec,resources,checkpoint)
        native_policy.inspect_postdit(resources)
        policy=native_policy.postdit_helper().load_policy(resources,checkpoint,spec['task'])
        policy_source=native_policy.INFERENCE_SOURCE/'psi_postdit_policy.py';seed_profile='Psi0-wuji'
        policy.dojo_task_binding=dict(version='psi0-original-wuji-postdit-979-v1',
            prompt_binding_sha256='60a89bf7534d2f30aec8e4907730c487871b5eb2f2215c48c6fd284bb134a741',
            original_concat_profile_modified=False)
    else:
        weights=checkpoint_identity(spec,resources,checkpoint)
        source_profile=spec.get('original_profile',spec['profile'])
        policy=native_policy.load(source_profile,resources,'S04' if spec.get('task_prompt_shim') else spec['task'],model_dir=checkpoint)
        policy_source=HERE/'policy_reference'/source_profile/'policy.py';seed_profile=source_profile
        if spec.get('task_prompt_shim'):
            policy.prompt,policy.dojo_task_binding=saved_pi_task_prompt(resources,spec)
    if hasattr(policy,'tactile') and bool(policy.tactile)!=spec['tactile']:raise ValueError('Checkpoint tactile mode differs from selected suite')
    index=spec['tasks'].index(spec['task']) if spec['model']=='FastWAM' and not spec.get('own_native') else None
    prompts=[json.loads(line)['task'] for line in (resources/'model/input_meta/tasks.jsonl').read_text().splitlines() if line.strip()] if spec['model']=='FastWAM' and not spec.get('own_native') else None
    if prompts is not None:
        tasks=read(HERE/'policy_reference'/spec['profile']/'tasks.json')
        if len(prompts)!=4 or any(prompts[i]!=tasks[ALIASES[task]]['prompt'] for i,task in enumerate(spec['tasks'])):
            raise ValueError('Native FastWAM saved task-index/prompt order differs')
    seed_helper=module('original_trial_seed',HERE/'policy_reference'/seed_profile/'trial_plan.py')
    identity=dict(profile=spec['profile'],model=spec['model'],state_dim=72,action_dim=104,horizon=spec['horizon'],
                  policy_hz=spec['policy_hz'],tactile=spec['tactile'],task=spec['task'],
                  checkpoint_step_contract=spec['checkpoint_step_contract'],
                  native_policy_source_sha256=sha(policy_source),actual_training_step=spec['actual_checkpoint_step'],
                  execution_schedule=dict(execution=spec['execution'],mode=spec['mode'],policy_hz=spec['policy_hz'],horizon=spec['horizon'],scope=spec.get('schedule_scope','original_legacy_profile')),
                  native_metadata=getattr(policy,'metadata',getattr(policy,'load_report',{})),
                  native_load_report=getattr(policy,'load_report',{}),
                  model_prompt=getattr(policy,'prompt',None),task_binding=getattr(policy,'dojo_task_binding',None),
                  checkpoint=weights,
                  imported_model_sources=imported_sources(resources),
                  worker_source_sha256=sha(Path(__file__)),weights_strictly_loaded_by_original_implementation=True)
    server=connection=None;calls=0;seed=None;first=True
    def infer(rgb,state,tactile,rtc):
        if spec.get('own_native'):return policy.infer(rgb,state,tactile if spec['tactile'] else None)
        if spec['model']=='FastWAM':
            return policy.infer(rgb,state,index,tactile) if spec['tactile'] else policy.infer(rgb,state,index)
        if spec['model']=='pi05':
            return policy.infer(rgb,state,tactile) if spec['tactile'] else policy.infer(rgb,state)
        return policy.infer(rgb,state,tactile if spec['tactile'] else None,**rtc)
    try:
        server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(str(address));os.chmod(address,0o600);server.listen(1)
        write(Path(address).parent/'policy-ready.json',dict(status='ready',identity=identity))
        connection,_=server.accept();connection.settimeout(600)
        reset=receive(connection)
        if str(reset.get('op'))!='reset' or str(reset.get('protocol'))!=PROTOCOL or str(reset.get('task'))!=spec['task']:
            raise ValueError('Explicit native Wuji reset/protocol/task required')
        seed=int(reset['seed'])
        send(connection,status='READY',identity=json.dumps(identity))
        while True:
            try:request=receive(connection)
            except EOFError:break
            if str(request.get('op'))!='predict' or int(request['sequence'])!=calls:raise ValueError('Native prediction sequence differs')
            rgb,state,tactile=request['rgb'],request['state'],request['tactile']
            if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8 or state.shape!=(72,) or not np.isfinite(state).all():raise ValueError('Expected actual RGB/state72')
            if tactile.shape!=(2,1,24,32) or tactile.dtype!=np.float32 or not np.isfinite(tactile).all() or tactile.min()<0 or tactile.max()>1:raise ValueError('Expected actual normalized Wuji tactile map')
            rtc={key:request[key] for key in ('previous','previous_shift','inference_delay') if key in request}
            rtc={key:int(value) if key!='previous' else value for key,value in rtc.items()}
            if rtc and spec['model']!='Psi0':raise ValueError('RTC is only supported by the original Psi0 profile')
            if first:
                # Original warmup precedes the recorded trial seed.
                warm=infer(rgb,state,tactile,{})
                if spec['model']=='XR1':infer(rgb,state,tactile,{})
                if spec['model']=='Psi0':infer(rgb,state,tactile,dict(previous=warm,previous_shift=15,inference_delay=6))
                seed_helper.seed_generators(seed,getattr(policy,'torch',None))
                if spec['model']=='pi05' and not spec.get('own_native'):policy.reseed(seed)
                if spec.get('own_native') and spec['model']=='pi05':policy.helper.reseed(policy.policy,seed)
                first=False
            action=np.asarray(infer(rgb,state,tactile,rtc),dtype=np.float32)
            if action.shape!=(spec['horizon'],104) or not np.isfinite(action).all():raise ValueError('Original policy did not produce finite Wuji action104')
            send(connection,sequence=calls,actions=action);calls+=1
    except BaseException as error:
        if connection is not None:
            try:send(connection,error=type(error).__name__+': '+str(error))
            except OSError:pass
        raise
    finally:
        if connection is not None:connection.close()
        if server is not None:server.close()
        write(Path(address).parent/'policy-complete.json',dict(calls=calls,identity=identity))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--socket',type=Path,required=True);args=parser.parse_args();serve(args.plan,args.socket)
