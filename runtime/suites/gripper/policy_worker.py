"""Four-task path/prompt shim around original strict R06 neural implementations.

This is new runtime support, not the missing legacy four-task helper. Physical
state is reordered by saved names; complete actions/tactile remain unchanged.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));from runtime import REPO,PUBLIC,sha,read
sys.path.insert(0,str(HERE.parent/'dex_tac'));import native_policy
sys.path.insert(0,str(REPO/'portable/evaluation'));from policy_api import send,receive

PROFILES={
    'XR1-trained-point-gripper':dict(model='XR1',horizon=30,policy_hz=50,own_native=True,point_native=True),
    'Psi0-trained-point-gripper':dict(model='Psi0',horizon=30,policy_hz=30,own_native=True,point_native=True),
    'GR00T-trained-native-gripper':dict(model='GR00T',horizon=64,policy_hz=50,own_native=True),
    'FastWAM-trained-native-gripper':dict(model='FastWAM',horizon=32,policy_hz=50,own_native=True),
    'pi05-trained-native-gripper':dict(model='pi05',horizon=16,policy_hz=50,own_native=True),
    'XiaomiXR1-trained-native-gripper':dict(model='XiaomiXR1',horizon=30,policy_hz=30,own_native=True),
    'pi05-gripper-fourtask-shim':dict(original='pi05-gripper-tac',model='pi05',horizon=16,policy_hz=50),
    'FastWAM-gripper-fourtask-shim':dict(original='FastWAM-gripper-tac',model='FastWAM',horizon=32,policy_hz=50),
    'XiaomiXR1-gripper-fourtask-shim':dict(original='XiaomiXR1-gripper-tac',model='XiaomiXR1',horizon=30,policy_hz=30),
    'GR00T-exported-v4-gripper-tac':dict(model='GR00T',horizon=64,policy_hz=50,native_export=True),
    'GR00T-native-v4-gripper-tac':dict(model='GR00T',horizon=64,policy_hz=50,native_run=True),
}
PROTOCOL='native-public-gripper-stage-v1'


def spec_for(profile,task,step=40000):
    if profile not in PROFILES or task not in PUBLIC:raise ValueError('Unsupported gripper model/task; never fall back to Main78 or Wu104')
    native=PROFILES[profile].get('native_export') or PROFILES[profile].get('native_run') or PROFILES[profile].get('own_native')
    if type(step) is not int or (step<=0 if native else step!=40000):raise ValueError('R06 loaders require actual step40000; native exports require their explicit positive actual step, never relabeled')
    return dict(PROFILES[profile],profile=profile,task=task,tactile=True,state_dim=46,action_dim=78,
        actual_training_step=step,execution='original-collect-sync-replan10-native-timebase',
        scope='new_native_gripper_runtime_schedule_no_legacy_gr00t_equivalence' if native else 'new_fourtask_prompt_state_and_runtime_shim_not_missing_helper_equivalence')


def state_indices(names):
    # Import only the unchanged physical names, without constructing an adapter.
    import ast
    import numpy as np
    source=REPO/'runtime/scene-bundles/full40-render-control/runtime_assets/tools/g1_humanoidbench_bridge.py'
    selected=next(row for row in read(REPO/'resources/scene-bundles/full40-render-control.json')['code_files'] if row['source']==str(source.relative_to(REPO)))
    if source.stat().st_size!=selected['bytes'] or sha(source)!=selected['sha256']:raise ValueError('Original body/hand name order source changed')
    tree=ast.parse(source.read_text());nodes=[]
    for n in tree.body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('BODY_NAMES','HAND_NAMES') for t in n.targets):nodes.append(n)
        elif isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Name) and n.target.id=='BODY_NAMES':nodes.append(n)
    ns={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),ns)
    physical=ns['BODY_NAMES']+ns['HAND_NAMES']
    selected=[name.removeprefix('g1_') for name in names]
    if len(selected)!=43 or len(set(selected))!=43 or set(selected)!=set(physical):raise ValueError('Saved training names must cover every physical body29+hand14 joint exactly once')
    return np.array([physical.index(name) for name in selected]+[43,44,45],dtype=np.int64)


def validate_original_actual_step(spec,resources):
    if spec['model']=='XiaomiXR1':
        # The unchanged R06 constructor checks spec.steps (the scheduler
        # target), which cannot establish the actually completed updates.
        model=Path(resources)/'model';integrity=read(model/'final_model/integrity.json');result=read(model/'result.json')
        if type(integrity.get('step')) is not int or integrity['step']!=spec['actual_training_step'] or type(result.get('step')) is not int or result['step']!=integrity['step'] or result.get('passed') is not True:raise ValueError('Original Xiaomi gripper requires actual saved step40000, not target recipe steps')


def saved_state_names(profile,resources,policy_hz):
    """Resolve the original exports' explicit missing-name metadata binding."""
    from tactile import verified_reference
    folder,_=verified_reference();resources=Path(resources)
    info=read(resources/'model/input_meta/info.json');names=info['features']['observation.state'].get('names')
    if info.get('fps')!=policy_hz or info['features']['observation.state'].get('shape')!=[46] or info['features']['action'].get('shape')!=[78]:raise ValueError('Saved full state/action/frequency metadata differs')
    if names is not None:
        if not isinstance(names,list) or len(names)!=46:raise ValueError('Saved state46 names are incomplete')
        if names[-3:]!=['gravity_x','gravity_y','gravity_z']:raise ValueError('Saved state46 must explicitly retain final gravity_x/y/z channels')
        action_names=[f'motion_token_{i}' for i in range(64)]+[
            f'{side}_hand_{joint}_joint' for side in ('left','right')
            for joint in ('thumb_0','thumb_1','thumb_2','index_0','index_1','middle_0','middle_1')]
        if info['features']['action'].get('names')!=action_names:raise ValueError('Unknown export must explicitly declare physical DDS thumb-first actions; old index-first action labels are only admitted by the narrow original hash binding')
        return names,dict(source='saved explicit input_meta names',input_info_sha256=sha(resources/'model/input_meta/info.json'))
    binding=read(folder/'training_state_binding.json');expected=binding['saved_original_profile_metadata'].get(profile)
    if expected is None or any(sha(resources/'model/input_meta'/name)!=digest for name,digest in expected.items()):raise ValueError('Unnamed saved metadata is outside the exact original profile binding; provide explicit names through a custom adapter')
    path=folder/binding['original_training_info']
    if sha(path)!=binding['original_training_info_sha256']:raise ValueError('Original preflight state-name source changed')
    names=read(path)['features']['observation.state']['names']
    return names,dict(source='original FrozenScene preflight training metadata',source_sha256=sha(path),
                      binding_sha256=sha(folder/'training_state_binding.json'),saved_original_metadata=expected,
                      action_name_metadata_not_reinterpreted=True)


def serve_selftrained(plan,address,spec):
    import numpy as np
    source=HERE.parent/('point_policy.py' if spec.get('point_native') else 'trained_policy.py')
    helper=module('_gripper_selftrained_native',source)
    admission=helper.admit(plan['resources'],spec['model'],spec['actual_training_step']) if spec.get('point_native') else helper.admit(plan['resources'],spec['model'],'tac','gripper',spec['actual_training_step'])
    if admission!=plan['own_native_admission']:raise ValueError('Own native run/assets changed after preparation')
    policy=helper.NativePolicy(admission,plan['task'])
    identity=dict(spec,original_policy_source_sha256=sha(source),
        checkpoint=admission['files'],native_metadata=policy.metadata,prompt=policy.prompt,
        native_task_index=admission['task_bindings'][plan['task']].get('task_index'),own_saved_prompts=True)
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);connection=None;calls=0
    try:
        server.bind(str(address));Path(address).chmod(0o600);server.listen(1)
        (Path(address).parent/'policy-ready.json').write_text(json.dumps(dict(status='ready',identity=identity)))
        connection,_=server.accept();connection.settimeout(600);reset=receive(connection)
        if str(reset.get('op'))!='reset' or str(reset.get('protocol'))!=PROTOCOL or str(reset.get('task'))!=spec['task']:raise ValueError('Own native reset identity differs')
        seed=int(reset['seed']);send(connection,status='READY',identity=json.dumps(identity))
        import random
        np.random.seed(seed&0xffffffff);random.seed(seed)
        if spec['model']!='pi05':
            import torch
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        else:policy.helper.reseed(policy.policy,seed)
        while True:
            try:request=receive(connection)
            except EOFError:break
            if str(request.get('op'))!='predict' or int(request.get('sequence',-1))!=calls:raise ValueError('Own native prediction sequence differs')
            rgb,state,tactile,presence=request['rgb'],request['state'],request['tactile'],request['presence']
            if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8 or state.shape!=(46,) or state.dtype!=np.float32 or not np.isfinite(state).all():raise ValueError('Actual complete RGB/state46 required')
            if tactile.shape!=(2,1,3,11) or tactile.dtype!=np.float32 or not np.isfinite(tactile).all() or tactile.min()<0 or tactile.max()>1 or presence.shape!=(2,) or presence.dtype!=np.bool_:raise ValueError('Actual normalized tactile66 and presence required')
            action=np.asarray(policy.infer(rgb,state,tactile,presence=presence),np.float32)
            if action.shape!=(spec['horizon'],78) or not np.isfinite(action).all():raise ValueError('Complete native physical action78 required')
            send(connection,sequence=calls,actions=action);calls+=1
    finally:
        if connection is not None:connection.close()
        server.close()


def serve(plan,address):
    import numpy as np
    if plan['profile']=='Custom-gripper':
        sys.path.insert(0,str(HERE.parent));from custom_policy import serve as custom_serve
        return custom_serve(plan['custom_admission'],address)
    spec=spec_for(plan['profile'],plan['task'],plan['checkpoint_step']);resources=Path(plan['resources'])
    if spec.get('own_native'):
        return serve_selftrained(plan,address,spec)
    native=spec.get('native_export') or spec.get('native_run')
    from native_gr00t import read_saved_prompts,check_prompts
    if native:
        from native_gr00t import inspect,inspect_native_run,NativeGripperPolicy,PACKAGE
        admission=(inspect_native_run if spec.get('native_run') else inspect)(resources,plan['checkpoint'],spec['actual_training_step'])
        if any(admission[k]!=plan['native_admission'][k] for k in ('source_manifest_sha256','files','actual_training_step','saved_modality_sha256')):raise ValueError('Native gripper export/source changed after CPU admission')
        names=admission['state_names'];state_binding=dict(source='exact original native input metadata and FrozenScene preflight names',source_sha256=admission['state_name_source_sha256'],input_info_sha256=admission['saved_info_sha256'],action_names_not_reinterpreted=True)
        prompts=admission['prompts'];weights=admission['files'];original_source=PACKAGE/'groot_inference.py';seed_profile='pi05-gripper-tac'
    else:
        native_policy.reference(spec['original'])
        validate_original_actual_step(spec,resources)
        names,state_binding=saved_state_names(spec['original'],resources,spec['policy_hz'])
        prompts,_=read_saved_prompts(resources/'model/input_meta/tasks.jsonl')
        original_source=HERE.parent/'dex_tac/policy_reference'/spec['original']/'policy.py';seed_profile=spec['original']
    indices=state_indices(names[:43])
    task_indices=check_prompts(prompts);index=task_indices[plan['task']]
    if prompts[index]!=plan['prompt']:raise ValueError('Saved task prompt differs from selected frozen scene')
    policy=NativeGripperPolicy(admission,prompts[index]) if native else native_policy.load(spec['original'],resources,'R06')
    if hasattr(policy,'prompt'):policy.prompt=prompts[index]
    if not native:
        selected=(list((resources/'model/checkpoints/40000/params').rglob('*')) if spec['model']=='pi05' else
            [resources/'model/checkpoints/weights/step_040000.pt'] if spec['model']=='FastWAM' else [resources/'model/final_model/model_states.pt'])
        selected=sorted(p for p in selected if p.is_file())
        if not selected or any(p.stat().st_size==0 for p in selected):raise ValueError('Complete actual native checkpoint missing')
        weights=[dict(path=str(p.relative_to(resources)),bytes=p.stat().st_size,sha256=sha(p)) for p in selected]
    identity=dict(spec,original_policy_source_sha256=sha(original_source),
        checkpoint=weights,state_indices=indices.tolist(),saved_state_names=names,native_task_index=index,task_index_by_public_task=task_indices,normalization='unchanged original model implementation',
        input_meta_sha256=admission['saved_info_sha256'] if native else sha(resources/'model/input_meta/info.json'),state_name_binding=state_binding,prompt=prompts[index],native_metadata=getattr(policy,'metadata',{}))
    original=HERE.parent/'dex_tac/policy_reference'/seed_profile/'trial_plan.py'
    definition=importlib.util.spec_from_file_location('_gripper_original_trial_seed',original);seed_helper=importlib.util.module_from_spec(definition);definition.loader.exec_module(seed_helper)
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);connection=None;calls=0
    try:
        server.bind(str(address));Path(address).chmod(0o600);server.listen(1)
        (Path(address).parent/'policy-ready.json').write_text(json.dumps(dict(status='ready',identity=identity)))
        connection,_=server.accept();connection.settimeout(600);reset=receive(connection)
        if str(reset.get('op'))!='reset' or str(reset.get('protocol'))!=PROTOCOL or str(reset.get('task'))!=spec['task']:raise ValueError('Explicit gripper reset identity required')
        seed=int(reset['seed']);send(connection,status='READY',identity=json.dumps(identity));first=True
        while True:
            try:request=receive(connection)
            except EOFError:break
            if str(request.get('op'))!='predict' or int(request.get('sequence',-1))!=calls:raise ValueError('Gripper prediction sequence differs')
            rgb,state,tactile,presence=request['rgb'],request['state'],request['tactile'],request['presence']
            if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8 or state.shape!=(46,) or state.dtype!=np.float32 or not np.isfinite(state).all():raise ValueError('Expected actual RGB and physical state46')
            if tactile.shape!=(2,1,3,11) or tactile.dtype!=np.float32 or not np.isfinite(tactile).all() or tactile.min()<0 or tactile.max()>1 or presence.shape!=(2,) or presence.dtype!=np.bool_ or not presence.all():raise ValueError('Original R06 models require all actual normalized66 values and both sensors available')
            state=np.ascontiguousarray(state[indices])
            def infer():return policy.infer(rgb,state,index,tactile) if spec['model']=='FastWAM' else policy.infer(rgb,state,tactile)
            if first:
                infer();seed_helper.seed_generators(seed,getattr(policy,'torch',None))
                if hasattr(policy,'reseed'):policy.reseed(seed)
                first=False
            actions=np.asarray(infer(),np.float32)
            if actions.shape!=(spec['horizon'],78) or not np.isfinite(actions).all():raise ValueError('Original model did not return complete physical action78')
            send(connection,sequence=calls,actions=actions);calls+=1
    except BaseException as error:
        if connection is not None:
            try:send(connection,error=type(error).__name__+': '+str(error))
            except OSError:pass
        raise
    finally:
        if connection is not None:connection.close()
        server.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--socket',type=Path,required=True);a=p.parse_args();serve(read(a.plan),a.socket)
