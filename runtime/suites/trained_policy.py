"""Native-v4 self-trained checkpoint admission and unmodified model inference.

The target recipe remains40000. A completed stepN, its own prompts, metadata,
normalization and complete weights travel together. Legacy artifact loaders
are not relaxed. This module does not establish training or benchmark success.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
PACKAGE=REPO/'portable/conda_training/specialized/native_v4'
MODELS={'GR00T':(64,50),'FastWAM':(32,50),'pi05':(16,50),'XiaomiXR1':(30,30)}
HELPERS={'GR00T':'groot_inference.py','FastWAM':'fastwam_inference.py','pi05':'pi05_inference.py','XiaomiXR1':'xiaomi_inference.py'}


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):digest.update(block)
    return digest.hexdigest()


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);sys.modules[name]=value;spec.loader.exec_module(value)
    return value


def verify_sources(run,plan):
    materialized=read(run/'source/materialization.json')
    helper=module('_trained_native_source_verify',PACKAGE/'materialize.py')
    _,rows=helper.verified(PACKAGE)
    if sha(PACKAGE/'provenance.json')!=plan['source_manifest_sha256'] or materialized['source_manifest_sha256']!=plan['source_manifest_sha256']:
        raise ValueError('Original source manifest changed')
    expected={row['source']:(row,raw) for row,raw in rows if helper.selected(row['path'],plan['model'],plan['suite'])}
    actual={row['source']:row for row in materialized['files']}
    if set(actual)!=set(expected):raise ValueError('Incomplete native source materialization')
    for origin,(row,raw) in expected.items():
        entry=actual[origin];path=run/'source'/entry['path']
        if not path.resolve(strict=True).is_relative_to(run/'source') or entry['original_sha256']!=row['sha256']:
            raise ValueError('Native source identity or path differs')
        bound=helper.bind_python(raw,row['path'],materialized['bindings'])[0] if path.suffix=='.py' else raw
        digest=hashlib.sha256(bound).hexdigest()
        if digest!=entry['bound_sha256']:raise ValueError('Original bound source identity differs')
        smoke=materialized.get('smoke_data_binding')
        if smoke and str(path)==smoke['path']:
            binder=module('_admitted_smoke_count',PACKAGE/'smoke_context.py')
            derived,receipt=binder.bind(bound.decode(),10)
            if any(smoke.get(k)!=v for k,v in receipt.items())or sha(path)!=hashlib.sha256(derived.encode()).hexdigest():raise ValueError('Explicit smoke metadata binding differs')
        elif sha(path)!=digest:raise ValueError('Only original path bindings are admitted')
    return materialized


def admit(run,model,suite,variant,step):
    run=Path(run).resolve(strict=True)
    if model not in MODELS or suite not in ('dex','tac') or variant not in ('fivefinger','gripper'):
        raise ValueError('Select a supported native model, suite and hand type')
    if variant=='gripper' and suite!='tac':raise ValueError('Gripper belongs to Tac')
    assets_helper=module('_trained_native_assets',PACKAGE/'inference_assets.py')
    _,native,spec,result,assets,manifest=assets_helper.admit(run,model)
    plan=read(run/'launch-plan.json');exit_report=read(run/'exit.json')
    if (plan['model'],plan['suite'],plan['variant'])!=(model,suite,variant) or exit_report.get('returncode')!=0:
        raise ValueError('Select the successfully completed native training run')
    if type(step) is not int or result['step']!=step or step<=0:
        raise ValueError('Actual completed step differs;40000 is only the scheduler target')
    if spec['tactile'] is not (suite=='tac'):raise ValueError('Saved tactile mode must be an explicit boolean')
    expected_state,expected_action=(72,104) if variant=='fivefinger' else (46,78)
    if (spec['state'],spec['action'],spec['horizon'],spec['fps'],spec['tactile'])!=(expected_state,expected_action,*MODELS[model],suite=='tac'):
        raise ValueError('Saved native embodiment/timebase/tactile contract differs')
    materialized=verify_sources(run,plan)
    binding=read(assets/'task-bindings.json')['tasks']
    tasks={'S01','S02','S03','S04'} if variant=='fivefinger' else {'I01','H05','O03','R06'}
    if set(binding)!=tasks or {v['task_index'] for v in binding.values()}!=set(range(4)):
        raise ValueError('Four original public task/index bindings are required')
    if any(v['public_task']!=k or not isinstance(v['prompt'],str) or not v['prompt'] for k,v in binding.items()):
        raise ValueError('Saved task prompt binding is incomplete')
    names=read(assets/'input_meta/info.json')['features']['observation.state'].get('names')
    if variant=='fivefinger':
        sys.path.insert(0,str(HERE/'dex_tac'))
        from native_xiaomi import canonical_names
        state_names,action_names=canonical_names()
        if names is None:
            raw=read(assets/'input_meta/raw-info.json')
            names=raw['features']['observation.state'].get('names')
            if raw['features']['action'].get('names')!=action_names:raise ValueError('Saved raw Wuji action order differs')
        if names!=state_names:raise ValueError('Native Wuji state order differs')
    else:
        helper=module('_trained_gripper_metadata',HERE/'gripper/native_gr00t.py')
        metadata=helper.metadata_binding(assets/'input_meta',policy_hz=spec['fps'],raw_info=assets/'input_meta/raw-info.json')
        state_names=metadata['state_names']
        action_names=[f'motion_token_{i}' for i in range(64)]+[f'{side}_hand_{joint}_joint' for side in ('left','right') for joint in ('thumb_0','thumb_1','thumb_2','index_0','index_1','middle_0','middle_1')]
    if model in ('GR00T','XiaomiXR1'):
        checkpoint=native/'final_model'
        weights=sorted(path for path in checkpoint.rglob('*') if path.is_file())
    elif model=='FastWAM':
        checkpoint=native/'checkpoints/weights'/f'step_{step:06d}.pt';weights=[checkpoint]
    else:
        checkpoint=native/'checkpoints'/str(step)
        if not checkpoint.is_dir():
            checkpoint=native/'checkpoints'/f'{step:06d}'
        if not checkpoint.is_dir():raise ValueError('Actual native Orbax checkpoint is missing')
        # Inference restores the complete native params tree and its assets.
        # The separate train_state item contains optimizer/resume state and is
        # not read by the original policy loader.
        weights=sorted(p for p in checkpoint.rglob('*') if p.is_file() and
                       p.relative_to(checkpoint).parts[0]!='train_state')
    if not weights:raise ValueError('Complete saved checkpoint is missing')
    files=[dict(path=str(path.relative_to(run)),bytes=path.stat().st_size,sha256=sha(path)) for path in weights]
    for name,digest in manifest['files'].items():
        path=assets/name;files.append(dict(path=str(path.relative_to(run)),bytes=path.stat().st_size,sha256=digest))
    env=read(run/'environment.json')
    environment={k:env[k] for k in ('LD_PRELOAD','LD_LIBRARY_PATH','HF_HOME','HF_HUB_CACHE') if k in env}
    return dict(schema='humanoiddojo-selftrained-native-v4-admission-v1',model=model,suite=suite,variant=variant,
        training_run=str(run),checkpoint=str(checkpoint),actual_training_step=step,target_recipe_steps=40000,
        state_dim=expected_state,action_dim=expected_action,horizon=spec['horizon'],policy_hz=spec['fps'],tactile=spec['tactile'],
        state_names=state_names,action_names=action_names,task_bindings=binding,files=files,
        spec=spec,conda_python=plan['python'],environment=environment,resources=plan['resources'],
        python_paths=env.get('PYTHONPATH','').split(os.pathsep),source_manifest_sha256=plan['source_manifest_sha256'],
        inference_helper_sha256=sha(PACKAGE/HELPERS[model]),source_materialization_sha256=sha(run/'source/materialization.json'),
        original_source_files_verified=len(materialized['files']),strict_model_reload_performed=False,
        gpu_used=False,scope='Original source/path binding, own saved assets and file identity only; strict neural load occurs in the model worker')


def validate_external(row,model,suite,variant,step):
    expected=dict(schema='humanoiddojo-selftrained-native-v4-admission-v1',model=model,suite=suite,variant=variant,actual_training_step=step,
        target_recipe_steps=40000,tactile=suite=='tac',gpu_used=False)
    if type(row.get('actual_training_step')) is not int or type(row.get('tactile')) is not bool:raise ValueError('Explicit actual step integer and tactile boolean required')
    if any(row.get(k)!=v for k,v in expected.items()) or row.get('source_manifest_sha256')!=sha(PACKAGE/'provenance.json') or row.get('inference_helper_sha256')!=sha(PACKAGE/HELPERS[model]):
        raise ValueError('Own native receipt identity/source differs')
    if not row.get('files') or not row.get('task_bindings'):raise ValueError('Own saved files and task bindings are required')
    expected_dimensions=(72,104) if variant=='fivefinger' else (46,78)
    if (row.get('state_dim'),row.get('action_dim'),row.get('horizon'),row.get('policy_hz'))!=(*expected_dimensions,*MODELS[model]):raise ValueError('Own native dimensions/timebase differ')
    names=set()
    for item in row['files']:
        path=Path(item['path']);digest=item.get('sha256','')
        if path.is_absolute() or '..' in path.parts or str(path) in names or type(item.get('bytes')) is not int or item['bytes']<=0 or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('Invalid own native file identity')
        names.add(str(path))
    return row


class NativePolicy:
    def __init__(self,admission,task):
        self.admission=admission;self.model=admission['model'];self.tactile=admission['tactile'];self.frame=0
        self.prompt=admission['task_bindings'][task]['prompt']
        sys.path[:0]=admission['python_paths']
        self.helper=module('_selftrained_native_'+self.model,PACKAGE/HELPERS[self.model])
        if self.model!='pi05':self.torch=__import__('torch')
        if self.model=='GR00T':
            self.policy,self.processor,self.spec,receipt=self.helper.load_native(Path(admission['checkpoint']),'cuda:0')
            assets=Path(admission['training_run'])/'native/inference_assets'
            self.modality=read(assets/'input_meta/modality.json')
        elif self.model=='XiaomiXR1':
            self.policy=self.helper.load_native(Path(admission['checkpoint']),'cuda:0');receipt=self.policy['receipt']
        else:
            kwargs={'foundation':admission['resources']['foundation']} if self.model=='FastWAM' else {}
            self.policy=self.helper.load_native(Path(admission['training_run']),'cuda:0',**kwargs);receipt=self.policy['receipt']
        self.metadata=dict(strict_reload=receipt,actual_training_step=admission['actual_training_step'],configured_target_updates=40000,
            own_saved_task_prompt=self.prompt,original_source_manifest_sha256=admission['source_manifest_sha256'])
        self.dojo_task_binding=admission['task_bindings'][task]
        if admission['variant']=='gripper':
            converter=module('_trained_gripper_state_mapping',HERE/'gripper/policy_worker.py')
            self.state_indices=converter.state_indices(admission['state_names'][:43])
        else:self.state_indices=None

    def infer(self,rgb,state,tactile=None,*,presence=None,seed=None):
        import numpy as np
        if self.state_indices is not None:state=state[self.state_indices]
        touch=tactile if self.tactile else None
        if self.model=='GR00T':
            action,_=self.helper.predict_raw(self.policy,self.processor,self.spec,self.modality,state,rgb,self.prompt,tactile=touch,presence=presence)
            action=action[0]
        elif self.model=='XiaomiXR1':
            enabled=True
            if presence is not None:
                present=np.asarray(presence)
                if present.shape!=(2,) or present.dtype!=np.bool_ or present[0]!=present[1]:raise ValueError('Original Xiaomi extension has one global presence switch; unequal hand presence is unsupported')
                enabled=bool(present[0])
            action=self.helper.predict_raw(self.policy,state=state,rgb=rgb,prompt=self.prompt,tactile=touch,tactile_enabled=enabled,frame_index=self.frame)
        else:
            action=self.helper.predict_raw(self.policy,state=state,rgb=rgb,prompt=self.prompt,tactile=touch,presence=presence,seed=seed)
        self.frame+=1
        return action


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--model',choices=list(MODELS),required=True)
    parser.add_argument('--suite',choices=['dex','tac'],required=True);parser.add_argument('--variant',choices=['fivefinger','gripper'],required=True)
    parser.add_argument('--step',type=int,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Use a new native admission report')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(admit(args.run,args.model,args.suite,args.variant,args.step),indent=2)+'\n')
