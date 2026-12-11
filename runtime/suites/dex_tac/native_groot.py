"""Native-v4 Wuji GR00T layout/source admission, without importing ML packages."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
PACKAGE=REPO/'portable/conda_training/specialized/native_v4'
STATES=dict(left_leg=(0,6),right_leg=(6,12),waist=(12,15),left_arm=(15,22),right_arm=(22,29),left_hand=(29,49),right_hand=(49,69),projected_gravity=(69,72))
ACTIONS=dict(motion_token=(0,64),left_hand_joints=(64,84),right_hand_joints=(84,104))


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def header(path):
    """Validate real safetensors headers/ranges; this is not a tensor-value load."""
    sizes={'BOOL':1,'U8':1,'I8':1,'I16':2,'U16':2,'F16':2,'BF16':2,'I32':4,'U32':4,'F32':4,'I64':8,'U64':8,'F64':8}
    path=Path(path)
    with path.open('rb') as stream:
        length=stream.read(8)
        if len(length)!=8:raise ValueError('Truncated safetensors header')
        size,=struct.unpack('<Q',length)
        if not 2<=size<=64<<20:raise ValueError('Invalid safetensors header size')
        raw=stream.read(size)
        if len(raw)!=size:raise ValueError('Truncated safetensors metadata')
    data=json.loads(raw);rows={};ranges=[]
    for key,value in data.items():
        if key=='__metadata__':continue
        shape=value['shape'];a,b=value['data_offsets'];dtype=value['dtype']
        if dtype not in sizes or any(type(n) is not int or n<0 for n in shape) or type(a) is not int or type(b) is not int or a<0 or b<a or b-a!=math.prod(shape)*sizes[dtype]:raise ValueError('Invalid safetensors tensor contract')
        rows[key]=dict(shape=shape,dtype=dtype);ranges.append((a,b))
    end=0
    for a,b in sorted(ranges):
        if a!=end:raise ValueError('Overlapping or missing tensor byte ranges')
        end=b
    if not rows or path.stat().st_size!=8+size+end:raise ValueError('Missing/trailing safetensors tensor bytes')
    return rows


def saved_contract(checkpoint,step,suite,modality,*,variant='five-finger'):
    checkpoint=Path(checkpoint);spec=read(checkpoint/'adapter_config.json');config=read(checkpoint/'config.json')
    if type(step) is not int or step<=0:raise ValueError('Explicit actual saved training step is required')
    if variant=='five-finger':states,actions,state_dim,action_dim,shape=STATES,ACTIONS,72,104,[2,1,24,32]
    elif variant=='gripper':
        states=dict(left_leg=(0,6),right_leg=(6,12),waist=(12,15),left_arm=(15,22),right_arm=(22,29),left_hand=(29,36),right_hand=(36,43),projected_gravity=(43,46))
        actions=dict(motion_token=(0,64),left_hand_joints=(64,71),right_hand_joints=(71,78));state_dim,action_dim,shape=46,78,[2,1,3,11]
        if suite!='tac':raise ValueError('Gripper native support requires its complete tactile contract')
    else:raise ValueError('Select explicit native hand variant')
    if (spec.get('model'),spec.get('state'),spec.get('action'),spec.get('horizon'),spec.get('fps'),spec.get('category'))!=('GR00T',state_dim,action_dim,64,50,variant):raise ValueError('Expected complete native-v4 '+variant+' state/action/h64/50Hz export')
    if type(spec.get('tactile')) is not bool or spec['tactile']!=(suite=='tac') or suite not in ('dex','tac'):raise ValueError('Native checkpoint tactile mode differs from selected suite')
    if spec['tactile'] and spec.get('shape')!=shape:raise ValueError('Complete native tactile shape is required')
    if any(config.get(k)!=v for k,v in dict(action_horizon=64,max_state_dim=132,max_action_dim=132).items()):raise ValueError('Saved native model dimensions differ')
    if type(config.get('num_inference_timesteps')) is not int or config['num_inference_timesteps']<=0:raise ValueError('Saved sampling step count is missing')
    processor=read(checkpoint/'processor_config.json')['processor_kwargs'];mc=processor['modality_configs']['new_embodiment']
    if any(processor.get(k)!=v for k,v in dict(max_state_dim=132,max_action_dim=132,max_action_horizon=64).items()):raise ValueError('Saved processor padding/horizon differs from original native model')
    for kind,expected in [('state',states),('action',actions)]:
        if list(mc[kind]['modality_keys'])!=list(expected) or list(modality[kind])!=list(expected):raise ValueError('Saved modality order differs from complete native Wuji order')
        for key,(a,b) in expected.items():
            if (modality[kind][key]['start'],modality[kind][key]['end'])!=(a,b):raise ValueError('Native modality slice differs')
    if mc['action']['delta_indices']!=list(range(64)) or mc['state']['delta_indices']!=[0] or mc['video']['delta_indices']!=[0] or mc['video']['modality_keys']!=['ego_view']:raise ValueError('Native current-frame/horizon contract differs')
    if len(mc['action']['action_configs'])!=3 or any(c.get('rep')!='ABSOLUTE' or c.get('type')!='NON_EEF' or c.get('format')!='DEFAULT' for c in mc['action']['action_configs']):raise ValueError('Expected original absolute native action groups')
    stats=read(checkpoint/'statistics.json')['new_embodiment']
    for kind,expected in [('state',states),('action',actions)]:
        for key,(a,b) in expected.items():
            required={'q01','q99'} if processor.get('use_percentiles') else {'mean','std'}
            if not required.issubset(stats[kind][key]):raise ValueError('Saved normalization fields are missing')
            for stat,values in stats[kind][key].items():
                if stat in ('mean','std','min','max','q01','q99') and (len(values)!=b-a or not all(type(v) in (int,float) and math.isfinite(v) for v in values)):raise ValueError('Saved normalization dimensions/finite values differ')
    return spec,dict(flow_steps=config['num_inference_timesteps'],processor_kwargs_sha256=hashlib.sha256(json.dumps(processor,sort_keys=True).encode()).hexdigest(),
        normalization={k:processor.get(k) for k in ('use_percentiles','use_mean_std','clip_outliers','letter_box_transform','strict_action_padding_mask')},
        state_keys=list(states),action_keys=list(actions))


def inspect(training_run,checkpoint,step,suite,package=PACKAGE,*,variant='five-finger'):
    run=Path(training_run).resolve(strict=True);package=Path(package).resolve(strict=True)
    plan=read(run/'launch-plan.json');materialized=read(run/'source/materialization.json');result=read(run/'native/result.json')
    expected=Path(plan['native_output'])/'final_model';checkpoint=Path(checkpoint).resolve(strict=True) if checkpoint else expected.resolve(strict=True)
    if checkpoint!=expected.resolve(strict=True) or result.get('passed') is not True or type(result.get('step')) is not int or result['step']!=step:raise ValueError('Actual native result step/checkpoint differs; never use target40000 as saved step')
    expected_variant='fivefinger' if variant=='five-finger' else 'gripper' if variant=='gripper' else None
    if expected_variant is None or plan['model']!='GR00T' or plan['variant']!=expected_variant or plan['suite']!=suite or materialized['model']!='GR00T' or materialized['suite']!=suite:raise ValueError('Training-run model/suite/variant differs')
    if Path(sys.prefix).resolve()!=Path(plan['conda_prefix']).resolve():raise ValueError('Use the same selected model Conda prefix as the native training run')
    if list(sys.version_info[:2])!=[int(x) for x in materialized['python'].split()[0].split('.')[:2]]:raise ValueError('Run native admission with the original model Conda Python ABI')
    helper=module('_wuji_verified_materializer',package/'materialize.py');manifest,canonical=helper.verified(package)
    if sha(package/'provenance.json')!=plan['source_manifest_sha256'] or materialized['source_manifest_sha256']!=plan['source_manifest_sha256']:raise ValueError('Original native source manifest differs')
    selected={row['source']:(row,raw) for row,raw in canonical if helper.selected(row['path'],'GR00T',suite)}
    actual={row['source']:row for row in materialized['files']}
    if set(selected)!=set(actual):raise ValueError('Incomplete native source materialization')
    verified=[]
    for origin,(row,raw) in selected.items():
        entry=actual[origin];path=run/'source'/entry['path']
        if not path.resolve().is_relative_to(Path(materialized['project']).resolve()) or entry['original_sha256']!=row['sha256']:raise ValueError('Native source binding escapes selected project')
        bound,_,_=helper.bind_python(raw,row['path'],materialized['bindings']) if path.suffix=='.py' else (raw,[],[])
        digest=hashlib.sha256(bound).hexdigest()
        if digest!=entry['bound_sha256'] or sha(path)!=digest:raise ValueError('Native source is not the original with path-only binding: '+entry['path'])
        verified.append(dict(path=str(path),sha256=digest))
    project=Path(materialized['project']);job=Path(plan['job']);core=project/'jobs/oden_wuji104_newstore50_groot17_40k_20261129_8gpu/code'
    if job!=project/'jobs/dex_bench2dex_v4_16runs_20261205':raise ValueError('Unexpected native job topology')
    paths=[job/'reference/gripper/groot',job/'reference/gripper/common',job,core] if variant=='gripper' else [job/'groot',job,job/'common',core]
    if any(not p.is_dir() for p in paths):raise ValueError('Original OLD source/extension paths are missing')
    modality_path=run/'native/input_view/meta/modality.json';modality=read(modality_path)
    spec,contract=saved_contract(checkpoint,step,suite,modality,variant=variant)
    if spec!=plan['specification']:raise ValueError('Saved adapter configuration differs from original training specification')
    index=checkpoint/'model.safetensors.index.json'
    mapping=read(index)['weight_map'] if index.is_file() else {key:'model.safetensors' for key in header(checkpoint/'model.safetensors')}
    keys=set();shards=[]
    for name in sorted(set(mapping.values())):
        relative=Path(name);path=(checkpoint/relative).resolve(strict=True)
        if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(checkpoint):raise ValueError('Unsafe saved shard path')
        tensors=header(path)
        if set(tensors)!={key for key,value in mapping.items() if value==name} or keys&set(tensors):raise ValueError('Shard/index key inventory differs')
        keys.update(tensors);shards.append(dict(path=name,bytes=path.stat().st_size,sha256=sha(path),tensors=len(tensors)))
    if not keys or keys!=set(mapping):raise ValueError('Incomplete saved native tensor inventory')
    metadata=[dict(path=p.name,sha256=sha(p)) for p in sorted(checkpoint.glob('*.json'))]
    env=read(run/'environment.json');allowed={key:env[key] for key in ('LD_PRELOAD','LD_LIBRARY_PATH','HF_HUB_CACHE') if key in env}
    ml=[name for name in sys.modules if name.split('.')[0] in ('torch','jax','tensorflow','transformers','gr00t')]
    if ml:raise ValueError('CPU saved-layout admission must run without importing ML packages')
    return dict(schema='humanoiddojo-native-gr00t-gripper-admission-v1' if variant=='gripper' else 'humanoiddojo-native-gr00t-wuji-admission-v1',training_run=str(run),checkpoint=str(checkpoint),actual_training_step=step,
        model='GR00T',suite=suite,tactile=spec['tactile'],state_dim=spec['state'],action_dim=spec['action'],horizon=64,policy_hz=50,
        formal40000_model=step==40000,spec=spec,modality=modality,python_paths=list(map(str,paths)),source_files=verified,
        source_manifest_sha256=plan['source_manifest_sha256'],environment=allowed,modality_sha256=sha(modality_path),
        actual_training_result_sha256=sha(run/'native/result.json'),training_launch_plan_sha256=sha(run/'launch-plan.json'),target_recipe_steps=spec['steps'],
        saved_contract=contract,shards=shards,metadata=metadata,header_tensor_keys=len(keys),
        layout_valid=True,strict_tensor_load_performed=False,ml_packages_imported=bool(ml),gpu_used=False,
        scope='CPU saved-layout/header/source/path-only-binding admission. Original helper performs complete model-key/tensor/dtype load later; this is not a neural forward or closed-loop proof.')


class NativeGrootPolicy:
    """Lazy GPU binding to the separately tested, original native inference path."""
    def __init__(self,admission,prompt):
        for name,value in list(sys.modules.items()):
            if name=='gr00t' or name.startswith('gr00t.'):
                origin=getattr(value,'__file__',None)
                if origin and not Path(origin).resolve().is_relative_to(Path(admission['python_paths'][-1]).resolve()):raise ValueError('Foreign GR00T core already imported')
        sys.path[:0]=admission['python_paths']
        self.helper=module('_wuji_original_native_groot_inference',PACKAGE/'groot_inference.py')
        self.model,self.processor,self.spec,receipt=self.helper.load_native(Path(admission['checkpoint']),'cuda:0')
        self.torch=__import__('torch');self.tactile=self.spec['tactile'];self.prompt=prompt;self.modality=admission['modality']
        self.metadata=dict(actual_training_step=admission['actual_training_step'],formal40000_model=admission['formal40000_model'],
            strict_reload=receipt,original_sampling_steps=admission['saved_contract']['flow_steps'],
            original_processor_eval=True,tactile_scaling='No added scaling; native FP32 TacMap passes to original processor/head',
            source_manifest_sha256=admission['source_manifest_sha256'],native_inference_helper_sha256=sha(PACKAGE/'groot_inference.py'))
        self.last_details=None
    def infer(self,rgb,state,tactile=None):
        import numpy as np
        action,self.last_details=self.helper.predict_raw(self.model,self.processor,self.spec,self.modality,state,rgb,self.prompt,
            tactile=tactile if self.tactile else None,presence=np.ones(2,dtype=bool) if self.tactile else None)
        return action[0]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training-run',type=Path,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--step',type=int,required=True);p.add_argument('--suite',choices=['dex','tac'],required=True);p.add_argument('--package',type=Path,default=PACKAGE);p.add_argument('--output',type=Path);a=p.parse_args();row=inspect(a.training_run,a.checkpoint,a.step,a.suite,a.package)
    if a.output:a.output.write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps({k:v for k,v in row.items() if k not in ('source_files','spec','modality','environment')}))
