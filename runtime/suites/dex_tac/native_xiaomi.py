"""Native-v4 Wuji noTac Xiaomi path/checkpoint admission and inference binding.

CPU admission uses weights_only/mmap checkpoint metadata, never constructs a
model or runs CUDA. The separately verified helper performs the full strict
model reload and original physical action prediction in the model worker.
"""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from native_groot import REPO,PACKAGE,STATES,ACTIONS,read,sha,module


def canonical_names():
    source=REPO/'runtime/scene-bundles/full40-render-control/runtime_assets/tools/g1_humanoidbench_bridge.py'
    pin=next(row for row in read(REPO/'resources/scene-bundles/full40-render-control.json')['code_files'] if row['source']==str(source.relative_to(REPO)))
    if sha(source)!=pin['sha256']:raise ValueError('Canonical body order source changed')
    nodes=[]
    for node in ast.parse(source.read_text()).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BODY_NAMES' for t in node.targets):nodes.append(node)
        elif isinstance(node,ast.AugAssign) and isinstance(node.target,ast.Name) and node.target.id=='BODY_NAMES':nodes.append(node)
    ns={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),ns)
    hands=[f'{side}_finger{finger}_joint{joint}' for side in ('left','right') for finger in range(1,6) for joint in range(1,5)]
    return ns['BODY_NAMES']+hands+['gravity_x','gravity_y','gravity_z'],[f'motion_token_{i}' for i in range(64)]+hands


def inspect(training_run,checkpoint,step,suite,package=PACKAGE):
    run=Path(training_run).resolve(strict=True);package=Path(package).resolve(strict=True)
    plan=read(run/'launch-plan.json');materialized=read(run/'source/materialization.json');result=read(run/'native/result.json')
    expected=(Path(plan['native_output'])/'final_model').resolve(strict=True)
    checkpoint=Path(checkpoint).resolve(strict=True) if checkpoint else expected
    if checkpoint!=expected or type(step) is not int or step<=0 or result.get('passed') is not True or type(result.get('step')) is not int or result['step']!=step:raise ValueError('Actual native completed step/checkpoint differs')
    if suite!='dex' or (plan['model'],plan['suite'],plan['variant'])!=('XiaomiXR1','dex','fivefinger') or (materialized['model'],materialized['suite'])!=('XiaomiXR1','dex'):raise ValueError('Only complete native Xiaomi Wuji noTac exports are supported')
    if Path(sys.prefix).resolve()!=Path(plan['conda_prefix']).resolve() or list(sys.version_info[:2])!=[int(s) for s in materialized['python'].split()[0].split('.')[:2]]:raise ValueError('Use the exact model Conda prefix and Python ABI from its training run')
    helper=module('_xiaomi_verified_materializer',package/'materialize.py');_,canonical=helper.verified(package)
    if sha(package/'provenance.json')!=plan['source_manifest_sha256'] or materialized['source_manifest_sha256']!=plan['source_manifest_sha256']:raise ValueError('Original native source manifest differs')
    selected={row['source']:(row,raw) for row,raw in canonical if helper.selected(row['path'],'XiaomiXR1',suite)}
    actual={row['source']:row for row in materialized['files']}
    if set(selected)!=set(actual):raise ValueError('Incomplete original Xiaomi source materialization')
    verified=[]
    for origin,(row,raw) in selected.items():
        entry=actual[origin];path=run/'source'/entry['path']
        if not path.resolve().is_relative_to(Path(materialized['project']).resolve()) or entry['original_sha256']!=row['sha256']:raise ValueError('Native source escapes the admitted project')
        bound,_,_=helper.bind_python(raw,row['path'],materialized['bindings']) if path.suffix=='.py' else (raw,[],[])
        digest=__import__('hashlib').sha256(bound).hexdigest()
        if digest!=entry['bound_sha256'] or sha(path)!=digest:raise ValueError('Native source is not original with path-only binding')
        verified.append(dict(path=str(path),sha256=digest))
    project=Path(materialized['project']);job=Path(plan['job']);core=project/'jobs/xiaomi_xr1_oden50_40k_20261130/code/xr1'
    paths=[core,job/'xiaomi',job,job/'common']
    if job!=project/'jobs/dex_bench2dex_v4_16runs_20261205' or any(not p.is_dir() for p in paths):raise ValueError('Original OLD Xiaomi source topology is missing')
    spec=read(checkpoint/'model_config.json');integrity=read(checkpoint/'integrity.json')
    if spec!=plan['specification'] or (spec.get('model'),spec.get('state'),spec.get('action'),spec.get('horizon'),spec.get('fps'),spec.get('category'),spec.get('tactile'))!=('XiaomiXR1',72,104,30,30,'five-finger',False):raise ValueError('Complete native Wuji72/104 noTac30Hz/h30 contract differs')
    if type(integrity.get('step')) is not int or integrity['step']!=step:raise ValueError('Saved actual step differs; target40000 is not the actual checkpoint step')
    view=Path(spec['view']);modality=read(view/'meta/modality.json')
    for kind,expected_groups in [('state',STATES),('action',ACTIONS)]:
        if list(modality[kind])!=list(expected_groups) or any((modality[kind][key]['start'],modality[kind][key]['end'])!=(a,b) for key,(a,b) in expected_groups.items()):raise ValueError('Saved native modality order/slices differ')
    state_names,action_names=canonical_names();episodes=read(view/'episodes.json');datasets=sorted({row['source_dataset'] for row in episodes});metadata=[]
    if len(datasets)!=4:raise ValueError('Expected all four original source task metadata records')
    for name in datasets:
        path=Path(name)/'meta/info.json';info=read(path)
        if info.get('fps')!=30 or info['features']['observation.state'].get('names')!=state_names or info['features']['action'].get('names')!=action_names:raise ValueError('Original dataset joint/action names or frequency differ from live physical contract')
        metadata.append(dict(path=str(path),sha256=sha(path)))
    prompts=[json.loads(line)['task'] for line in (view/'meta/tasks.jsonl').read_text().splitlines() if line.strip()]
    tasks=read(REPO/'extensions/scoring/scene-tasks.json')['tasks']
    if prompts!=[row['prompt'] for row in tasks]:raise ValueError('Saved four-task prompt order differs from frozen Wuji scene tasks')
    stats=read(checkpoint/'normalization.json')
    for key,shape in [('mean',(30,104)),('std',(30,104)),('q01',(72,)),('q99',(72,))]:
        values=stats[key]
        if shape==(72,):valid=len(values)==72 and all(type(v) in (int,float) and math.isfinite(v) for v in values)
        else:valid=len(values)==30 and all(len(row)==104 and all(type(v) in (int,float) and math.isfinite(v) for v in row) for row in values)
        if not valid:raise ValueError('Complete finite saved normalization fields required')
    import torch
    if torch.cuda.is_initialized():raise ValueError('Checkpoint admission must precede CUDA model construction')
    saved=torch.load(checkpoint/'model_states.pt',map_location='cpu',mmap=True,weights_only=True)['module']
    if not saved or len(saved)!=integrity['tensors'] or any(not key.startswith('model.') for key in saved):raise ValueError('Complete saved native model dictionary required')
    projections={'model.state_projector.layers.0.weight':(1,72),'model.state_projector_choice.layers.0.weight':(1,72),'model.action_projector.layers.0.weight':(1,104),'model.action_output_layer.layers.2.weight':(0,104)}
    for name,(axis,dimension) in projections.items():
        if name not in saved or saved[name].ndim!=2 or saved[name].shape[axis]!=dimension:raise ValueError('Saved complete native embodiment projection differs')
    dtypes={}
    for value in saved.values():dtypes[str(value.dtype)]=dtypes.get(str(value.dtype),0)+1
    count=len(saved);del saved
    if torch.cuda.is_initialized():raise ValueError('CPU checkpoint inspection initialized CUDA')
    environment=read(run/'environment.json');allowed={key:environment[key] for key in ('LD_PRELOAD','LD_LIBRARY_PATH','HF_HUB_CACHE') if key in environment}
    return dict(schema='humanoiddojo-native-xiaomi-wuji-admission-v1',training_run=str(run),checkpoint=str(checkpoint),actual_training_step=step,
        model='XiaomiXR1',suite='dex',tactile=False,state_dim=72,action_dim=104,horizon=30,policy_hz=30,
        formal40000_model=step==40000,target_recipe_steps=spec['steps'],spec=spec,python_paths=list(map(str,paths)),
        source_files=verified,source_manifest_sha256=plan['source_manifest_sha256'],environment=allowed,
        modality_sha256=sha(view/'meta/modality.json'),state_joint_names=state_names,action_names=action_names,source_task_metadata=metadata,prompts=prompts,
        actual_training_result_sha256=sha(run/'native/result.json'),training_launch_plan_sha256=sha(run/'launch-plan.json'),
        shards=[dict(path='model_states.pt',bytes=(checkpoint/'model_states.pt').stat().st_size,sha256=sha(checkpoint/'model_states.pt'),tensors=count)],
        metadata=[dict(path=p.name,sha256=sha(p)) for p in sorted(checkpoint.glob('*.json'))],
        checkpoint_tensor_keys=count,checkpoint_dtype_counts=dtypes,layout_valid=True,strict_tensor_load_performed=False,
        ml_packages_imported=True,cpu_torch_checkpoint_metadata_only=True,gpu_used=False,
        scope='CPU path/source binding, saved tensor metadata and complete normalization/joint order only. No model construction/CUDA/forward; full strict model load is performed separately by the tested original native helper.')


class NativeXiaomiPolicy:
    def __init__(self,admission,prompt):
        if prompt not in admission['prompts']:raise ValueError('Prompt outside admitted four-task metadata')
        for name,value in list(sys.modules.items()):
            if name=='mibot' or name.startswith('mibot.'):
                path=getattr(value,'__file__',None)
                if path and not Path(path).resolve().is_relative_to(Path(admission['python_paths'][0]).resolve()):raise ValueError('Foreign Xiaomi core already imported')
        sys.path[:0]=admission['python_paths']
        self.helper=module('_original_native_xiaomi_inference',PACKAGE/'xiaomi_inference.py')
        self.policy=self.helper.load_native(Path(admission['checkpoint']),'cuda:0')
        self.torch=__import__('torch');self.tactile=False;self.prompt=prompt
        self.metadata=dict(actual_training_step=admission['actual_training_step'],formal40000_model=admission['formal40000_model'],
            strict_reload=self.policy['receipt'],source_manifest_sha256=admission['source_manifest_sha256'],native_inference_helper_sha256=sha(PACKAGE/'xiaomi_inference.py'),
            original_flow_steps=self.policy['model'].num_steps,normalization='original OLD quantiles and saved per-step mean/std',state_names=admission['state_joint_names'],action_names=admission['action_names'])
    def infer(self,rgb,state,tactile=None):
        if tactile is not None:raise ValueError('Native Xiaomi Wuji noTac profile cannot consume tactile')
        return self.helper.predict_raw(self.policy,state=state,rgb=rgb,prompt=self.prompt)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training-run',type=Path,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--step',type=int,required=True);p.add_argument('--suite',choices=['dex'],required=True);p.add_argument('--package',type=Path,default=PACKAGE);p.add_argument('--output',type=Path);a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']='';row=inspect(a.training_run,a.checkpoint,a.step,a.suite,a.package)
    if a.output:a.output.write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps({k:v for k,v in row.items() if k not in ('source_files','spec','environment','state_joint_names','action_names','prompts','source_task_metadata')}))
