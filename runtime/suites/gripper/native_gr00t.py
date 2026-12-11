"""Original native-v4 GR00T gripper export/source admission and lazy inference.

Uses the saved processor, original OLD core and exact gripper tactile hook.
CPU header/source admission is separate from a complete strict GPU reload.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
PACKAGE=REPO/'portable/conda_training/specialized/native_v4'


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):digest.update(block)
    return digest.hexdigest()


def relative(name):
    value=Path(name)
    if value.is_absolute() or '..' in value.parts or not value.parts:raise ValueError('Unsafe saved resource path')
    return value


def check_prompts(prompts):
    path=REPO/'runtime/scene-bundles/full40-render-control/tasks.json'
    row=next(row for row in read(REPO/'resources/scene-bundles/full40-render-control.json')['code_files'] if row['source']==str(path.relative_to(REPO)))
    if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Frozen public gripper prompt source differs')
    tasks={row['task_id']:row for row in read(path)['tasks']}
    expected={key:tasks[key]['runtime_prompt'] for key in ('I01','H05','O03','R06')}
    if not isinstance(prompts,list) or len(prompts)!=4 or any(not isinstance(value,str) for value in prompts) or len(set(prompts))!=4 or set(prompts)!=set(expected.values()):raise ValueError('Original saved four-task prompts differ from frozen gripper tasks')
    # Preserve actual training task_index. The original saved order begins
    # soap/H05, sprocket/I01, unlike the public catalog's display order.
    return {key:prompts.index(prompt) for key,prompt in expected.items()}


def read_saved_prompts(path):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if [row.get('task_index') for row in rows]!=list(range(4)) or any(type(row.get('task_index')) is not int for row in rows):raise ValueError('Original saved task_index rows must retain their explicit0..3 order')
    prompts=[row['task'] for row in rows]
    return prompts,check_prompts(prompts)


def source_admission(resources):
    resources=Path(resources).resolve(strict=True);bound=read(resources/'materialization.json')
    if (bound.get('model'),bound.get('suite'))!=('GR00T','tac'):raise ValueError('Use GR00T Tac source materialization')
    if list(sys.version_info[:2])!=[int(x) for x in bound['python'].split()[0].split('.')[:2]]:raise ValueError('Use the selected original GR00T model Python ABI for admission')
    helper=module('_gripper_original_v4_materializer',PACKAGE/'materialize.py');_,canonical=helper.verified(PACKAGE)
    if bound['source_manifest_sha256']!=sha(PACKAGE/'provenance.json'):raise ValueError('Original source provenance changed')
    selected={row['source']:(row,raw) for row,raw in canonical if helper.selected(row['path'],'GR00T','tac')}
    actual={row['source']:row for row in bound['files']}
    if set(selected)!=set(actual):raise ValueError('Incomplete original source materialization')
    verified=[];project=Path(bound['project']).resolve(strict=True)
    for origin,(row,raw) in selected.items():
        entry=actual[origin];path=(resources/entry['path']).resolve(strict=True)
        if not path.is_relative_to(project) or entry['original_sha256']!=row['sha256']:raise ValueError('Source binding escapes selected original project')
        contents,_,_=helper.bind_python(raw,row['path'],bound['bindings']) if path.suffix=='.py' else (raw,[],[])
        expected=hashlib.sha256(contents).hexdigest()
        if expected!=entry['bound_sha256'] or sha(path)!=expected:raise ValueError('Source is not original with path-only bindings')
        verified.append(dict(path=str(path),sha256=expected))
    job=project/'jobs/dex_bench2dex_v4_16runs_20261205'
    core=project/'jobs/oden_wuji104_newstore50_groot17_40k_20261129_8gpu/code'
    paths=[job/'reference/gripper/groot',job/'reference/gripper/common',job,core]
    if any(not p.is_dir() for p in paths):raise ValueError('Original gripper hook/common/OLD core dependency is missing')
    return resources,paths,verified


def validate_external_admission(row,step,*,profile='GR00T-exported-v4-gripper-tac'):
    """Match an explicit remote CPU receipt; GPU worker verifies it again."""
    schemas={'GR00T-exported-v4-gripper-tac':'humanoiddojo-gr00t-exported-v4-gripper-admission-v1','GR00T-native-v4-gripper-tac':'humanoiddojo-native-gr00t-gripper-admission-v1'}
    if profile not in schemas or row.get('profile')!=profile or row.get('schema')!=schemas[profile] or type(row.get('actual_training_step')) is not int or row['actual_training_step']!=step or row.get('source_manifest_sha256')!=sha(PACKAGE/'provenance.json') or row.get('header_tensor_count')!=1049 or row.get('ml_packages_imported') is not False or row.get('gpu_used') is not False:raise ValueError('External native gripper receipt identity differs')
    spec=row.get('spec',{})
    if any(spec.get(k)!=v for k,v in dict(model='GR00T',category='gripper',state=46,action=78,horizon=64,fps=50,tactile=True,shape=[2,1,3,11]).items()):raise ValueError('External native gripper saved contract differs')
    if not row.get('files') or not row.get('shards') or not row.get('source_files'):raise ValueError('External native gripper receipt has empty evidence')
    mapping=check_prompts(row.get('prompts'))
    if row.get('task_index_by_public_task')!=mapping or any(type(value) is not int for value in row['task_index_by_public_task'].values()):raise ValueError('External receipt omitted actual saved task-index binding')
    seen=set()
    for item in row['files']:
        name=relative(item['path']).as_posix();digest=item.get('sha256','')
        if name in seen or type(item.get('bytes')) is not int or item['bytes']<=0 or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('External native gripper file inventory is invalid')
        seen.add(name)
    return row


def metadata_binding(meta, policy_hz=50, raw_info=None):
    meta=Path(meta);info=read(meta/'info.json');names=info['features']['observation.state'].get('names')
    if info.get('fps')!=policy_hz or info['features']['observation.state']['shape']!=[46] or info['features']['action']['shape']!=[78]:raise ValueError('Native gripper saved data state/action/frequency differs')
    tactile=module('_gripper_original_metadata_source',HERE/'tactile.py');reference,_=tactile.verified_reference()
    known_names=read(reference/'training_info.json')['features']['observation.state']['names']
    if names is None:
        binding=read(reference/'training_state_binding.json')
        allowed={row['info.json'] for row in binding['saved_original_profile_metadata'].values()}
        allowed.add('33ee4aba3793ddcdad03543a8ade678db85577ec873e5a47b93c55566587ee1e')
        bound=sha(meta/'info.json') in allowed
        if not bound and raw_info is not None:
            # Own complete-episode subsets have different aggregate counts.
            # Bind their saved raw joint metadata to the fixed official dataset
            # inventory, rather than trusting guessed names or arbitrary counts.
            inventory=REPO/'datasets/v1.0/files.json';manifest=read(REPO/'datasets/v1.0/manifest.json')
            if sha(inventory)!=manifest['files_manifest_sha256']:raise ValueError('Fixed raw gripper metadata inventory changed')
            pinned=read(inventory)['files'];raw_info=Path(raw_info)
            expected=[row['sha256']for path,row in pinned.items()if path.startswith('Humanoid-Dex/gripper/')and path.endswith(f'/{policy_hz}hz/meta/info.json')]
            raw=read(raw_info)
            bound=(sha(raw_info)in expected and raw.get('fps')==policy_hz and
                raw['features']['observation.state'].get('names')==known_names and
                raw['features']['observation.state']['shape']==[46] and raw['features']['action']['shape']==[78])
        if not bound or sha(meta/'modality.json')!='e0c42e9224190b79090507dbe813d509a8a62382908e9ca27b64bcb5dc2332bb':raise ValueError('Unnamed native export is outside the verified original gripper metadata binding; explicit saved names are required')
        names=known_names;name_source=sha(reference/'training_info.json')
    else:
        if not isinstance(names,list) or len(names)!=46 or names[-3:]!=['gravity_x','gravity_y','gravity_z']:raise ValueError('Complete explicit state43-joint plus gravity3 names are required')
        canonical=[value.removeprefix('g1_') for value in names[:43]];expected={value.removeprefix('g1_') for value in known_names[:43]}
        if len(set(canonical))!=43 or set(canonical)!=expected:raise ValueError('Explicit native state names must cover every original body29/hand14 joint')
        physical=[f'motion_token_{i}' for i in range(64)]+[f'{side}_hand_{joint}_joint' for side in ('left','right') for joint in ('thumb_0','thumb_1','thumb_2','index_0','index_1','middle_0','middle_1')]
        if info['features']['action'].get('names')!=physical:raise ValueError('Unknown native data must declare full physical DDS thumb-first action order')
        name_source=sha(meta/'info.json')
    prompts,mapping=read_saved_prompts(meta/'tasks.jsonl')
    return dict(prompts=prompts,task_index_by_public_task=mapping,state_names=names,state_name_source_sha256=name_source,
        saved_info_sha256=sha(meta/'info.json'),saved_modality_sha256=sha(meta/'modality.json'))


def inspect_native_run(training_run,checkpoint,step):
    """Accept a genuine new native-v4 training run, with its actual resultN."""
    original=module('_gripper_native_run_source_admission',HERE.parent/'dex_tac/native_groot.py')
    row=original.inspect(training_run,checkpoint,step,'tac',variant='gripper')
    row.update(metadata_binding(Path(row['training_run'])/'native/input_view/meta'))
    row.update(profile='GR00T-native-v4-gripper-tac',resources=row['training_run'],header_tensor_count=row['header_tensor_keys'],
        files=[dict(path=item['path'],bytes=(Path(row['checkpoint'])/item['path']).stat().st_size,sha256=item['sha256']) for item in row['shards']+row['metadata']],
        scope='Genuine own native-v4 training launch-plan/source materialization/result.stepN, original gripper processor/46/78/66 and full saved tensor headers. No fabricated historical EXPORT_MANIFEST; complete GPU strict reload and closed loop remain separate.')
    if row['header_tensor_count']!=1049:raise ValueError('Complete native GR00T gripper1049 tensor architecture is required')
    return row


def inspect(resources,checkpoint,step):
    if type(step) is not int or step<=0:raise ValueError('Explicit actual saved training step is required')
    resources,paths,verified=source_admission(resources)
    checkpoint=Path(checkpoint).resolve(strict=True)
    # Historical exports keep their original receipt, result, input_meta and
    # runtime_contract together. Never fabricate a new native-run launch-plan.
    run=checkpoint.parent;manifest_path=run/'EXPORT_MANIFEST.json'
    manifest=read(manifest_path);result=read(run/'result.json')
    if manifest.get('model')!='GR00T' or manifest.get('group')!='gripper_tactile' or type(manifest.get('step')) is not int or manifest['step']!=step or result.get('passed') is not True or type(result.get('step')) is not int or result['step']!=step:raise ValueError('Original gripper export/result actual step differs')
    if manifest.get('main_weight')!='final_model' or (run/relative(manifest['main_weight'])).resolve(strict=True)!=checkpoint:raise ValueError('Checkpoint differs from original final_model export main weight')
    files=[]
    for name,row in manifest['files'].items():
        path=(run/relative(name)).resolve(strict=True)
        if not path.is_relative_to(run) or not path.is_file() or path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Original export file identity differs: '+name)
        files.append(dict(path=name,bytes=row['bytes'],sha256=row['sha256']))
    saved=read(checkpoint/'adapter_config.json')
    if saved!=manifest['specification']:raise ValueError('Saved adapter specification differs from original export')
    contract_module=module('_gripper_saved_groot_contract',HERE.parent/'dex_tac/native_groot.py')
    meta=run/'input_meta';modality=read(meta/'modality.json')
    spec,contract=contract_module.saved_contract(checkpoint,step,'tac',modality,variant='gripper')
    # This exact original prepared view omitted names. Its bytes are identical
    # to the independently restored FrozenScene preflight view, not a dimension
    # guess or a claim that stale action.names describes the actual DDS order.
    metadata=metadata_binding(meta)
    mapping=read(checkpoint/'model.safetensors.index.json')['weight_map'];keys={};shards=[]
    for name in sorted(set(mapping.values())):
        path=(checkpoint/relative(name)).resolve(strict=True)
        if not path.is_relative_to(checkpoint):raise ValueError('Checkpoint shard escapes export')
        header=contract_module.header(path)
        if set(header)!={key for key,value in mapping.items() if value==name} or set(keys)&set(header):raise ValueError('Saved shard/index key inventory differs')
        keys.update(header);shards.append(dict(path=name,bytes=path.stat().st_size,sha256=next(row['sha256'] for row in files if row['path']=='final_model/'+name)))
    if len(keys)!=1049 or any(row['dtype']!='BF16' for row in keys.values()) or sum('tactile_encoder' in key for key in keys)!=10 or sum('tactile_fusion' in key for key in keys)!=8:raise ValueError('Expected all1049 original BF16 gripper tensors including10encoder/8fusion')
    # Imported inference helpers must match. Keep the historical train.py
    # resume-loader difference visible; training entry code is never executed.
    canonical=read(PACKAGE/'provenance.json')['files'];source_by_sha={row['sha256'] for row in canonical};runtime=[]
    for row in files:
        if row['path'].startswith('runtime_contract/'):
            runtime.append(dict(path=row['path'],sha256=row['sha256'],restored_source_byte_exact=row['sha256'] in source_by_sha,inference_source_executed=False))
    unsupported=[row for row in runtime if not row['restored_source_byte_exact'] and row['path']!='runtime_contract/groot/train.py']
    if unsupported:raise ValueError('Unmatched original runtime dependency source')
    ml=any(name.split('.')[0] in ('torch','jax','transformers','gr00t') for name in sys.modules)
    if ml:raise ValueError('CPU source/header admission must not import ML packages')
    return dict(schema='humanoiddojo-gr00t-exported-v4-gripper-admission-v1',profile='GR00T-exported-v4-gripper-tac',
        resources=str(resources),checkpoint=str(checkpoint),actual_training_step=step,spec=spec,modality=modality,
        **metadata,
        source_files=verified,source_manifest_sha256=sha(PACKAGE/'provenance.json'),python_paths=list(map(str,paths)),
        export_manifest_sha256=sha(manifest_path),original_result_sha256=sha(run/'result.json'),files=files,shards=shards,
        runtime_source_comparison=runtime,saved_contract=contract,header_tensor_count=len(keys),
        strict_tensor_load_performed=False,ml_packages_imported=False,gpu_used=False,closed_loop_accepted=False,
        scope='Original export files fully hash-checked, original source path bindings and saved processor/1049-header/66-tactile contract only. Full GPU strict load/forward and new runtime closed loop remain separate. Historical train.py byte difference is retained, not executed or claimed equivalent.')


class NativeGripperPolicy:
    def __init__(self,admission,prompt):
        if any(name=='gr00t' or name.startswith('gr00t.') for name in sys.modules):raise ValueError('Use an isolated original GR00T policy worker')
        if 'tactile_extension' in sys.modules:raise ValueError('A foreign tactile extension was already imported')
        sys.path[:0]=admission['python_paths']
        self.helper=module('_gripper_original_native_groot_inference',PACKAGE/'groot_inference.py')
        self.model,self.processor,self.spec,strict=self.helper.load_native(Path(admission['checkpoint']),'cuda:0')
        if not Path(sys.modules['gr00t'].__file__).resolve().is_relative_to(Path(admission['python_paths'][-1]).resolve()) or Path(sys.modules['tactile_extension'].__file__).resolve()!=Path(admission['python_paths'][0]).resolve()/'tactile_extension.py':raise ValueError('Imported GR00T core or gripper hook differs from admitted original source')
        self.torch=__import__('torch');self.prompt=prompt;self.modality=admission['modality']
        self.metadata=dict(strict_reload=strict,actual_training_step=admission['actual_training_step'],source_manifest_sha256=admission['source_manifest_sha256'],saved_contract=admission['saved_contract'])
    def infer(self,rgb,state,tactile):
        import numpy as np
        physical,_=self.helper.predict_raw(self.model,self.processor,self.spec,self.modality,state,rgb,self.prompt,tactile=tactile,presence=np.ones(2,dtype=bool))
        return physical[0]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--layout',choices=['exported-v4','native-run'],default='exported-v4');p.add_argument('--resources',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--step',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Admission output must be new')
    row=(inspect_native_run if a.layout=='native-run' else inspect)(a.resources,a.checkpoint,a.step);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(dict(status='passed_cpu_source_header_scope',tensor_headers=row['header_tensor_count'],source_files=len(row['source_files']),gpu_used=False,closed_loop_accepted=False)))
