"""Load a hash-pinned original neural policy with explicit resource paths.

One profile per process. This is a path binding, with no inference, action,
normalization, sampling, scheduling or scene/control implementation of its own.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REFERENCES = ROOT/'policy_reference'
INFERENCE_SOURCE = ROOT.parents[2]/'portable/conda_training/specialized/postdit/inference_source'


def postdit_helper():
    return _module('_dojo_original_psi_postdit_api',INFERENCE_SOURCE/'psi_postdit_policy.py')


def inspect_postdit(resources):
    """Verify the distinct original 979-tensor implementation without ML imports."""
    helper=postdit_helper()
    resources,code,rows,core=helper.validate_source(resources)
    prompts=INFERENCE_SOURCE/'evidence/psi0-postdit-fourtask-prompts.json'
    if hashlib.sha256(prompts.read_bytes()).hexdigest()!='60a89bf7534d2f30aec8e4907730c487871b5eb2f2215c48c6fd284bb134a741':
        raise ValueError('Original post-DiT English prompt binding changed')
    required=[resources/'processor/config.json',resources/'processor/tokenizer_config.json']
    if not all(path.is_file() for path in required):raise ValueError('Original post-DiT processor resources are missing')
    return dict(resources=str(resources),code=str(code),source_files_verified=len(rows)+1,
        base_inventory_files_verified=len(rows),additional_original_fusion_file_verified=True,
        original_core_sha256=core['sha256'],prompt_binding_sha256=hashlib.sha256(prompts.read_bytes()).hexdigest(),
        helper_sha256=hashlib.sha256((INFERENCE_SOURCE/'psi_postdit_policy.py').read_bytes()).hexdigest(),
        variant='original_wuji_postdit_979',neural_weights_loaded=False,gpu_used=False)


def bundled_code(profile):
    """Exact original XR/Psi Wuji core; Main implementations are not substitutes."""
    if profile not in ('XR1-wuji','Psi0-wuji'):
        return None
    model=profile.removesuffix('-wuji')
    helper_path=ROOT.parents[2]/'portable/conda_training/specialized/postdit/inference_source/prepare.py'
    if not helper_path.is_file():raise FileNotFoundError('Bundled original Wuji neural implementation is missing')
    helper=_module('_dojo_original_wuji_code_inventory',helper_path)
    source,rows=helper.verified(model)
    return source,rows


def task_binding(profile,original):
    """Keep the later XR ODEN entry; add only missing original prompt fields."""
    if profile!='XR1-wuji':return original,None
    evidence=ROOT.parents[2]/'portable/conda_training/specialized/postdit/inference_source/evidence'
    path=evidence/'xr1-original-fourtask-tasks.json'
    metadata=json.loads((evidence/'xr1-original-fourtask-tasks.provenance.json').read_text())
    raw=path.read_bytes()
    if len(raw)!=metadata['bytes'] or hashlib.sha256(raw).hexdigest()!=metadata['sha256'] or metadata['sha256']!='2636c7a44c178beda212e40520b4950ff38bc4f68776613bf77ebad140e15c93':raise ValueError('Original missing XR task prompt source changed')
    full=json.loads(raw);merged=dict(original);added=[]
    for alias in ('S02','S03','COFFEE'):
        if alias not in merged:
            prompt=full[alias]['prompt']
            if not isinstance(prompt,str) or not prompt:raise ValueError('Original missing XR task prompt is unavailable')
            # Private old scenes/resets/model hashes in this source are not
            # imported into the public scene/initial-state configuration.
            merged[alias]=dict(prompt=prompt);added.append(alias)
    if any(merged[key]!=value for key,value in original.items()):raise ValueError('Original XR task configuration was altered')
    return merged,dict(version='xr1-original-missing-prompts-binding-v1',retained_original_aliases=list(original),
        added_prompt_aliases=added,source_sha256=metadata['sha256'],source_fields_used=['prompt'],
        source_original_oden_ignored=True,scenes_initial_states_or_model_hashes_replaced=False,
        scope='Explicit new missing-task prompt binding; original frozen ODEN/profile files remain byte unchanged. Not original four-task runtime equivalence.')


def reference(profile):
    manifest = json.loads((REFERENCES/'provenance.json').read_text())
    selected = next((row for row in manifest['profiles'] if row['id'] == profile), None)
    if selected is None:
        raise ValueError('Unknown original policy profile: '+profile)
    rows = [row for row in manifest['files'] if Path(row['path']).parts[0] == profile]
    if not rows:
        raise ValueError('Original neural policy source inventory is empty')
    for row in rows:
        relative = Path(row['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe original policy source path')
        path = REFERENCES/relative
        if path.is_symlink() or not path.is_file():
            raise ValueError('Expected a regular frozen original source: '+str(path))
        raw = path.read_bytes()
        if len(raw) != row['bytes'] or hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('Original policy source identity mismatch: '+row['path'])
    return selected, rows


def inspect(profile, resources):
    """Check source identity and resource presence, without importing model code."""
    spec, rows = reference(profile)
    resources = Path(resources).expanduser().resolve(strict=True)
    if not resources.is_dir():
        raise ValueError('Resources must be an explicit existing directory')
    code=bundled_code(profile)
    required = [dict(path=row['path'], exists=True if row['path']=='code' and code else (resources/row['path']).exists(),
                     bundled_original_source=str(code[0]) if row['path']=='code' and code else None)
                for row in spec['source_resources']]
    _,binding=task_binding(profile,json.loads((REFERENCES/profile/'tasks.json').read_text())) if profile=='XR1-wuji' else (None,None)
    return dict(profile=spec, resources=str(resources), source_files_verified=len(rows),task_binding=binding,
                resource_presence=required,
                top_level_resources_present=all(row['exists'] for row in required),
                neural_weights_loaded=False, neural_inference_verified=False,
                closed_loop_accepted=False,
                scope='Frozen neural source hashes and top-level resource presence only; not an environment/weight or policy acceptance test.')


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def _temporary_modules(values):
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in values}
    sys.modules.update(values)
    try:
        yield
    finally:
        for name, old in previous.items():
            if old is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


@contextmanager
def source_module(profile, resources):
    """Import original policy definitions without constructing a neural model."""
    audit = inspect(profile, resources)
    if not audit['top_level_resources_present']:
        raise FileNotFoundError('Missing original policy resources: '+', '.join(
            row['path'] for row in audit['resource_presence'] if not row['exists']))
    resources = Path(audit['resources'])
    folder = REFERENCES/profile
    values = {}
    if (folder/'common.py').exists():
        common = _module('_dojo_'+profile.replace('-','_')+'_common', folder/'common.py')
        # Bind paths only. TASKS, validation, action indexing and all numerical
        # functions still come from the unchanged original common.py bytes.
        common.HERE = resources
        included=bundled_code(profile)
        common.CODE = included[0] if included else resources/'code'
        common.TASKS,binding=task_binding(profile,common.TASKS)
        values['common'] = common
    if (folder/'rtc_timing.py').exists():
        values['rtc_timing'] = _module('_dojo_original_rtc_timing', folder/'rtc_timing.py')
    sys.path.insert(0, str(folder))
    with _temporary_modules(values):
        module = _module('_dojo_original_'+profile.replace('-','_'), folder/'policy.py')
        module.__dojo_task_binding__=binding if 'common' in values else None
        if hasattr(module, 'ROOT'):
            module.ROOT = resources
        yield module, audit['profile']


def load(profile, resources, task, *, model_dir=None, device='cuda:0'):
    """Return the original policy instance; its original infer API is unchanged.

    Calling this function imports model dependencies and may allocate a GPU.
    Explicit resource roots must contain the selected original source extension,
    model/config/normalization and text/tokenizer files. No fallback is used.
    """
    spec, _ = reference(profile)
    if task not in spec['explicit_policy_task_arguments']:
        raise ValueError('Task is outside this original neural profile: '+task)
    with source_module(profile, resources) as (module, spec):
        constructor = getattr(module, spec['original_class'])
        if spec['model'] in ('XR1', 'Psi0'):
            if model_dir is None:
                raise ValueError('Original XR1/Psi0 loader requires an explicit model_dir')
            alias = {'S01':'ODEN', 'S02':'S02', 'S03':'S03', 'S04':'COFFEE'}[task]
            policy=constructor(Path(model_dir).resolve(strict=True), alias, device)
            policy.dojo_task_binding=getattr(module,'__dojo_task_binding__',None)
            return policy
        if model_dir is not None:
            raise ValueError('This original profile loads resources/model; bind that directory explicitly')
        if device != 'cuda:0':
            raise ValueError('This original loader uses cuda:0; select a device with CUDA_VISIBLE_DEVICES')
        return constructor()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--resources', type=Path, required=True)
    parser.add_argument('--prepare-model-view',action='store_true',help='Create only the explicit original Psi0 post-DiT saved-asset symlink layout')
    parser.add_argument('--training-run',type=Path)
    parser.add_argument('--clip',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.prepare_model_view:
        if args.profile!='Psi0-wuji-postdit' or not all((args.training_run,args.clip,args.output)):
            parser.error('Model view requires Psi0-wuji-postdit and explicit --training-run/--clip/--output')
        result=inspect_postdit(args.resources)
        destination=args.output.expanduser().resolve()
        for source in (args.resources,args.resources/'code',args.resources/'processor'):
            source=source.expanduser().resolve(strict=True)
            if destination.is_relative_to(source) or source.is_relative_to(destination):
                raise ValueError('Model view output overlaps original source or processor resources')
        prompts=json.loads((INFERENCE_SOURCE/'evidence/psi0-postdit-fourtask-prompts.json').read_text())
        if hashlib.sha256(args.clip.read_bytes()).hexdigest()!=prompts['original_clip_sha256']:
            raise ValueError('Use the exact CLIP cache associated with the original post-DiT prompt binding')
        output=postdit_helper().prepare_model_view(args.training_run,args.clip,args.output)
        result.update(model_view=str(output),scope='Source and read-only saved-asset paths only; no model load or inference')
    else:
        if any((args.training_run,args.clip,args.output)):parser.error('Model view arguments require --prepare-model-view')
        result=inspect_postdit(args.resources) if args.profile=='Psi0-wuji-postdit' else inspect(args.profile,args.resources)
    print(json.dumps(result, indent=2))
    return 0 if args.profile=='Psi0-wuji-postdit' or result['top_level_resources_present'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
