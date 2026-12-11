"""Collect completed native suite runs and compare saved tensors on CPU.

Does not start training or approve a tolerance. Native completion, exact numeric
equality and the user's acceptance decision remain separate facts.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(before, after):
    runs=[]
    for directory in (before,after):
        plan=read(directory/'launch-plan.json')
        command=read(directory/'command.json')
        native=Path(plan['native_output'])
        result=read(native/'result.json')
        runs.append(dict(directory=str(directory),plan=plan,command=command,
             exit=read(directory/'exit.json'),preflight=read(directory/'preflight.json'),
             result=result,tactile_rank_audits={p.name:read(p) for p in sorted(native.glob('tactile_numeric_audit_rank*.json'))},
             optimizer_coverage=read(native/'optimizer_coverage.json'),
             checkpoint=str(native/'final_model')))
    a,b=runs
    numeric=lambda run:{key:value for key,value in run['plan']['specification'].items() if key not in ('view','source_root')}
    def frameworks_in_conda(run):
        root=Path(run['plan']['conda_prefix']).resolve()
        return all(Path(run['preflight']['modules'][name]).resolve().is_relative_to(root)
                   for name in ('torch','numpy','transformers')) and not run['preflight'].get('foreign_venv_modules',{})
    contracts=dict(same_numeric_recipe=numeric(a)==numeric(b),
       same_data_view=Path(a['plan']['specification']['view']).resolve()==Path(b['plan']['specification']['view']).resolve(),
       same_sampled_inputs=a['preflight']['samples']==b['preflight']['samples'],
       same_conda=Path(a['plan']['conda_prefix']).resolve()==Path(b['plan']['conda_prefix']).resolve(),
       same_actual_gpus=a['command']['gpus']==b['command']['gpus'],
       native_requested_updates=all(run['exit']['returncode']==0 and run['result']['passed'] and
          run['result']['step']==run['command']['steps'] for run in runs),
       same_requested_updates=a['command']['steps']==b['command']['steps'],
       scheduler40000=all(run['command']['scheduler_steps']==40000 for run in runs),
       independent_outputs=before.resolve()!=after.resolve(),
       critical_framework_origins_in_selected_conda=all(frameworks_in_conda(run) for run in runs),
       same_frozen_source_manifest=a['plan']['source_manifest_sha256']==b['plan']['source_manifest_sha256'])
    module_path=Path(__file__).with_name('compare_training.py')
    spec=importlib.util.spec_from_file_location('native_pair_tensor_comparison',module_path)
    comparator=importlib.util.module_from_spec(spec);spec.loader.exec_module(comparator)
    if a['plan']['model']=='GR00T':
        records=comparator.compare_safetensors(Path(a['checkpoint']),Path(b['checkpoint']),recursive=False)
    elif a['plan']['model']=='XiaomiXR1':
        import torch
        torch.set_num_threads(2)
        left=torch.load(Path(a['checkpoint'])/'model_states.pt',map_location='cpu',mmap=True,weights_only=True)['module']
        right=torch.load(Path(b['checkpoint'])/'model_states.pt',map_location='cpu',mmap=True,weights_only=True)['module']
        records=comparator.compare_parameter_dicts(left,right)
    else:
        raise ValueError('This native pair collector currently supports GR00T and XiaomiXR1 exports only')
    parameters=dict(tensor_count=len(records),different_tensor_count=sum(not row['exact_equal'] for row in records),
        all_named_parameters_exact_equal=all(row['exact_equal'] for row in records),
        all_parameter_values_finite_checked=all(row.get('finite_checked') and row.get('finite_values') for row in records),
        parameter_elements=sum(row.get('elements',row.get('before',{}).get('elements',0)) for row in records),
        max_abs_difference=None if any(row.get('shape_or_dtype_mismatch') or row.get('finite_values') is not True for row in records)
                           else max((row.get('max_abs_difference') or 0) for row in records),tensors=records)
    losses=[comparator.losses(Path(run['directory'])/'training.log') for run in runs]
    self_repeat=a['plan']['reference_original'] and b['plan']['reference_original']
    return dict(schema='humanoiddojo-native-suite-training-pair-v1',
        model=a['plan']['model'],suite=a['plan']['suite'],variant=a['plan']['variant'],
        comparison_kind='original_self_repeat' if self_repeat else 'original_vs_path_bound',
        scope=('Original-source self-repeat' if self_repeat else 'Original-source vs path-bound-source')+' in the same Conda. Original full batch/precision/scheduler; native early-stop updates, not long training or closed-loop evaluation.',
        contracts=contracts,all_contracts_passed=all(contracts.values()),
        parameter_comparison=parameters,native_losses=dict(before=losses[0],after=losses[1],exact_equal=losses[0]==losses[1]),
        before=runs[0],after=runs[1],strict_numerical_equality=parameters['all_named_parameters_exact_equal'] and losses[0]==losses[1],
        before_after_equivalence_accepted=False,acceptance_decision='Requires separate declared numeric acceptance; no tolerance inferred by collector.',
        evidence_sha256=dict(collector=sha(Path(__file__)),tensor_comparator=sha(module_path)),
        real_hardware_connected=False,scoring=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before',type=Path,required=True)
    parser.add_argument('--after',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Use a fresh report path')
    result=collect(args.before,args.after)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    p=result['parameter_comparison']
    print(json.dumps(dict(all_contracts_passed=result['all_contracts_passed'],tensors=p['tensor_count'],
          different_tensors=p['different_tensor_count'],max_abs=p['max_abs_difference'],output=str(args.output))))
