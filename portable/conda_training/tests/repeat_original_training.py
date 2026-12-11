"""Repeat an unchanged original training case to measure native self variation.

Run with the same model Conda interpreter used by compare_training.py. Only the
fresh output directory changes. No dataset/cache, algorithm or RNG flags change.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

from compare_training import (artifact, compare_safetensors, compare_torch_checkpoint,
                              independent_run_artifacts, losses, sha, wait_for_gpus, write)


def run(args):
    prior = json.loads(args.comparison.read_text())
    model = prior['model']
    original = Path(prior['runs']['before']['output'])
    if original.resolve() == args.output.resolve():
        raise ValueError('An original-repeat control requires a different fresh output; self comparison is invalid')
    launch = json.loads((original / 'launch.json').read_text())
    command = list(prior['commands']['before'])
    command[command.index('--output') + 1] = str(args.output)
    # A comparison-only invocation may reconstruct a command with its CLI default
    # GPU selection. Native launch metadata records the devices actually used.
    command[command.index('--gpus') + 1] = ','.join(map(str, launch['gpus']))
    report = {'model': model, 'scope': 'original versus original two-update control',
              'algorithm_modified': False, 'rng_or_augmentation_flags_modified': False,
              'input_comparison': str(args.comparison), 'input_comparison_sha256': sha(args.comparison),
              'harness_sha256': sha(Path(__file__)), 'command': command,
              'baseline': str(original), 'repeat': str(args.output), 'log': str(args.log)}
    if args.execute:
        if args.output.exists() or args.log.exists():
            raise ValueError('Repeat requires fresh output and log; existing evidence is preserved')
        wait_for_gpus(command[command.index('--gpus') + 1])
        args.log.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with args.log.open('w') as stream:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        report.update(exit_code=process.returncode, seconds=time.monotonic() - started)
        write(args.report, report)
        if process.returncode:
            return process.returncode
    for name, root in [('baseline', original), ('repeat', args.output)]:
        report[name + '_metadata'] = {file: json.loads((root / (file + '.json')).read_text())
                                     for file in ['launch', 'train-config', 'training', 'exit', 'environment', 'worker-bindings']}
        report[name + '_losses'] = losses(root / 'train.log')
    a_meta, b_meta = report['baseline_metadata'], report['repeat_metadata']
    def versions(environment):
        return {'python': environment['python'], 'torch_cuda': environment['torch_cuda'],
                'modules': {key: item['version'] for key, item in environment['modules'].items()}}
    def workers(metadata):
        return {item['source']: item['source_sha256'] for item in metadata['worker-bindings']['files']}
    report['control_conditions'] = {
        'same_effective_config': a_meta['train-config'] == b_meta['train-config'],
        'same_environment_versions': versions(a_meta['environment']) == versions(b_meta['environment']),
        'same_worker_sources': workers(a_meta) == workers(b_meta),
        'same_gpu_indices': a_meta['launch']['gpus'] == b_meta['launch']['gpus'],
        'same_resolved_data': Path(a_meta['launch']['data']).resolve() == Path(b_meta['launch']['data']).resolve(),
        'same_episode_count_and_fps': all(a_meta['launch'][key] == b_meta['launch'][key] for key in ['episodes', 'fps']),
        'two_updates_completed': all(meta['training'].get('optimizer_updates') == 2 and
            meta['exit'].get('returncode') == 0 and meta['exit'].get('training_process_completed') is True
            for meta in [a_meta, b_meta]),
    }
    report['native_control_contract_matches'] = all(report['control_conditions'].values())
    report['independence_conditions'] = independent_run_artifacts(original, args.output)
    if not all(report['independence_conditions'].values()):
        raise ValueError('A control requires independent checkpoint artifacts inside their own run outputs')
    a, b = artifact(original), artifact(args.output)
    if model == 'GR00T':
        records = compare_safetensors(a, b, recursive=False)
    elif model in ['FastWAM', 'XiaomiXR1']:
        records = compare_torch_checkpoint(a, b, model)
    else:
        raise ValueError('This control currently supports GR00T/FastWAM/XiaomiXR1 only')
    report['parameter_comparison'] = {
        'tensor_count': len(records),
        'parameter_elements': sum(row.get('elements', row.get('before', {}).get('elements', 0)) for row in records),
        'different_tensor_count': sum(not row['exact_equal'] for row in records),
        'all_named_parameters_exact_equal': all(row['exact_equal'] for row in records),
        'all_parameter_values_finite_checked': all(row.get('finite_checked') and row.get('finite_values') for row in records),
        'max_abs_difference': (None if any(row.get('finite_values') is not True or
            row.get('shape_or_dtype_mismatch') for row in records) else
            max((row.get('max_abs_difference') or 0) for row in records)),
        'tensors': records,
    }
    report['loss_records_present'] = bool(report['baseline_losses'] and report['repeat_losses'])
    report['loss_records_exact_equal'] = report['baseline_losses'] == report['repeat_losses']
    report['interpretation'] = ('A control measures original self variation. It does not change or waive the separate '
                                'before/after exact parameter acceptance condition.')
    valid = (report['native_control_contract_matches'] and bool(records) and
             report['parameter_comparison']['parameter_elements'] > 0 and
             report['parameter_comparison']['all_parameter_values_finite_checked'])
    report['control_completed_with_valid_finite_artifacts'] = valid
    write(args.report, report)
    print(json.dumps({key: value for key, value in report['parameter_comparison'].items() if key != 'tensors'}), flush=True)
    return 0 if valid else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    raise SystemExit(run(parser.parse_args()))
