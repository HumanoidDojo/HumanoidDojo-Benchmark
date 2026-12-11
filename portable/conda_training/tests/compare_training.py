"""Reproduce two-update before/after runs and compare native model parameters.

No SSH, credentials, resource download or environment installation is performed.
Projects supply existing envs/, data/ and explicit configs/<MODEL>.json. Run the
comparison with the selected model's Python; all parameter loads occur on CPU.
"""
import argparse
import ast
import hashlib
import json
import math
import os
import re
from pathlib import Path
import struct
import subprocess
import sys
import time

MODELS = ['XR1', 'Psi0', 'pi05', 'FastWAM', 'GR00T', 'XiaomiXR1']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def losses(log):
    rows, seen = [], set()
    for line in log.read_text(errors='replace').splitlines():
        record = None
        start = line.find('{')
        if start >= 0:
            try:
                record = json.loads(line[start:line.rfind('}') + 1])
            except json.JSONDecodeError:
                try:
                    record = ast.literal_eval(line[start:line.rfind('}') + 1])
                except (ValueError, SyntaxError):
                    pass
        row = None
        if isinstance(record, dict):
            keys = ['loss', 'train_loss', 'train/loss', 'loss/action', 'train/action_loss']
            values = {key: record[key] for key in keys if isinstance(record.get(key), (int, float))}
            if values:
                row = {'step': record.get('step', record.get('epoch')), 'values': values,
                       'precision': 'native_scalar_log'}
        if row is None:
            # Existing Psi0 tqdm and FastWAM logger format losses before output.
            # Preserve that precision explicitly; do not reconstruct hidden digits.
            pattern = r'(?:step=)?(\d+)/(\d+).*?\bloss=(?:tensor\()?([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)'
            match = re.search(pattern, line)
            if match:
                row = {'step': int(match[1]), 'values': {'loss': float(match[3])},
                       'precision': 'native_formatted_display_not_full_scalar'}
        if row:
            identity = json.dumps(row, sort_keys=True)
            if identity not in seen:
                rows.append(row)
                seen.add(identity)
    scalar_rows = [row for row in rows if row['precision'] == 'native_scalar_log']
    if scalar_rows:
        return scalar_rows
    # tqdm can print a new progress position with the preceding step's postfix.
    # Keep the last displayed loss at each completed step, independently of timing.
    latest = {row['step']: row for row in rows}
    return [latest[step] for step in sorted(latest)]


def safetensor_payloads(path):
    """Hash each named tensor's exact payload, independently of JSON metadata."""
    records = {}
    with path.open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        if length > 32 * 1024 * 1024:
            raise ValueError('Unexpected safetensors header length')
        header = json.loads(stream.read(length))
        data_start = 8 + length
        for name, metadata in header.items():
            if name == '__metadata__':
                continue
            start, end = metadata['data_offsets']
            widths = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2, 'BOOL': 1, 'I8': 1, 'U8': 1,
                      'I16': 2, 'U16': 2, 'I32': 4, 'U32': 4, 'I64': 8, 'U64': 8}
            if (metadata['dtype'] not in widths or any(type(value) is not int or value < 0 for value in metadata['shape']) or
                    not 0 <= start <= end <= path.stat().st_size - data_start or
                    end - start != math.prod(metadata['shape']) * widths[metadata['dtype']]):
                raise ValueError('Invalid or unsupported safetensors payload: ' + name)
            stream.seek(data_start + start)
            digest = hashlib.sha256()
            remaining = end - start
            finite, finite_checked = True, True
            while remaining:
                block = stream.read(min(8 * 1024 * 1024, remaining))
                if not block:
                    raise ValueError('Truncated safetensors payload: ' + name)
                digest.update(block)
                checked = finite_block(block, metadata['dtype'])
                finite_checked = finite_checked and checked is not None
                finite = finite and checked is not False
                remaining -= len(block)
            records[name] = {'shape': metadata['shape'], 'dtype': metadata['dtype'], 'sha256': digest.hexdigest(),
                             'elements': math.prod(metadata['shape']), 'finite_values': finite if finite_checked else None,
                             'finite_checked': finite_checked}
    return records


def compare_safetensors(before, after, recursive=True):
    files_a = sorted(before.rglob('*.safetensors') if recursive else before.glob('*.safetensors'))
    files_b = sorted(after.rglob('*.safetensors') if recursive else after.glob('*.safetensors'))
    relative_a = {path.relative_to(before).as_posix(): path for path in files_a}
    relative_b = {path.relative_to(after).as_posix(): path for path in files_b}
    if not relative_a or set(relative_a) != set(relative_b):
        raise ValueError('Native safetensors file sets differ or are empty')
    records = []
    for relative in relative_a:
        a, b = safetensor_payloads(relative_a[relative]), safetensor_payloads(relative_b[relative])
        if set(a) != set(b):
            raise ValueError('Model tensor names differ: ' + relative)
        for name in sorted(a):
            same = a[name] == b[name]
            row = {'file': relative, 'name': name, 'before': a[name], 'after': b[name], 'exact_equal': same}
            row.update(finite_values=(a[name]['finite_values'] is True and b[name]['finite_values'] is True),
                       finite_checked=(a[name]['finite_checked'] and b[name]['finite_checked']))
            if same:
                row.update(max_abs_difference=0.0 if row['finite_values'] else None, differing_elements=0)
            else:
                import torch
                torch.set_num_threads(4)
                from safetensors import safe_open
                with safe_open(relative_a[relative], framework='pt', device='cpu') as fa, safe_open(relative_b[relative], framework='pt', device='cpu') as fb:
                    row.update(compare_array(fa.get_tensor(name), fb.get_tensor(name)))
            records.append(row)
        print('Compared named tensor payloads:', relative, len(a), flush=True)
    return records


def flatten(value, prefix=''):
    output = {}
    if isinstance(value, dict):
        for key, item in value.items():
            output.update(flatten(item, prefix + '/' + str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            output.update(flatten(item, prefix + '/' + str(index)))
    elif hasattr(value, 'shape') and hasattr(value, 'dtype'):
        output[prefix] = value
    return output


def finite_block(block, dtype):
    import numpy as np
    if dtype == 'BF16':
        values = np.frombuffer(block, dtype='<u2')
        return bool(((values & 0x7f80) != 0x7f80).all())
    floating = {'F64': '<f8', 'F32': '<f4', 'F16': '<f2'}
    if dtype in floating:
        return bool(np.isfinite(np.frombuffer(block, dtype=floating[dtype])).all())
    if dtype in ['BOOL', 'I8', 'U8', 'I16', 'U16', 'I32', 'U32', 'I64', 'U64']:
        return True
    return None


def compare_array(a, b):
    import numpy as np
    if tuple(a.shape) != tuple(b.shape) or str(a.dtype) != str(b.dtype):
        return {'exact_equal': False, 'shape_or_dtype_mismatch': True, 'finite_checked': False}
    torch_tensor = type(a).__module__.startswith('torch')
    if torch_tensor:
        import torch
        a, b = a.detach().cpu().reshape(-1), b.detach().cpu().reshape(-1)
        exact = torch.equal(a, b)
    else:
        a, b = np.asarray(a).reshape(-1), np.asarray(b).reshape(-1)
        exact = np.array_equal(a, b)
    maximum, different, finite = 0.0, 0, True
    for start in range(0, len(a), 1024 * 1024):
        x, y = a[start:start + 1024 * 1024], b[start:start + 1024 * 1024]
        if torch_tensor:
            import torch
            different += int(torch.count_nonzero(x != y))
            x, y = x.to(torch.float64).numpy(), y.to(torch.float64).numpy()
        else:
            different += int(np.count_nonzero(x != y))
            x, y = x.astype(np.float64), y.astype(np.float64)
        finite = finite and bool(np.isfinite(x).all() and np.isfinite(y).all())
        if finite and not exact and len(x):
            maximum = max(maximum, float(np.max(np.abs(x - y))))
    return {'exact_equal': bool(exact), 'max_abs_difference': maximum if finite else None,
            'differing_elements': different, 'finite_values': finite, 'finite_checked': True,
            'empty_tensor': len(a) == 0}


def compare_parameter_dicts(a, b):
    if not a or set(a) != set(b):
        raise ValueError('Model parameter names differ or are empty')
    records = []
    for name in sorted(a):
        row = {'name': name, 'shape': list(a[name].shape), 'dtype': str(a[name].dtype), 'elements': math.prod(a[name].shape)}
        row.update(compare_array(a[name], b[name]))
        records.append(row)
    return records


def compare_torch_checkpoint(before, after, model):
    import torch
    torch.set_num_threads(4)
    def load(root):
        if model == 'FastWAM':
            candidates = sorted((root / 'weights').glob('step_000002.pt'))
        else:
            final = root / 'final-step-000002.ckpt'
            candidates = sorted(final.rglob('*model_states.pt')) if final.is_dir() else [final]
        if len(candidates) != 1 or not candidates[0].is_file():
            raise ValueError('Select the unambiguous native final parameter checkpoint: ' + str(root))
        value = torch.load(candidates[0], map_location='cpu', weights_only=False)
        if model == 'XiaomiXR1':
            value = value.get('module', value.get('state_dict', value))
        else:
            value = select_fastwam_parameters(value)
        return flatten(value)
    return compare_parameter_dicts(load(before), load(after))


def compare_orbax(before, after):
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import numpy as np
    import jax
    import orbax.checkpoint as ocp
    def load(root):
        with ocp.PyTreeCheckpointer() as checkpointer:
            metadata = checkpointer.metadata(root / 'params')
            item = {'params': metadata['params']}
            result = checkpointer.restore(root / 'params', ocp.args.PyTreeRestore(item=item,
                restore_args=jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), item)))
        return flatten(result['params'])
    return compare_parameter_dicts(load(before), load(after))


def artifact(output):
    training = json.loads((output / 'training.json').read_text())
    return Path(training.get('checkpoint') or training['checkpoint_directory'])


def select_fastwam_parameters(value):
    if not isinstance(value, dict) or value.get('step') != 2:
        raise ValueError('FastWAM native checkpoint must record completed step 2')
    # The pinned 43-D proprioception recipe saves both components. A partial
    # checkpoint must not pass merely because its remaining tensors agree.
    for key in ['mot', 'proprio_encoder']:
        if not isinstance(value.get(key), dict) or not flatten(value[key]):
            raise ValueError('FastWAM checkpoint lacks required model component: ' + key)
    return {key: value[key] for key in ['mot', 'proprio_encoder']}


def independent_run_artifacts(before, after):
    outputs = [Path(before).resolve(), Path(after).resolve()]
    checkpoints = [artifact(path).resolve() for path in outputs]
    return {'different_output_directories': outputs[0] != outputs[1],
            'different_checkpoint_paths': checkpoints[0] != checkpoints[1],
            'checkpoints_within_own_outputs': all(path.is_relative_to(output) for path, output in zip(checkpoints, outputs))}


def wait_for_gpus(gpus, timeout=30):
    """Wait for the unchanged launcher's free-GPU thresholds to settle."""
    selected = set(map(int, gpus.split(',')))
    deadline, stable = time.monotonic() + timeout, 0
    while time.monotonic() < deadline:
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                       '--format=csv,noheader,nounits'], text=True)
        devices = {int(row[0]): [int(value) for value in row[1:]] for line in raw.splitlines() if (row := line.split(','))}
        available = all(index in devices and devices[index][0] <= 1024 and devices[index][1] <= 10 for index in selected)
        stable = stable + 1 if available else 0
        if stable >= 2:
            return
        time.sleep(1)
    raise RuntimeError('Selected GPUs did not reach the original free-GPU thresholds stably')


def run(args):
    model = args.model
    if args.before.resolve() == args.after.resolve():
        raise ValueError('Migration comparison requires separate before/after source checkouts; use the original-repeat control for one source')
    outputs, command_records = {}, {}
    report = {'harness_sha256': sha(__file__), 'model': model, 'steps': 2, 'training_seed': None, 'scope': 'two-update native behavior comparison, not convergence acceptance',
              'commands': {}, 'runs': {}, 'parameter_comparison': {'status': 'pending'}}
    for edition in ['before', 'after']:
        source = getattr(args, edition).resolve()
        project = getattr(args, 'project_' + edition).resolve()
        output = project / 'runs' / (args.run_name or model.lower() + '-two-update')
        outputs[edition] = output
        if edition == 'after' and outputs['before'].resolve() == output.resolve():
            raise ValueError('Before/after outputs must be independent; comparing a run with itself is invalid')
        config = project / 'configs' / (model + '.json')
        command = ['python3', '-B', str(source / 'tools/train.py'), model, '--project', str(project), '--config', str(config),
                   '--gpus', args.gpus or ('0' if model == 'GR00T' else '0,1,2,3,4,5,6,7'), '--steps', '2', '--output', str(output)]
        report['commands'][edition] = command
        if args.execute:
            log = args.report.parent / 'logs' / (model + '-' + edition + '.log')
            log.parent.mkdir(parents=True, exist_ok=True)
            if log.exists() or output.exists():
                raise ValueError('A new output and log are required; comparison never overwrites a prior run')
            wait_for_gpus(command[command.index('--gpus') + 1])
            print('START', model, edition, flush=True)
            started = time.monotonic()
            with log.open('w') as stream:
                process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            report['runs'][edition] = {'exit_code': process.returncode, 'seconds': time.monotonic() - started, 'log': str(log)}
            write(args.report, report)
            if process.returncode:
                return process.returncode
        report['runs'].setdefault(edition, {})
        report['runs'][edition].update(output=str(output), config_sha256=sha(config),
            effective_config=json.loads((output / 'train-config.json').read_text()),
            environment=json.loads((output / 'environment.json').read_text()),
            worker_bindings=json.loads((output / 'worker-bindings.json').read_text()),
            losses=losses(output / 'train.log'), training=json.loads((output / 'training.json').read_text()))
        effective = report['runs'][edition]['effective_config']
        if effective['steps'] != 2:
            raise ValueError('Comparison requires exactly two optimizer updates')
        if report['training_seed'] is None:
            report['training_seed'] = effective['seed']
        elif report['training_seed'] != effective['seed']:
            raise ValueError('Before and after training seeds differ')
        report['runs'][edition]['exit'] = json.loads((output / 'exit.json').read_text())
        report['runs'][edition]['exit_code'] = report['runs'][edition]['exit']['returncode']
        report['runs'][edition].setdefault('log', str(output / 'train.log'))
        launch = json.loads((output / 'launch.json').read_text())
        # Comparison-only runs reconstruct commands. Preserve the GPU selection
        # from the actual native launch, rather than a comparison CLI default.
        actual_gpus = ','.join(map(str, launch['gpus']))
        report['commands'][edition][command.index('--gpus') + 1] = actual_gpus
        report['runs'][edition]['launch_gpus'] = launch['gpus']
        report['runs'][edition]['command_source'] = ('executed_by_this_harness' if args.execute else
                                                     'reconstructed_from_native_launch_and_project_config')
        report['runs'][edition]['data_binding'] = {'declared': launch['data'], 'resolved': str(Path(launch['data']).resolve()),
            'episodes': launch['episodes'], 'fps': launch['fps'],
            'inventory_sha256': sha(source / 'datasets/v1.0/files.json')}
        write(args.report, report)
    report['same_resolved_data'] = (Path(json.loads((outputs['before'] / 'launch.json').read_text())['data']).resolve() ==
                                    Path(json.loads((outputs['after'] / 'launch.json').read_text())['data']).resolve())
    a, b = artifact(outputs['before']), artifact(outputs['after'])
    report['independence_conditions'] = independent_run_artifacts(outputs['before'], outputs['after'])
    report['independence_conditions']['different_source_checkouts'] = args.before.resolve() != args.after.resolve()
    if not all(report['independence_conditions'].values()):
        raise ValueError('Before/after checkpoints must be independent artifacts inside their own run outputs')
    if model == 'pi05':
        records = compare_orbax(a, b)
    elif model in ['FastWAM', 'XiaomiXR1']:
        records = compare_torch_checkpoint(a, b, model)
    else:
        records = compare_safetensors(a, b, recursive=model != 'GR00T')
        if model == 'GR00T':
            report['parameter_artifact_scope'] = 'Final Hugging Face root weights; identical step checkpoint is not counted twice'
    exact = all(row['exact_equal'] for row in records)
    report['parameter_comparison'] = {'status': 'completed', 'all_named_parameters_exact_equal': exact,
        'tensor_count': len(records), 'different_tensor_count': sum(not row['exact_equal'] for row in records),
        'max_abs_difference': (None if any(row.get('shape_or_dtype_mismatch') or row.get('finite_values') is not True for row in records)
                               else max((row.get('max_abs_difference') or 0) for row in records)), 'tensors': records}
    report['loss_records_exact_equal'] = report['runs']['before']['losses'] == report['runs']['after']['losses']
    report['loss_records_present'] = bool(report['runs']['before']['losses'] and report['runs']['after']['losses'])
    report['parameter_comparison']['all_parameter_values_finite_checked'] = all(row.get('finite_checked') and row.get('finite_values') for row in records)
    report['parameter_comparison']['parameter_elements'] = sum(row.get('elements', row.get('before', {}).get('elements', 0)) for row in records)
    report['evaluation_reload_validated'] = False
    evaluate_acceptance(report)
    write(args.report, report)
    print(json.dumps({key: value for key, value in report['parameter_comparison'].items() if key != 'tensors'}), flush=True)
    return 0 if report['comparison_passed'] else 1


def evaluate_acceptance(report):
    def normalized_config(config):
        config = dict(config)
        config['resources'] = {key: str(Path(value).resolve()) for key, value in config.get('resources', {}).items()}
        if config.get('cuda_compat_lib'):
            config['cuda_compat_lib'] = str(Path(config['cuda_compat_lib']).resolve())
        return config
    def versions(run):
        environment = run['environment']
        return {'python': environment['python'], 'torch_cuda': environment['torch_cuda'],
                'modules': {name: value['version'] for name, value in environment['modules'].items()}}
    a, b = report['runs']['before'], report['runs']['after']
    report['effective_configs_equal'] = normalized_config(a['effective_config']) == normalized_config(b['effective_config'])
    report['config_path_normalization'] = ['resources: resolve explicit paths', 'cuda_compat_lib: resolve explicit path']
    report['environment_versions_equal'] = versions(a) == versions(b)
    report['worker_sources_equal'] = ({row['source']: row['source_sha256'] for row in a['worker_bindings']['files']} ==
                                     {row['source']: row['source_sha256'] for row in b['worker_bindings']['files']})
    report['two_updates_completed'] = all(run['training'].get('completed_optimizer_steps', run['training'].get('optimizer_updates')) == 2
        and run['exit'].get('returncode') == 0 and run['exit'].get('training_process_completed') is True for run in [a, b])
    parameters = report['parameter_comparison']
    conditions = {'same_data': report['same_resolved_data'], 'same_config': report['effective_configs_equal'],
                  'same_environment': report['environment_versions_equal'], 'same_worker_sources': report['worker_sources_equal'],
                  'two_updates': report['two_updates_completed'], 'loss_records_present': report['loss_records_present'],
                  'loss_records_equal': report['loss_records_exact_equal'],
                  'parameters_nonempty': parameters['tensor_count'] > 0 and parameters['parameter_elements'] > 0,
                  'parameters_equal': parameters['all_named_parameters_exact_equal'],
                  'parameters_finite_checked': parameters['all_parameter_values_finite_checked']}
    conditions['same_actual_gpu_selection'] = bool(a.get('launch_gpus')) and a.get('launch_gpus') == b.get('launch_gpus')
    metadata = [run.get('data_binding', {}) for run in [a, b]]
    conditions['same_episode_count_and_fps'] = all(type(metadata[0].get(key)) is int and metadata[0][key] > 0 and
        metadata[0][key] == metadata[1].get(key) for key in ['episodes', 'fps'])
    identities = report.get('independence_conditions', {})
    conditions['independent_run_artifacts'] = bool(identities) and all(identities.values())
    report['acceptance_conditions'] = conditions
    report['parameter_comparison_passed'] = all(conditions[key] for key in ['parameters_nonempty', 'parameters_equal', 'parameters_finite_checked'])
    report['loss_unavailable'] = not report['loss_records_present']
    report['comparison_passed'] = all(conditions.values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--project-before', type=Path, required=True)
    parser.add_argument('--project-after', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--gpus')
    parser.add_argument('--run-name')
    parser.add_argument('--execute', action='store_true', help='Run the two fresh jobs; omitted compares already completed runs')
    options = parser.parse_args()
    raise SystemExit(run(options))
