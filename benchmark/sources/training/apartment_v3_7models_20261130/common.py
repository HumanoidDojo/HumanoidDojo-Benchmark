"""Shared invariants for eight independent, single-node Psi0 training jobs."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
import struct
import subprocess
import socket
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

JOB_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2] / 'models/Psi0'
BASE = ROOT.parent.parent
PYTHON = Path(sys.executable)
RUNTIME_STATUS_FILES = frozenset({'build_state.json', 'readiness.json', 'data_preprocessing.json',
    'disk_capacity.json', 'expected_weight_paths_20261129.json', 'expected_weight_paths_retail_20261129.txt'})


def plan():
    configuration = read_json(JOB_DIR / 'plan.json')
    psi = configuration.get('models', {}).get('Psi0', {})
    if 'defaults_file' in psi:
        psi.update(read_json(JOB_DIR / psi['defaults_file']))
    return configuration


def local_node():
    nodes = [node for node in plan()['nodes'] if node['hostname'] == socket.gethostname()]
    if len(nodes) != 1:
        raise RuntimeError(f'Host is not uniquely registered: {socket.gethostname()}')
    return nodes[0]


def fixed_global_batch(configuration, model):
    policy = configuration.get('batch_policy', {})
    if configuration.get('autotune', {}).get('enabled') or policy.get('automatic_batch_selection', False):
        raise ValueError('Automatic batch selection is disabled for these training jobs')
    batch = policy.get('model_overrides', {}).get(model, policy.get('global_batch', 128))
    recipe = configuration['models'][model]
    devices = configuration.get('gpus_per_experiment', 8)
    if recipe['global_batch'] != batch or recipe['per_gpu_batch'] * devices != batch:
        raise ValueError(f'{model} batch settings disagree with its fixed global batch of {batch}')
    return batch


def format_run_directory(output_root, group, run_id, hostname, batch=128):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', run_id):
        raise ValueError('run-id must contain 1-64 letters, digits, dots, underscores or hyphens')
    for component in (group, hostname):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', component):
            raise ValueError('Invalid experiment group or hostname')
    return Path(output_root) / group / f'train40k_batch{batch}_8gpu_{run_id}_{hostname}'


def run_directory(group, run_id, model='Psi0'):
    if group not in plan()['groups']:
        raise ValueError(f'Unknown experiment recipe: {group}')
    specification = plan()['models'][model]
    output_root = Path(specification['output_root']).resolve()
    if not output_root.is_relative_to((BASE / 'alt').resolve()):
        raise ValueError('Output root must stay under alt')
    batch='auto' if plan().get('autotune',{}).get('enabled') else specification['global_batch']
    return format_run_directory(output_root, group, run_id, socket.gethostname(), batch)


def clean_training_environment(environment):
    environment = dict(environment)
    distributed_names = {'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE',
                         'MASTER_ADDR', 'MASTER_PORT', 'GROUP_RANK', 'ROLE_RANK', 'NODE_RANK'}
    for key in list(environment):
        if key in distributed_names or key.startswith(('TORCHELASTIC_', 'SLURM_')):
            environment.pop(key)
    return environment


def now() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str) + '\n')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(16 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_sources():
    expected = read_json(JOB_DIR / 'source_sha256.json')
    for name, digest in expected.items():
        target = Path(name) if Path(name).is_absolute() else ROOT / name
        if sha256(target) != digest:
            raise RuntimeError(f'Original model source changed since code preparation: {name}')


def verify_package():
    for name, digest in read_json(JOB_DIR / 'package_sha256.json').items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise RuntimeError(f'The prepared training package changed: {name}')
        if name in RUNTIME_STATUS_FILES:
            continue
        if sha256(JOB_DIR / relative) != digest:
            raise RuntimeError(f'The prepared training package changed: {name}')


def resources_ready():
    result = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True, timeout=15)
    rows = {}
    for line in result.splitlines():
        index, uuid, name, total, used, utilization = [part.strip() for part in line.split(',')]
        rows[int(index)] = dict(index=int(index), uuid=uuid, name=name,
                                total_mib=int(total), used_mib=int(used), utilization=int(utilization))
    node = local_node()
    for index, uuid in zip(node['gpus'], node['gpu_uuids'], strict=True):
        if index not in rows or rows[index]['uuid'] != uuid:
            raise RuntimeError(f'GPU {index} is unavailable')
        gpu = rows[index]
        if gpu['used_mib'] > 1024 or gpu['utilization'] > 10 or gpu['total_mib'] - gpu['used_mib'] < 64000:
            raise RuntimeError(f'GPU {index} is occupied: {gpu}')
    processes = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader'], text=True, timeout=15).strip()
    if processes:
        raise RuntimeError(f'GPU compute processes are already running: {processes}')
    return [rows[index] for index in node['gpus']]


def tensor_header(path):
    path = Path(path)
    with path.open('rb') as stream:
        size, = struct.unpack('<Q', stream.read(8))
        if not 0 < size <= 32 * 1024**2:
            raise ValueError('Unexpected safetensors header size')
        header = {key: value for key, value in json.loads(stream.read(size)).items()
                  if key != '__metadata__'}
    end = 0
    for start, stop in sorted(value['data_offsets'] for value in header.values()):
        if start != end or stop < start:
            raise ValueError(f'Incomplete tensor ranges: {path}')
        end = stop
    if path.stat().st_size != 8 + size + end:
        raise ValueError(f'Truncated model file: {path}')
    return header


def validate_final(output, model='Psi0'):
    output = Path(output)
    if model=='XiaomiXR1':
        from xiaomi_entry import final_check
        return final_check(output)
    if model in ('FastWAM','OpenWAM'):
        marker=read_json(output/'integrity.json');weight=output/'checkpoints/weights/step_040000.pt'
        if marker['step']!=40000 or marker['global_batch']!=128 or marker['resume_state_saved'] or weight.stat().st_size!=marker['model_bytes']:
            raise ValueError('Invalid WAM final policy export')
        import torch
        payload=torch.load(weight,weights_only=True,mmap=True,map_location='cpu')
        for name in ['optimizer','scheduler','rng','rng_by_rank']:
            if name in payload:raise ValueError('Unexpected resumable WAM state')
        tensors=payload.get('mot') if model=='FastWAM' else payload.get('model')
        if not tensors or not all(isinstance(value,torch.Tensor) for value in tensors.values()):raise ValueError('Invalid WAM parameter dictionary')
        step=payload.get('step') if model=='FastWAM' else payload.get('progress',{}).get('step')
        if step!=40000:raise ValueError('WAM parameter step differs')
        if model=='OpenWAM' and payload.get('checkpoint_kind')!='policy':raise ValueError('Expected an OpenWAM policy archive')
        if model=='FastWAM' and not (output/'dataset_stats.json').is_file():raise ValueError('FastWAM normalization metadata missing')
        if list((output/'checkpoints').rglob('step_*.pt'))!=[weight] or (output/'last.pt').exists() or (output/'last').exists():
            raise ValueError('Unexpected intermediate WAM checkpoint')
        return dict(status='passed',final_step=40000,weight_path=str(weight),model_bytes=weight.stat().st_size,resume_state_saved=False,validated_at=now())
    if model in ('GR00T','StarVLA'):
        checkpoint=output/'final_model';marker=read_json(checkpoint/'integrity.json')
        if marker['step']!=40000 or marker['resume_state_saved'] or marker['global_batch']!=128:
            raise ValueError('Invalid final-only model export')
        if model=='GR00T':
            index=checkpoint/'model.safetensors.index.json'
            shards=set(read_json(index)['weight_map'].values()) if index.exists() else {'model.safetensors'}
            for shard in shards:tensor_header(checkpoint/shard)
            for name in ('config.json','processor_config.json','statistics.json'):
                if not (checkpoint/name).is_file():raise ValueError(f'Missing GR00T inference asset: {name}')
            weight=checkpoint
        else:
            weight=checkpoint/'pytorch_model.pt'
            if weight.stat().st_size!=marker['model_bytes']:raise ValueError('StarVLA export size differs')
            import torch
            tensors=torch.load(weight,weights_only=True,mmap=True,map_location='cpu')
            if not tensors or not all(isinstance(x,torch.Tensor) for x in tensors.values()):raise ValueError('Invalid StarVLA parameter dictionary')
            for name in ('config.yaml','dataset_statistics.json'):
                if not (checkpoint/name).is_file():raise ValueError('StarVLA inference assets missing')
        if list(output.glob('checkpoint-*')) or list(output.rglob('optimizer.pt')) or list(output.rglob('random_states_*')):
            raise ValueError('Unexpected intermediate or resumable state')
        return dict(status='passed',final_step=40000,weight_path=str(weight),resume_state_saved=False,validated_at=now())
    if model == 'XR1':
        checkpoint = output / 'checkpoint-40000'
        marker = read_json(checkpoint / 'integrity.json')
        weight = checkpoint / 'pretrained_model/model.safetensors'
        header = tensor_header(weight)
        if marker['step'] != 40000 or marker['resume_state_saved'] or not header:
            raise ValueError('Invalid XR1 final export')
        if weight.stat().st_size != marker['model_bytes']:
            raise ValueError('XR1 final weight size differs')
        if list(checkpoint.rglob('*optim*')) or list(checkpoint.glob('random_states_*')):
            raise ValueError('Unexpected XR1 resume state')
        if [p.name for p in output.glob('checkpoint-*')] != ['checkpoint-40000']:
            raise ValueError('Unexpected XR1 intermediate checkpoint')
        return dict(status='passed', final_step=40000, weight_path=str(weight), model_bytes=weight.stat().st_size,
                    resume_state_saved=False, exported_tensors=len(header), validated_at=now())
    if model == 'pi05':
        checkpoint = output / 'checkpoints/40000'
        marker = read_json(checkpoint / 'integrity.json')
        weight = checkpoint / 'params'
        if marker['step'] != 40000 or marker['resume_state_saved'] or not (weight/'_METADATA').is_file():
            raise ValueError('Pi05 final export is incomplete')
        if not list(weight.rglob('*.ocdbt')) and not (weight/'manifest.ocdbt').is_file():
            raise ValueError('Pi05 parameter data missing')
        if not list((checkpoint/'assets').rglob('norm_stats.json')) or list((output/'checkpoints').rglob('train_state')):
            raise ValueError('Pi05 normalization missing or unwanted resume state present')
        steps=[p.name for p in (output/'checkpoints').iterdir() if p.name.isdigit()]
        if steps != ['40000']:
            raise ValueError('Unexpected Pi05 intermediate checkpoint')
        return dict(status='passed',final_step=40000,weight_path=str(weight),resume_state_saved=False,validated_at=now())
    checkpoint = output / 'checkpoints/ckpt_40000'
    model = checkpoint / 'model.safetensors'
    marker = read_json(checkpoint / 'integrity.json')
    if marker['step'] != 40000 or marker['resume_state_saved']:
        raise ValueError('Final-only checkpoint marker differs')
    header = tensor_header(model)
    if not any(key.startswith('action_header.') for key in header):
        raise ValueError('The action expert is missing from the export')
    if not any(key.startswith('vlm_model.') for key in header):
        raise ValueError('The frozen VLM is missing from the export')
    if model.stat().st_size != marker['files']['model.safetensors']['bytes']:
        raise ValueError('Final weight size differs from the published integrity record')
    if list(checkpoint.glob('*.bin')) or list(checkpoint.glob('random_states_*')):
        raise ValueError('Unexpected optimizer or RNG state')
    if {p.name for p in (output / 'checkpoints').iterdir()} != {'ckpt_40000'}:
        raise ValueError('Unexpected intermediate checkpoint')
    return dict(status='passed', final_step=40000, exported_tensors=len(header),
                weight_path=str(model), model_bytes=model.stat().st_size,
                resume_state_saved=False, validated_at=now())
