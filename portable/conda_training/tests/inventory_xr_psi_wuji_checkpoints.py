"""Read actual original XR1/Psi0 Wuji checkpoint files and small metadata only.

No neural import, GPU, payload tensor read, training or file mutation. Earlier
concat tactile models and later post-DiT models are separate candidate records.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct


CASES = [
    dict(id='XR1-wuji-noTac-original-profile-r02', model='XR1', tactile=False,
         architecture='original_no_tactile', profile='XR1-wuji',
         run='alt/XR-1/dex_fourtask_20261201/xr1_no_tactile_50hz/r02/checkpoint-40000',
         tensor='pretrained_model/model.safetensors', config='config.json'),
    dict(id='XR1-wuji-Tac-postdit-original-profile', model='XR1', tactile=True,
         architecture='bench2dex_postdit', profile='XR1-wuji',
         run='jobs/psi0_xr1_bench2dex_smoke_20261204/formal_runs/xr1_20261203_180035_1646229/train/checkpoint-40000',
         tensor='pretrained_model/model.safetensors', config='config.json'),
    dict(id='Psi0-wuji-noTac-original-profile-r01', model='Psi0', tactile=False,
         architecture='original_no_tactile', profile='Psi0-wuji',
         run='alt/Psi0/dex_fourtask_20261201/psi0_no_tactile_30hz/r01',
         tensor='checkpoints/ckpt_40000/model.safetensors', config='run_config.json'),
    dict(id='Psi0-wuji-Tac-concat-original-profile-r01', model='Psi0', tactile=True,
         architecture='original_layerwise_concat', profile='Psi0-wuji',
         run='alt/Psi0/dex_fourtask_20261201/psi0_tactile_30hz/r01',
         tensor='checkpoints/ckpt_40000/model.safetensors', config='run_config.json'),
    dict(id='Psi0-wuji-Tac-postdit-original-training', model='Psi0', tactile=True,
         architecture='bench2dex_postdit', profile=None,
         run='jobs/psi0_xr1_bench2dex_smoke_20261204/formal_runs/psi0_20261203_182744_2887327/train',
         tensor='checkpoints/ckpt_40000/model.safetensors', config='run_config.json'),
]


def file_info(path):
    if not path.is_file():
        return dict(path=str(path), exists=False)
    value = dict(path=str(path), exists=True, bytes=path.stat().st_size)
    if path.stat().st_size < 4*1024**2:
        value['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return value


def header(path):
    with path.open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        if length > 16*1024**2:
            raise ValueError('Unexpectedly large checkpoint header')
        raw = stream.read(length)
        result = json.loads(raw)
    tensors = {name:value for name,value in result.items() if name != '__metadata__'}
    size = path.stat().st_size
    if not tensors or any(not 0 <= value['data_offsets'][0] <= value['data_offsets'][1] <= size-length-8 for value in tensors.values()):
        raise ValueError('Truncated or empty checkpoint tensor inventory')
    return dict(header_sha256=hashlib.sha256(raw).hexdigest(), tensors=len(tensors),
        dtype_counts=dict(Counter(value['dtype'] for value in tensors.values())),
        tensor_inventory=tensors, persistent_tactile_keys=[name for name in tensors if 'tactile' in name],
        postdit_fusion_keys=[name for name in tensors if 'tactile_fusion' in name or 'postdit' in name],
        tensor_payload_read=False, full_payload_sha256_recomputed=False)


def inventory(root):
    rows = []
    for case in CASES:
        run = root/case['run']
        payload = run/case['tensor']
        row = dict(**case, absolute_run=str(run), actual_payload=file_info(payload))
        if payload.is_file():
            row['header'] = header(payload)
        names = [case['config'], 'stats.json', 'dataset_statistics.json', 'tactile_contract.json',
                 'clip.pt', 'integrity.json', 'progress.json', 'assets.json',
                 'pretrained_model/config.json', 'checkpoints/ckpt_40000/assets.json',
                 'checkpoints/ckpt_40000/stats.json', 'checkpoints/ckpt_40000/run_config.json',
                 'checkpoints/ckpt_40000/tactile_contract.json', 'checkpoints/ckpt_40000/integrity.json']
        row['metadata_files'] = {name:file_info(run/name) for name in names}
        cfg = run/case['config']
        if cfg.is_file():
            value = json.loads(cfg.read_text())
            if case['model'] == 'XR1':
                row['configuration'] = {key:value.get(key) for key in ('fps','horizon','state_dim','action_dim','steps','seed','precision','use_tactile','datasets')}
            else:
                mc=value['model']
                row['configuration'] = dict(model={key:mc.get(key) for key in ('action_dim','odim','action_chunk_size','n_cams','use_tactile','rtc','eval_diffusion_steps','vlm_layer_indices','model_name_or_path')},
                    max_training_steps=value['train'].get('max_training_steps'), seed=value['seed'],
                    train_repo_ids=value['data'].get('train_repo_ids'))
        row['neural_weights_loaded'] = False
        row['neural_inference_verified'] = False
        rows.append(row)
    return dict(schema='humanoiddojo-xr-psi-wuji-original-artifact-inventory-v1', root=str(root), cases=rows,
        scope='Actual file/header and small metadata checks; no neural import, GPU or current full-payload hash. Historical verified download manifests are not treated as present tensor files.',
        gpu_used=False, training_started=False, scoring=False, real_hardware_connected=False)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a new inventory report')
    report=inventory(args.root.resolve(strict=True))
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(cases=len(report['cases']), actual_payloads=sum(row['actual_payload']['exists'] for row in report['cases']), output=str(args.output))))
