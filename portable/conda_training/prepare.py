"""Prepare complete existing single-task model-specific views without modifying source data."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def fastwam_text(source, foundation, dataset, output):
    sys.path[:0] = [str(source / 'src'), str(source)]
    import torch
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    from fastwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
    from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
    task = json.loads((dataset / 'meta/tasks.jsonl').read_text().splitlines()[0])['task']
    prompt = DEFAULT_PROMPT.format(task=task)
    filename = hashlib.sha256(prompt.encode()).hexdigest() + '.t5_len128.wan22ti2v5b.pt'
    output.mkdir()
    _, text_cfg, _, tokenizer_cfg = _resolve_configs(model_id=str(foundation),
        tokenizer_model_id=str(foundation), redirect_common_files=False)
    text_cfg.download_if_necessary()
    tokenizer_cfg.download_if_necessary()
    encoder = _load_registered_model(text_cfg.path, 'wan_video_text_encoder',
                                    torch_dtype=torch.bfloat16, device='cuda').eval()
    tokenizer = HuggingfaceTokenizer(name=tokenizer_cfg.path, seq_len=128, clean='whitespace')
    with torch.inference_mode():
        ids, mask = tokenizer([prompt], return_mask=True, add_special_tokens=True)
        ids, mask = ids.cuda(), mask.to(device='cuda', dtype=torch.bool)
        context = encoder(ids, mask)
    torch.save({'context': context[0].cpu().contiguous(), 'mask': mask[0].cpu().contiguous()}, output / filename)
    print('Prepared H10 text embedding:', filename, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resources', required=True)
    p.add_argument('--task', default='H10', help='Public Main task ID; numeric task_index is preserved')
    a = p.parse_args()
    resources = json.loads(a.resources)
    bindings = dict(resources, output=str(a.output), data=str(a.data), repo=str(a.repo),
                    packages=str(a.output / 'unused-packages'),
                    **{'packages-base': str(a.output / 'unused-packages-base')})
    if a.model == 'XR1':
        module = load('xr1_prepare', a.repo / 'portable/xr1/prepare.py')
        source = module.prepare(a.repo, a.output / 'source-input')
        bindings['source'] = str(source)
    elif a.model == 'Psi0':
        module = load('psi0_convert', a.repo / 'portable/psi0/convert.py')
        version = json.loads((a.repo / 'portable/psi0/contract.json').read_text())['numbering_version']
        module.convert(a.data, a.output / 'data-input', a.task, version)
        bindings['data'] = str(a.output / 'data-input')
        bindings['source'] = str(a.repo / 'benchmark/sources/models/Psi0')
    elif a.model in ['FastWAM', 'pi05', 'XiaomiXR1']:
        module = load('legacy_data_view', a.repo / 'portable/native/scripts/data_view.py')
        view = module.create(a.data, a.output / 'data-input')
        proof = json.loads((a.output / 'conversion.json').read_text())
        proof.update(task=a.task, fps=50)
        write(a.output / 'conversion.json', proof)
        bindings['data'] = str(view)
        if a.model == 'pi05':
            import numpy as np
            import pyarrow.parquet as pq
            module = load('pi05_prepare', a.repo / 'portable/pi05/prepare.py')
            bindings['source'] = str(module.prepare(a.repo, a.output / 'source-input'))
            state, action = [], []
            for f in sorted((view / 'data').rglob('*.parquet')):
                table = pq.read_table(f)
                state.append(np.array(table['observation.state'].to_pylist(), dtype=np.float32))
                action.append(np.concatenate([np.array(table[key].to_pylist(), dtype=np.float32)
                    for key in ['action.motion_token', 'teleop.left_hand_joints', 'teleop.right_hand_joints']], axis=1))
            stats = {}
            for key, arrays in [('state', state), ('actions', action)]:
                x = np.concatenate(arrays).astype(np.float64)
                stats[key] = {k: v.tolist() for k, v in dict(mean=x.mean(0), std=x.std(0),
                    q01=np.quantile(x, .01, axis=0), q99=np.quantile(x, .99, axis=0)).items()}
            binding = a.output / 'binding'
            binding.mkdir()
            write(binding / 'norm_stats.json', {'norm_stats': stats})
            bindings.update(binding=str(binding), lerobot=str(Path(bindings['source']) / 'external/lerobot'))
        elif a.model == 'FastWAM':
            source = a.repo / 'portable/native/sources/fastwam-source'
            fastwam_text(source, Path(resources['foundation']), view, a.output / 'text-cache')
            bindings['text-cache'] = str(a.output / 'text-cache')
        else:
            source = a.repo / 'portable/native/sources/xiaomi-source'
            converter = load('xiaomi_converter', source / 'scripts/data/locomanilab_sonic_to_xr1_json.py')
            episodes = a.output / 'episodes'
            episodes.mkdir()
            (episodes / 'videos').symlink_to(view / 'videos', target_is_directory=True)
            info = json.loads((view / 'meta/info.json').read_text())
            task = json.loads((view / 'meta/tasks.jsonl').read_text().splitlines()[0])['task']
            assert info['fps'] == 50
            for f in sorted((view / 'data').rglob('*.parquet')):
                index = int(f.stem.split('_')[-1])
                relative = info['video_path'].format(episode_index=index,
                    episode_chunk=index // info['chunks_size'], video_key='observation.images.ego_view')
                payload = converter.convert_episode(f, episodes / relative, task)
                write(episodes / (f.stem + '.json'), payload)
            bindings['data'] = str(episodes)
    elif a.model == 'GR00T':
        # GR00T dispatches the backbone from the canonical name embedded in
        # the local path. Preserve that name without modifying the source model.
        alias = a.output / 'resource-aliases/nvidia/Cosmos-Reason2-2B'
        alias.parent.mkdir(parents=True)
        alias.symlink_to(Path(resources['cosmos']), target_is_directory=True)
        bindings['cosmos'] = str(alias)
    else:
        raise ValueError('Unknown model')
    write(a.output / 'prepared-bindings.json', bindings)
    write(a.output / 'data-selection.json', {'task': a.task, 'episodes': json.loads((a.data / 'meta/info.json').read_text())['total_episodes'],
          'fps': 30 if a.model == 'Psi0' else 50, 'source': str(a.data),
          'selection': 'all source training episodes; short runs sample from the full dataset'})


if __name__ == '__main__':
    main()
