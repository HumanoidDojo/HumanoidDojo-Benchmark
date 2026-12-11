"""Package a completed native training artifact for its existing evaluator.

Run with the selected model Python. No GPU is requested. Metadata is copied
from saved training outputs; statistics are never recomputed or invented.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import read, write, sha, validate_model, validate_fastwam_timebase, native_training_contract
from checkpoint_layout import validate_checkpoint


def first_file(candidates, label):
    for candidate in candidates:
        candidate = Path(candidate)
        if candidate.is_file():
            return candidate.resolve(strict=True)
    raise ValueError('Missing saved training '+label+': '+', '.join(map(str, candidates)))


def link_file(source, destination, records):
    source = Path(source).resolve(strict=True)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise ValueError('Expected a source file: '+str(source))
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)
    digest = sha(source)
    if sha(destination) != digest:
        raise ValueError('Export changed source bytes: '+str(source))
    records.append(dict(source=str(source), output=str(destination), sha256=digest, bytes=source.stat().st_size))


def link_tree(source, destination, records):
    source = Path(source).resolve(strict=True)
    if not source.is_dir():
        raise ValueError('Expected a source directory: '+str(source))
    for item in sorted(source.iterdir()):
        if item.is_dir():
            link_tree(item, Path(destination)/item.name, records)
        else:
            link_file(item, Path(destination)/item.name, records)


def final_step(report):
    for name in ('completed_optimizer_steps', 'optimizer_updates'):
        if type(report.get(name)) is int and report[name] > 0:
            return report[name]
    raise ValueError('Training report must record completed optimizer updates')


def normalization_xr1(path):
    try:
        stats = read(path)['normalization']
        for key, width in (('state', 46), ('action', 78)):
            means, stds = stats[key]['mean'], stats[key]['std']
            if len(means) != width or len(stds) != width or not all(math.isfinite(x) for x in means+stds) or not all(x > 0 for x in stds):
                return False
        return True
    except (KeyError, TypeError, OSError, ValueError):
        return False


def xiaomi_weights(source, destination):
    """Re-envelope complete Lightning/ZeRO2 weights without changing tensors.

    ZeRO2 keeps a full model replica in its model-state file. We deliberately
    do not substitute FP32 optimizer master weights or accept partitioned
    ZeRO3 tensors. A Lightning wrapper prefix is serialization, not a layer.
    """
    import torch
    source = Path(source)
    deep_speed = source.is_dir()
    if deep_speed:
        matches = sorted(source.glob('*/mp_rank_00_model_states.pt'))
        if len(matches) != 1:
            raise ValueError('Xiaomi ZeRO2 export needs one checkpoint/mp_rank_00_model_states.pt')
        source = matches[0]
    payload = torch.load(source, map_location='cpu', mmap=True, weights_only=False)
    state = payload.get('module' if deep_speed else 'state_dict')
    if not isinstance(state, dict) or not state or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError('Expected a complete native Xiaomi model state dictionary')
    if deep_speed:
        shapes = payload.get('param_shapes')
        if not isinstance(shapes, list) or not shapes:
            raise ValueError('ZeRO2 model states must declare param_shapes')
        for group in shapes:
            for name, shape in group.items():
                if name not in state or tuple(state[name].shape) != tuple(shape):
                    raise ValueError('Partitioned or missing Xiaomi tensor: '+name)
    wrapper = '_forward_module.'
    prefixed = [name.startswith(wrapper) for name in state]
    if any(prefixed) and not all(prefixed):
        raise ValueError('Mixed Lightning wrapper prefixes are ambiguous')
    normalized = {name.removeprefix(wrapper) if all(prefixed) else name: tensor for name, tensor in state.items()}
    if len(normalized) != len(state):
        raise ValueError('Lightning wrapper removal collides with another tensor')
    torch.save({'module': normalized}, destination)
    saved = torch.load(destination, map_location='cpu', mmap=True, weights_only=True)['module']
    if set(saved) != set(normalized) or any(normalized[k].dtype != saved[k].dtype or
            normalized[k].shape != saved[k].shape or not torch.equal(normalized[k], saved[k]) for k in normalized):
        raise ValueError('Xiaomi export changed checkpoint tensor values')
    return dict(source=str(source), source_sha256=sha(source), output_sha256=sha(destination), tensors=len(state),
                lightning_wrapper_removed=all(prefixed), native_deepspeed_model_states=deep_speed,
                transformation='complete native model state -> module envelope; tensor values and dtypes unchanged')


def export_training(training_output, output, model, resources=None):
    root = Path(training_output).expanduser().resolve(strict=True)
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise ValueError('Export output already exists; choose a new directory: '+str(output))
    manifest_path = root/'checkpoint-manifest.json'
    manifest = read(manifest_path)
    if (manifest.get('schema'), manifest.get('suite'), manifest.get('physical_action_dim')) != (
            'humanoiddojo-native-training-checkpoint-v1', 'Main', 78):
        raise ValueError('This exporter accepts completed Main native training manifests only')
    name = model.get('checkpoint_format')
    if name != manifest.get('model'):
        raise ValueError('Selected evaluation format differs from training model')
    report_path = root/manifest.get('training_report', 'training.json')
    report = read(report_path)
    if report.get('status') != 'completed':
        raise ValueError('Training must complete before export')
    step = final_step(report)
    checkpoint = Path(manifest['checkpoint'])
    if not checkpoint.is_absolute():
        checkpoint = root/checkpoint
    checkpoint = checkpoint.resolve(strict=True)
    bindings_path = root/'worker-bindings.json'
    bindings = read(bindings_path).get('bindings', {}) if bindings_path.is_file() else {}
    supplied = dict(manifest.get('resources', {}), **(resources or {}))
    protected = [root, checkpoint, Path(manifest['dataset'])]
    protected.extend(Path(value) for value in supplied.values())
    if bindings.get('source'):
        protected.append(Path(bindings['source']))
    for source in protected:
        source = source.resolve()
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('Export output must be disjoint from training, checkpoint, dataset and resource sources: '+str(source))
    spec = copy.deepcopy(model)
    fps, horizon = native_training_contract(manifest)
    spec['action_rate_hz'] = fps
    spec['training_timebase'] = dict(fps=fps, native_action_horizon=horizon,
                                    source='saved native training manifest')
    train_config = root/manifest.get('config', 'train-config.json')
    if train_config.is_file() and read(train_config).get('fps', fps) != fps:
        raise ValueError('Saved train config and manifest fps differ')
    if train_config.is_file() and not spec.get('cuda_compat_lib'):
        compat = read(train_config).get('cuda_compat_lib')
        if compat:
            from execution import compat_library
            spec['cuda_compat_lib'] = compat_library(compat)
    spec['resources'] = {k: str(Path(v).resolve(strict=True)) for k, v in supplied.items()
                         if k in set(spec.get('required_resources', [])) | {'tokenizer'}}
    spec['policy_python'] = sys.executable
    records, transformations = [], []
    target = output/'checkpoint'
    target.mkdir(parents=True)
    if name == 'XR1':
        link_tree(checkpoint/'pretrained_model', target/'pretrained_model', records)
        candidates = [checkpoint/'data_features.json', checkpoint.parent/'data_features.json']
        features = next((p for p in candidates if normalization_xr1(p)), None)
        if features is None:
            raise ValueError('XR1 needs the saved train-run state46/action78 normalization; no statistics are synthesized')
        link_file(features, target/'data_features.json', records)
    elif name == 'Psi0':
        link_file(checkpoint/'model.safetensors', target/'model.safetensors', records)
        config = first_file([checkpoint/'run_config.json', checkpoint.parent.parent/'run_config.json',
                             root/'run/run_config.json'], 'Psi0 run_config.json')
        link_file(config, target/'run_config.json', records)
        data = Path(bindings.get('data', manifest['dataset']))
        statistics = first_file([checkpoint/'dataset_statistics.json', checkpoint/'stats_psi0.json',
                                 config.parent/'dataset_statistics.json', data/'meta/stats_psi0.json'], 'Psi0 normalization')
        link_file(statistics, target/'dataset_statistics.json', records)
        if 'qwen' not in spec['resources']:
            foundation = Path(supplied['weights']).resolve(strict=True)
            if read(foundation/'config.json').get('model_type') != 'qwen3_vl':
                raise ValueError('Psi0 training foundation must declare model_type=qwen3_vl')
            spec['resources']['qwen'] = str(foundation)
    elif name == 'pi05':
        native_config = read(root/'pi05-native-config.json')
        if native_config.get('model', {}).get('action_horizon') != horizon:
            raise ValueError('pi05 native model config and training manifest action_horizon differ')
        spec['action_horizon'] = horizon
        link_tree(checkpoint/'params', target/'params', records)
        link_tree(checkpoint/'assets', target/'assets', records)
        if 'tokenizer' in supplied:
            tokenizer = Path(supplied['tokenizer']).resolve(strict=True)
            tokenizer = tokenizer/'paligemma_tokenizer.model' if tokenizer.is_dir() else tokenizer
            if not tokenizer.is_file():
                raise ValueError('pi05 needs its saved paligemma_tokenizer.model file')
            spec.setdefault('environment', {})['DOJO_TOKENIZER'] = str(tokenizer)
    elif name == 'GR00T':
        native = checkpoint if (checkpoint/'config.json').is_file() else checkpoint/f'checkpoint-{step}'
        for item in sorted(native.iterdir()):
            if item.is_file() and (item.suffix in ('.safetensors', '.json') or item.name == 'chat_template.jinja'):
                link_file(item, target/item.name, records)
        if (native/'processor').is_dir():
            link_tree(native/'processor', target/'processor', records)
    elif name == 'FastWAM':
        from omegaconf import OmegaConf
        weights = checkpoint/'weights'/f'step_{step:06d}.pt'
        config = first_file([root/'config.yaml', root/'effective-config.yaml'], 'FastWAM config')
        cfg = OmegaConf.load(config)
        native_horizon = int(cfg.data.train.num_frames)-1
        if native_horizon != horizon:
            raise ValueError('FastWAM saved config and training manifest action_horizon differ')
        stride = int(cfg.data.train.global_sample_stride)
        spec['action_horizon'] = native_horizon*stride
        validate_fastwam_timebase(spec, native_horizon, stride)
        link_file(weights, target/'model.pt', records)
        link_file(config, target/'config.yaml', records)
        link_file(root/'dataset_stats.json', target/'dataset_stats.json', records)
        spec['parameters']['checkpoint_file'] = 'model.pt'
        if 'wan' not in spec['resources']:
            foundation = Path(supplied['foundation']).resolve(strict=True)
            if not (foundation/'Wan2.2_VAE.pth').is_file():
                raise ValueError('Provide --resource wan with the exact saved Wan2.2_VAE.pth directory')
            spec['resources']['wan'] = str(foundation)
        if 'text_cache' not in spec['resources'] and bindings.get('text-cache'):
            spec['resources']['text_cache'] = str(Path(bindings['text-cache']).resolve(strict=True))
    elif name == 'XiaomiXR1':
        native = checkpoint/f'final-step-{step:06d}.ckpt'
        transformations.append(xiaomi_weights(native, target/'model_states.pt'))
        link_file(root/'normalization.json', target/'normalization.json', records)
        effective = read(root/'effective-config.json')
        write(target/'model-config.json', effective['model'])
        records.append(dict(source=str(root/'effective-config.json'), source_sha256=sha(root/'effective-config.json'),
                            output=str(target/'model-config.json'), transformation='saved model sub-object only'))
    else:
        raise ValueError('No native export implementation for '+str(name))
    validate_model(spec)
    validate_checkpoint(target, spec)
    missing = set(spec.get('required_resources', []))-spec['resources'].keys()
    if missing:
        raise ValueError('Export needs explicit resources: '+', '.join(sorted(missing)))
    write(output/'model.json', spec)
    receipt = dict(schema='humanoiddojo-evaluation-export-v1', model=name, suite='Main',
                   training_manifest=str(manifest_path), training_manifest_sha256=sha(manifest_path),
                   training_report_sha256=sha(report_path), completed_optimizer_steps=step,
                   checkpoint=str(target), model_config=str(output/'model.json'),
                   files=records, transformations=transformations,
                   evaluation_reload_validated=False, statistics_recomputed=False)
    write(output/'export.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-output', type=Path, required=True)
    parser.add_argument('--model-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    model = read(args.model_config)
    print(json.dumps(export_training(args.training_output, args.output, model, model.get('resources')), indent=2))


if __name__ == '__main__':
    main()
