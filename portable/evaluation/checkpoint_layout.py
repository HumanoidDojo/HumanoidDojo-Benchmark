"""Fail early on incompatible native checkpoint formats, before loading a GPU."""
import json
from pathlib import Path


def fastwam_checkpoint_file(root, parameters):
    selected = parameters.get('checkpoint_file')
    if selected:
        relative = Path(selected)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('FastWAM checkpoint_file must be relative to its checkpoint directory')
        files = [root/relative]
    else:
        files = sorted(set(root.glob('*.pt')) | set((root/'checkpoints/weights').glob('*.pt')))
    if len(files) != 1 or not files[0].is_file():
        raise ValueError('FastWAM needs one .pt checkpoint (or parameters.checkpoint_file for an explicit selection)')
    return files[0]


def validate_checkpoint(root, model):
    name = model['name']
    # Display names are open-ended. Only explicitly selected native formats
    # receive built-in layout validation; the custom adapter owns its loader.
    format_name = model.get('checkpoint_format')
    if format_name is None:
        return
    formats = {'XR1': ['data_features.json', 'pretrained_model/config.json', 'pretrained_model/model.safetensors'],
                'pi05': ['params/_METADATA'],
                'Psi0': ['model.safetensors', 'run_config.json'],
                'GR00T': ['config.json'],
                'XiaomiXR1': ['model_states.pt', 'normalization.json', 'model-config.json'],
                'FastWAM': ['config.yaml', 'dataset_stats.json']}
    if format_name not in formats:
        raise ValueError('Unknown checkpoint_format; omit it for a custom adapter: '+str(format_name))
    required = formats[format_name]
    for rel in required:
        if not (root/rel).is_file():
            raise ValueError(f'Missing {name} checkpoint file: {rel}')
    if format_name == 'FastWAM':
        fastwam_checkpoint_file(root, model.get('parameters', {}))
        stats = json.loads((root/'dataset_stats.json').read_text())
        if not all(k in stats.get('action', {}) for k in ('motion_token', 'left_hand_joints', 'right_hand_joints')) or 'default' not in stats.get('state', {}):
            raise ValueError('FastWAM needs its checkpoint-bound SONIC action/state dataset_stats.json')
    if format_name == 'pi05':
        assets = list((root/'assets').glob('*/norm_stats.json'))
        asset = model.get('parameters', {}).get('asset_id')
        if asset:
            assets = [p for p in assets if p.parent.name == asset]
        if len(assets) != 1:
            raise ValueError('pi05 needs exactly one assets/ASSET_ID/norm_stats.json (or parameters.asset_id)')
        if not any((root/'params').rglob('manifest.ocdbt')):
            raise ValueError('pi05 requires the native Orbax/OCDBT parameter shards')
    if format_name == 'GR00T':
        if not list(root.glob('*.safetensors')):
            raise ValueError('GR00T requires full fine-tuned safetensors weights')
        if not any((p/'processor_config.json').is_file() for p in (root, root/'processor')):
            raise ValueError('GR00T requires its checkpoint-bound processor/statistics')
        processor = root if (root/'processor_config.json').is_file() else root/'processor'
        for filename in ('statistics.json', 'embodiment_id.json'):
            if not (processor/filename).is_file():
                raise ValueError('Missing GR00T processor file: '+filename)
    if format_name == 'Psi0':
        if not any((root/p).is_file() for p in ('dataset_statistics.json', 'stats_psi0.json')):
            raise ValueError('Psi0 requires checkpoint-bound dataset_statistics.json or stats_psi0.json')
    if format_name == 'XiaomiXR1':
        params = json.loads((root/'normalization.json').read_text())
        data = params.get('train_datasets', params)
        if not all(k in data for k in ('mean', 'std', 'q01', 'q99')):
            raise ValueError('XiaomiXR1 needs action mean/std and state q01/q99 from training')
