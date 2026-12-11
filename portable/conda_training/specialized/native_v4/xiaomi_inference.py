"""Strict native Xiaomi export loading and complete physical action prediction.

The original OLD model, processor, image resize, quantile normalization and
generate implementation are used. Saved dimensions and actual completed step
are checked separately: an early-stop artifact never becomes a 40000-step model.
This adapter adds path/export-layout support; it does not adapt missing weights.
"""
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_contract(checkpoint):
    """Admit the actual completed native run, independently of its scheduler."""
    checkpoint = Path(checkpoint).resolve(strict=True)
    native = checkpoint.parent
    spec = json.loads((checkpoint/'model_config.json').read_text())
    integrity = json.loads((checkpoint/'integrity.json').read_text())
    result = json.loads((native/'result.json').read_text())
    if spec['model'] != 'XiaomiXR1' or type(spec['tactile']) is not bool:
        raise ValueError('A saved native Xiaomi embodiment and tactile mode are required')
    if (spec['horizon'], spec['fps'], spec['steps']) != (30, 30, 40000):
        raise ValueError('Original native horizon/frequency/scheduler contract differs')
    if (spec['state'], spec['action']) not in ((72, 104), (46, 78)):
        raise ValueError('Unsupported complete native embodiment; no truncation or padding is provided')
    if (result.get('passed') is not True or type(integrity['step']) is not int
            or type(result['step']) is not int or result['step'] != integrity['step']
            or not 1 <= integrity['step'] <= spec['steps']):
        raise ValueError('Actual native completed-step receipts differ')
    return checkpoint, native, spec, integrity


def original_tactile_extension(registry, spec):
    """Register the retained embodiment-specific class, without editing it."""
    variant = 'five-finger' if spec['state'] == 72 else 'gripper'
    reference = HERE/'source/dex_job/reference'/variant
    extension = reference/'xiaomi/tactile_extension.py'
    dependencies = {
        'tactile_token_encoder': reference/'common/tactile_token_encoder.py',
        'bench2dex_fusion': reference/'common/bench2dex_fusion.py',
    }
    if variant == 'gripper':
        dependencies['gripper_layout'] = reference/'xiaomi/gripper_layout.py'
    for name, expected in dependencies.items():
        if name in sys.modules:
            actual = Path(inspect.getfile(sys.modules[name])).resolve(strict=True)
            if _sha(actual) != _sha(expected):
                raise ValueError('Another tactile embodiment is already imported; use a new policy process: '+name)
    cls = registry.get('TactileXR1')
    if cls is None:
        name = '_dojo_original_xiaomi_tactile_'+variant.replace('-', '_')
        module_spec = importlib.util.spec_from_file_location(name, extension)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        previous = list(sys.path)
        sys.path.insert(0, str(extension.parent))
        try:
            module_spec.loader.exec_module(module)
        finally:
            sys.path[:] = previous
        cls = registry.get('TactileXR1')
    if cls is None or _sha(Path(inspect.getfile(cls))) != _sha(extension):
        raise ValueError('Imported Xiaomi tactile class is not the original saved embodiment')
    identities = {'tactile_extension.py': _sha(extension)}
    for name, expected in dependencies.items():
        actual = Path(inspect.getfile(sys.modules[name])).resolve(strict=True)
        if _sha(actual) != _sha(expected):
            raise ValueError('Imported original tactile dependency differs: '+name)
        identities[name+'.py'] = _sha(actual)
    return identities


def tactile_observation(spec, tactile, enabled, frame_index):
    import numpy as np
    if not spec['tactile']:
        if tactile is not None:
            raise ValueError('This native no-tactile model does not consume tactile observations')
        return None
    shape = (2, 1, 24, 32) if spec['state'] == 72 else (2, 1, 3, 11)
    value = np.asarray(tactile)
    if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError('Use the complete original float32 tactile map: '+repr(shape))
    if np.any(value < 0) or np.any(value > 1):
        raise ValueError('Original normalized tactile values must be in [0,1]; no clipping is applied')
    if type(enabled) is not bool or type(frame_index) is not int or frame_index < 0:
        raise ValueError('The original Xiaomi extension uses one boolean presence switch and a current nonnegative frame index')
    return value


def load_native(checkpoint, device='cuda:0'):
    import numpy as np
    import torch
    import yaml
    from mibot.models import MIMODEL
    from mibot.models.VLA.XR1 import xr1
    from transformers import AutoProcessor
    from transformers.modeling_utils import no_init_weights

    checkpoint, native, spec, integrity = read_contract(checkpoint)
    cfg = yaml.safe_load((native/'effective_config.yaml').read_text())['model']['params']['model']
    model_type = 'TactileXR1' if spec['tactile'] else 'xr1'
    if (cfg['type'], cfg['state_dim'], cfg['action_dim'], cfg['action_length']) != (model_type, spec['state'], spec['action'], 30):
        raise ValueError('Saved architecture differs from saved native dimensions')
    extension_sources = original_tactile_extension(MIMODEL, spec) if spec['tactile'] else {}
    with no_init_weights():
        model = MIMODEL.build(cfg).to(torch.bfloat16)
    core = Path(inspect.getfile(xr1)).resolve(strict=True)
    pinned = HERE/'source/dependencies/xiaomi/mibot/models/VLA/XR1.py'
    if _sha(core) != _sha(pinned):
        raise ValueError('Imported Xiaomi core is not the restored original OLD version')
    saved = torch.load(checkpoint/'model_states.pt', map_location='cpu', mmap=True, weights_only=True)['module']
    if not saved or not all(key.startswith('model.') for key in saved):
        raise ValueError('A complete native model. state dictionary is required')
    weights = {key.removeprefix('model.'): value for key, value in saved.items()}
    target = model.state_dict()
    if set(weights) != set(target) or len(weights) != integrity['tensors']:
        raise ValueError('Complete native model keys differ; no missing or extra key is allowed')
    for name, value in weights.items():
        if value.shape != target[name].shape or value.dtype != target[name].dtype:
            raise ValueError('Saved native tensor shape or dtype differs: '+name)
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite saved native tensor: '+name)
    model.load_state_dict(weights, strict=True)
    if not all(torch.equal(value, model.state_dict()[name]) for name, value in weights.items()):
        raise ValueError('Native tensor values were not restored exactly')
    receipt = dict(all_expected_keys_loaded=True, strict=True, tensors=len(weights),
        parameter_elements=sum(value.numel() for value in weights.values()),
        saved_values_dtypes_exact=True, missing_keys=[], unexpected_keys=[],
        projection_expansion=False, foundation_weights_not_used=True,
        original_core_sha256=_sha(core), original_core_path=str(core),
        actual_completed_updates=integrity['step'], scheduler_steps=spec['steps'],
        state_dim=spec['state'], physical_action_dim=spec['action'], horizon=30,
        tactile=spec['tactile'], original_tactile_sources=extension_sources,
        tactile_encoder_tensors=sum(name.startswith('tactile_encoder.') for name in weights),
        tactile_fusion_tensors=sum(name.startswith('tactile_fusion.') for name in weights),
        precision='Original OLD constructor and deploy load_model global BF16; original auto_cast forward',
        optimizer_updates=0)
    del saved, weights, target
    model.eval().requires_grad_(False).to(device)
    processor = AutoProcessor.from_pretrained('Qwen/Qwen3-VL-4B-Instruct', local_files_only=True)
    processor.tokenizer.padding_side = 'right'
    statistics = json.loads((checkpoint/'normalization.json').read_text())
    mean = torch.tensor(statistics['mean'], device=device)
    std = torch.tensor(statistics['std'], device=device)
    q01 = np.asarray(statistics['q01'], np.float32)
    q99 = np.asarray(statistics['q99'], np.float32)
    if mean.shape != (30, spec['action']) or std.shape != mean.shape or q01.shape != (spec['state'],) or q99.shape != q01.shape:
        raise ValueError('Saved complete native normalization dimensions differ')
    return dict(model=model, processor=processor, spec=spec, receipt=receipt,
                mean=mean, std=std, q01=q01, q99=q99, device=device)


def predict_raw(policy, *, state, rgb, prompt, tactile=None, tactile_enabled=True, frame_index=0):
    """Use one actual observation; no demonstrated future action is accepted."""
    import numpy as np
    import torch
    from PIL import Image
    from mibot.data.datasets.json_dataset import JsonDataset
    from mibot.utils.io import resize_image, normalize_quantile, denormalize_action
    from scripts.data.locomanilab_sonic_to_xr1_json import PROMPT_TEMPLATE

    spec = policy['spec']
    touch = tactile_observation(spec, tactile, tactile_enabled, frame_index)
    state = np.asarray(state)
    rgb = np.asarray(rgb)
    if state.shape != (spec['state'],) or state.dtype != np.float32 or not np.isfinite(state).all():
        raise ValueError('An actual full native float32 state is required')
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or not isinstance(prompt, str) or not prompt:
        raise ValueError('An actual native RGB observation and task prompt are required')
    image = resize_image(Image.fromarray(rgb), factor=32, max_pixels=160000)
    messages = JsonDataset._messages([
        {'from':'human', 'value':PROMPT_TEMPLATE.format(task=prompt)+' /no_cot'},
        {'from':'gpt', 'value':'<cot></cot>'}], [image])
    inputs = policy['processor'].apply_chat_template([messages], tokenize=True, return_dict=True,
        return_tensors='pt', padding=True, images_kwargs={'do_resize':False})
    batch = {key:value.to(policy['device']) if torch.is_tensor(value) else value for key, value in dict(inputs).items()}
    normalized = normalize_quantile(state[None], policy['q01'][None], policy['q99'][None])
    batch.update(state=torch.from_numpy(normalized)[None].to(policy['device']),
        action=torch.zeros((1, 30, spec['action']), device=policy['device'], dtype=torch.bfloat16),
        action_mask=torch.ones((1, 30, spec['action']), device=policy['device'], dtype=torch.bfloat16),
        prefix_length=0)
    if touch is not None:
        batch.update(tactile=torch.from_numpy(touch[None].copy()).to(policy['device']),
            tactile_enabled=torch.tensor([tactile_enabled], dtype=torch.bool, device=policy['device']),
            tactile_frame_index=torch.tensor([frame_index], device=policy['device']))
    with torch.inference_mode():
        generated = policy['model'].generate(batch)
        action = denormalize_action(generated, policy['mean'], policy['std'])[0].float().cpu().numpy()
    if action.shape != (30, spec['action']) or not np.isfinite(action).all():
        raise ValueError('Native complete physical action output is invalid')
    return action
