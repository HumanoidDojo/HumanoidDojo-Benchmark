"""FastWAM SONIC78 adapter; distinct module name leaves fastwam free for the native package."""
import hashlib
from pathlib import Path
import sys
from common import EpisodePolicy, resource

PROMPT_TEMPLATE = "A video recorded from a robot's point of view executing the following instruction: {task}"
ACTION_LAYOUT = [('motion_token', 64), ('left_hand_joints', 7), ('right_hand_joints', 7)]
# observation.state stores measured joints index-first, but teleop hand action
# targets already use DDS thumb-first order. These are different contracts.
STATE_HAND_ORDER = ['index_0', 'index_1', 'middle_0', 'middle_1', 'thumb_0', 'thumb_1', 'thumb_2']
CONTROL_HAND_ORDER = ['thumb_0', 'thumb_1', 'thumb_2', 'index_0', 'index_1', 'middle_0', 'middle_1']


def upsample_actions(actions, factor=5):
    """Native linear interpolation; hold the last keyframe at the right edge."""
    import numpy as np
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 78 or not len(actions) or not np.isfinite(actions).all():
        raise ValueError('FastWAM requires finite [T,78] physical actions')
    if type(factor) is not int or factor < 1:
        raise ValueError('FastWAM upsample factor must be a positive integer')
    source = np.arange(len(actions), dtype=np.float64)
    target = np.clip(np.arange(len(actions)*factor, dtype=np.float64)/factor, 0, len(actions)-1)
    return np.stack([np.interp(target, source, actions[:, col]) for col in range(78)], axis=-1).astype(np.float32)


def canonical_actions(actions, hand_order):
    """Convert an explicitly declared action order to the thumb-first DDS order."""
    import numpy as np
    if len(hand_order) != 7 or set(hand_order) != set(CONTROL_HAND_ORDER):
        raise ValueError('FastWAM hand_order must name the seven unique Dex3 joints')
    columns = list(range(64))
    for base in (64, 71):
        columns += [base+hand_order.index(name) for name in CONTROL_HAND_ORDER]
    return np.asarray(actions, dtype=np.float32)[:, columns]


def load_cached_context(directory, prompt, length, width):
    import torch
    key = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
    matches = sorted(Path(directory).glob(f'{key}.t5_len{length}.*.pt'))
    if len(matches) != 1:
        raise ValueError(f'Expected one T5 cache entry for this exact task prompt: {key}.t5_len{length}.*.pt; found {len(matches)}')
    payload = torch.load(matches[0], map_location='cpu', weights_only=True)
    context, mask = payload['context'], payload['mask'].bool()
    if tuple(context.shape) != (length, width) or tuple(mask.shape) != (length,) or not context.is_floating_point() or not torch.isfinite(context).all():
        raise ValueError('FastWAM T5 cache tensor dimensions or values differ')
    valid = int(mask.sum())
    if valid < 1 or not torch.equal(mask, torch.arange(length) < valid):
        raise ValueError('FastWAM T5 mask must describe a nonempty prefix')
    # Match the native serving path: zero raw cached padding and attend to the
    # entire padded sequence. Do not feed the training mask through unchanged.
    context = context.clone().unsqueeze(0)
    context[:, valid:] = 0
    return context, torch.ones(1, length, dtype=torch.bool)


def create_policy(config):
    return FastWAMPolicy(config)


class FastWAMPolicy(EpisodePolicy):
    def __init__(self, config):
        import numpy as np
        import torch
        sys.path[:0] = ['/model-source/src', '/model-source']
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from fastwam.utils.config_resolvers import register_default_resolvers
        from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        from checkpoint_layout import fastwam_checkpoint_file
        if not torch.cuda.is_available():
            raise RuntimeError('FastWAM inference requires CUDA; CPU fallback is disabled')
        parameters, spec = config['parameters'], config['model']
        if (spec['action_rate_hz'], spec['action_horizon'], spec['state_dim']) != (50, 160, 43):
            raise ValueError('FastWAM SONIC preset requires 50 Hz / 160 outputs / 43 raw joints')
        self.hand_order = parameters.get('hand_order', CONTROL_HAND_ORDER)
        canonical_actions(np.zeros((1, 78)), self.hand_order)
        checkpoint = Path(config['checkpoint'])
        wan = resource(config, 'wan')
        if not (wan/'Wan2.2_VAE.pth').is_file():
            raise ValueError('FastWAM --resource wan must contain Wan2.2_VAE.pth')
        self.text_cache = resource(config, 'text_cache')
        if not self.text_cache.is_dir():
            raise ValueError('FastWAM text_cache resource must be a directory')
        register_default_resolvers()
        cfg = OmegaConf.load(checkpoint/'config.yaml')
        if cfg.model._target_ != 'fastwam.runtime.create_fastwam':
            raise ValueError('This adapter supports native SONIC FastWAM, not HEFT/SMPL/joint/IDM variants')
        self.native_horizon = int(cfg.data.train.num_frames)-1
        if self.native_horizon != 32 or int(cfg.data.train.global_sample_stride) != 5:
            raise ValueError('FastWAM checkpoint must use 32 native actions with training stride 5')
        processor_cfg = cfg.data.train.processor
        if processor_cfg._target_ != 'fastwam.datasets.lerobot.processors.fastwam_processor.FastWAMProcessor':
            raise ValueError('Unexpected FastWAM processor class')
        layout = [(str(m.key), int(m.shape), int(m.raw_shape)) for m in processor_cfg.shape_meta.action]
        if layout != [(key, width, width) for key, width in ACTION_LAYOUT]:
            raise ValueError('FastWAM checkpoint must predict SONIC64 plus both 7D hands')
        states = processor_cfg.shape_meta.state
        if len(states) != 1 or states[0].key != 'default' or int(states[0].raw_shape) != 43 or int(states[0].shape) != 43:
            raise ValueError('FastWAM requires one 43D state stream')
        if processor_cfg.action_state_transforms is not None or processor_cfg.delta_action_dim_mask is not None:
            raise ValueError('FastWAM SONIC adapter requires absolute actions without state/action transforms')
        self.processor = instantiate(processor_cfg).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(checkpoint/'dataset_stats.json')))
        for group, fields in [('state', [('default', 43)]), ('action', ACTION_LAYOUT)]:
            for key, width in fields:
                normalizer = self.processor.normalizer.normalizers[group][key]
                shape = tuple(normalizer.scale.shape)
                allowed = [(width,)] + ([(32, width)] if group == 'action' else [])
                if shape not in allowed or not torch.isfinite(normalizer.scale).all() or not (normalizer.scale > 0).all() or not torch.isfinite(normalizer.offset).all():
                    raise ValueError('Invalid FastWAM checkpoint normalization: '+group+'.'+key)
        video_size = [int(v) for v in cfg.data.train.video_size]
        if len(video_size) != 2 or any(v <= 0 or v % 16 for v in video_size):
            raise ValueError('FastWAM video_size must be positive multiples of 16')
        self.video_size = (video_size[1], video_size[0])
        self.context_len = int(cfg.model.tokenizer_max_len)
        self.context_width = int(cfg.model.video_dit_config.text_dim)
        self.steps = parameters.get('inference_steps', 10)
        if type(self.steps) is not int or not 1 <= self.steps <= 100:
            raise ValueError('FastWAM inference_steps must be in [1,100]')
        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        model_cfg.update(model_id=str(wan), tokenizer_model_id=str(wan), redirect_common_files=False,
                         load_text_encoder=False, skip_dit_load_from_pretrain=True,
                         action_dit_pretrained_path=None, mot_checkpoint_mixed_attn=False)
        self.model = instantiate(model_cfg, model_dtype=torch.bfloat16, device='cuda:0')
        if self.model.proprio_encoder is None:
            raise ValueError('FastWAM checkpoint requires a trained proprio encoder')
        weights = torch.load(fastwam_checkpoint_file(checkpoint, parameters), map_location='cpu',
                             weights_only=True, mmap=True)
        # Native load_checkpoint uses strict=False and may keep random weights.
        # Require the full trained MoT and proprio encoder for this adapter.
        if not isinstance(weights.get('mot'), dict) or not isinstance(weights.get('proprio_encoder'), dict):
            raise ValueError('FastWAM requires complete mot and proprio_encoder state dictionaries')
        self.model.mot.load_state_dict(weights['mot'], strict=True)
        self.model.proprio_encoder.load_state_dict(weights['proprio_encoder'], strict=True)
        del weights
        self.model.eval().requires_grad_(False)
        if self.model.action_expert.action_dim != 78 or self.model.proprio_dim != 43:
            raise ValueError('FastWAM model input/output dimensions differ from its processor')
        self.embeddings = {}

    def reset(self, episode):
        super().reset(episode)
        prompt = PROMPT_TEMPLATE.format(task=self.instruction)
        if prompt not in self.embeddings:
            context, mask = load_cached_context(self.text_cache, prompt, self.context_len, self.context_width)
            self.embeddings[prompt] = (context.to(device=self.model.device, dtype=self.model.torch_dtype),
                                       mask.to(self.model.device))
        self.context, self.context_mask = self.embeddings[prompt]

    def predict(self, observation):
        import numpy as np
        import torch
        from PIL import Image
        resized = np.array(Image.fromarray(observation['rgb']).resize(self.video_size, Image.Resampling.BILINEAR))
        image = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to(device=self.model.device, dtype=self.model.torch_dtype)
        image = image*(2./255.)-1.
        batch = {'state': {'default': torch.as_tensor(observation['state'], dtype=torch.float32).unsqueeze(0)}}
        state = self.processor.normalizer.forward(self.processor.action_state_transform(batch))['state']['default']
        with torch.inference_mode():
            normalized = self.model.infer_action(prompt=None, input_image=image, action_horizon=32, proprio=state,
                         context=self.context, context_mask=self.context_mask, num_inference_steps=self.steps,
                         text_cfg_scale=1., negative_prompt='', sigma_shift=None, seed=observation['seed'],
                         rand_device='cpu', tiled=False)['action'].float().cpu()
        if normalized.ndim == 3 and normalized.shape[0] == 1:
            normalized = normalized[0]
        if tuple(normalized.shape) != (32, 78) or not torch.isfinite(normalized).all():
            raise ValueError('FastWAM returned invalid normalized action tensor')
        pieces = []; offset = 0
        for key, width in ACTION_LAYOUT:
            pieces.append(self.processor.normalizer.normalizers['action'][key].backward(normalized[:, offset:offset+width]).numpy())
            offset += width
        physical = np.concatenate(pieces, axis=-1)
        return canonical_actions(upsample_actions(physical), self.hand_order)

    def close(self):
        self.embeddings = {}
        self.context = self.context_mask = self.model = None
