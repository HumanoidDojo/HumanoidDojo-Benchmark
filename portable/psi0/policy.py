"""Synchronous Psi0 diagnostic policy; consumes RGB and named joints only."""
import json
from pathlib import Path
from smoke_export import sha256
from checkpoint_binding import verify_checkpoint, REFERENCE_KIND

HERE = Path(__file__).resolve().parent


def configuration(checkpoint, weights, clip):
    from psi.config.train.finetune_sonic_psi0_config import DynamicLaunchConfig
    stats_name = 'dataset_statistics.json' if (Path(checkpoint)/'reference-binding.json').is_file() else 'stats_psi0.json'
    if not (Path(checkpoint)/stats_name).is_file():
        raise ValueError('Checkpoint-bound training statistics are required')
    raw = json.loads((Path(checkpoint)/'run_config.json').read_text())
    raw['model'].update(model_name_or_path=str(weights), pretrained_action_header_path=str(weights),
                        pooled_text_encoder_path=str(clip), pooled_cache_path=None)
    field = raw['data']['transform']['field']
    field.update(stat_path=str(Path(checkpoint)/stats_name), state_noise_std=0.)
    # Recompute from the checkpoint-bound training statistics, not serialized cached arrays.
    for key in ['action_min', 'action_max', 'state_min', 'state_max']:
        field[key] = None
    raw['data']['transform']['model'].update(img_aug=False, view_aug=False)
    cfg = DynamicLaunchConfig.model_validate(raw)
    if any(getattr(cfg.data.transform.field, key) is None or len(getattr(cfg.data.transform.field, key)) != width
           for key, width in [('action_min', 80), ('action_max', 80), ('state_min', 45), ('state_max', 45)]):
        raise ValueError('Normalization statistics are missing or have wrong dimensions')
    if (cfg.model.action_dim, cfg.model.odim, cfg.model.action_chunk_size) != (80, 45, 30):
        raise ValueError('Unsupported Psi0 model dimensions')
    if cfg.model.rtc or cfg.model.pooled_text_encoder != 'clip' or cfg.model.noise_scheduler != 'flow':
        raise ValueError('Unsupported inference configuration')
    return cfg


class Policy:
    """Returns a full 30x78 action chunk, ordered by contract.json action_names.

    Scheduling the chunk at the admitted simulation/control rate is the runner's job.
    No task success or formal evaluation is implied by a valid action tensor.
    """
    def __init__(self, checkpoint, weights, clip, device='cuda:0', loader_run=None):
        import torch
        from safetensors.torch import load_file
        from weights.manage import manifest, check_group
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer
        from psi.models import psi0
        from torchvision.transforms import v2
        self.checkpoint = Path(checkpoint).resolve(strict=True)
        info = verify_checkpoint(self.checkpoint)
        reference = info['kind'] == REFERENCE_KIND
        step = info['global_step']
        current_source = sha256(HERE/'source-lock.json')
        if info['metadata']['source_lock_sha256'] != current_source:
            # Explicit diagnostic migration; preserve the checkpoint's original identity.
            compat = json.loads((HERE/'inference-source-compatibility.json').read_text())
            if (compat['kind'] != 'explicit-source-compatibility-for-inference-only'
                or compat['previous_source_lock_sha256'] != info['metadata']['source_lock_sha256']
                or compat['current_source_lock_sha256'] != current_source
                or compat['changed_files'] != ['benchmark/sources/training/apartment_v3_7models_20261130/common.py']):
                raise ValueError('Checkpoint source compatibility differs')
        frozen, identity = manifest()
        if identity != info['metadata']['foundation_manifest_sha256']:
            raise ValueError('Checkpoint foundation identity differs')
        for group in frozen['groups']:
            check_group(weights if group['id'] == 'foundation' else clip, group)
        self.contract = info['contract'] if reference else json.loads((self.checkpoint/'contract.json').read_text())
        if not reference and self.contract != json.loads((HERE/'contract.json').read_text()):
            raise ValueError('Checkpoint input/action contract differs')
        self.cfg = configuration(self.checkpoint, weights, clip)
        self.device = torch.device(device)
        if self.device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('Real Psi0 inference requires an explicitly selected CUDA device')
        # The archived loader uses this constant for BOTH config and processor.
        # Bind it to an already verified directory; offline launcher has no network/cache.
        psi0.QWEN3VL_VARIANT = str(Path(weights).resolve(strict=True))
        run = Path(loader_run) if loader_run is not None else self.checkpoint.parent.parent
        if (run/f'checkpoints/ckpt_{step}').resolve(strict=True) != self.checkpoint:
            raise ValueError('Loader must resolve to the explicit checkpoint input')
        self.model = psi0.Psi0Model.from_pretrained(run, step, self.cfg, device=self.device)
        # Also verify strict full-model loading, without silently ignoring namespaces.
        saved = load_file(str(self.checkpoint/'model.safetensors'))
        if reference:
            # Accelerate omitted the tied alias. Restore exactly the alias used by
            # archived Psi0Model.from_pretrained, with no other missing keys allowed.
            alias = 'vlm_model.lm_head.weight'
            target = 'vlm_model.model.language_model.embed_tokens.weight'
            if alias in saved or target not in saved:
                raise ValueError('Unexpected historical tied-weight layout')
            saved[alias] = saved[target]
        self.model.load_state_dict(saved, strict=True)
        del saved
        self.model.to(self.device).eval().requires_grad_(False)
        self.tokenizer = CLIPTokenizer.from_pretrained(str(clip), local_files_only=True)
        self.text_encoder = CLIPTextModelWithProjection.from_pretrained(
            str(clip), torch_dtype=torch.bfloat16, local_files_only=True).to(self.device).eval().requires_grad_(False)
        self.image_transform = v2.Compose([self.cfg.data.transform.model.resize(), self.cfg.data.transform.model.center_crop()])
        self.field = self.cfg.data.transform.field
        self.reset(seed=292285)

    def reset(self, *, seed):
        import torch
        if not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError('Expected explicit uint32 inference seed')
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.seed = seed
        self.calls = 0
        self.pooled = {}

    def predict(self, *, rgb, joint_positions, instruction):
        import numpy as np
        import torch
        from PIL import Image
        names = self.contract['state_names']
        if set(joint_positions) != set(names):
            raise ValueError('Expected exactly the 43 contract joint names')
        state = np.asarray([joint_positions[n] for n in names], dtype=np.float32)
        if state.shape != (43,) or not np.isfinite(state).all():
            raise ValueError('Expected finite 43D named joint positions')
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
            raise ValueError('Expected uint8 HxWx3 RGB')
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError('Expected a nonempty task instruction')
        text = instruction.lower()
        state = self.field.normalize_state_func(np.pad(state, (0, 2)))
        if not np.isfinite(state).all():
            raise ValueError('Nonfinite normalized state')
        image = self.image_transform(Image.fromarray(rgb))
        with torch.inference_mode():
            if text not in self.pooled:
                tokens = self.tokenizer([text], padding=True, truncation=True,
                                        max_length=self.tokenizer.model_max_length, return_tensors='pt').to(self.device)
                self.pooled[text] = self.text_encoder(**tokens).text_embeds
            normalized = self.model.predict_action(
                observations=[[image]], states=torch.from_numpy(state[None, None]).to(self.device),
                instructions=[text], num_inference_steps=8, traj2ds=None,
                pooled_projections=self.pooled[text])[0].float().cpu().numpy()
        if normalized.shape != (30, 80) or not np.isfinite(normalized).all():
            raise ValueError('Invalid policy action output')
        actions = np.asarray(self.field.denormalize(normalized), dtype=np.float32)[:, :78]
        if not np.isfinite(actions).all():
            raise ValueError('Nonfinite decoded actions')
        self.calls += 1
        return actions
