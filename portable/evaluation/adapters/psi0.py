"""Psi0 native strict loader, checkpoint-bound bounds normalization and CLIP."""
import json
from pathlib import Path
import sys
from common import EpisodePolicy, resource, seed_torch
from paths import path, scratch


def create_policy(config):
    return Psi0Policy(config)


class Psi0Policy(EpisodePolicy):
    def __init__(self, config):
        sys.path.insert(0, str(path(config, 'source', '/model-source')/'src'))
        import numpy as np
        import torch
        from psi.config.train.finetune_sonic_psi0_config import DynamicLaunchConfig
        from psi.utils import apply_legacy_model_config_defaults
        import psi.models.psi0 as native
        from torchvision.transforms import v2
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer
        from safetensors.torch import load_file
        checkpoint = Path(config['checkpoint'])
        qwen, clip = resource(config, 'qwen'), resource(config, 'clip')
        raw = apply_legacy_model_config_defaults(json.loads((checkpoint/'run_config.json').read_text()))
        raw['model'].update(model_name_or_path=str(qwen), pretrained_action_header_path=str(qwen),
                            pooled_text_encoder_path=str(clip), pooled_cache_path=None)
        stats = next((checkpoint/p for p in ('dataset_statistics.json', 'stats_psi0.json') if (checkpoint/p).is_file()), None)
        field = raw['data']['transform']['field']
        field.update(stat_path=str(stats), state_noise_std=0.)
        for key in ('action_min', 'action_max', 'state_min', 'state_max'):
            field[key] = None
        raw['data']['transform']['model'].update(img_aug=False, view_aug=False)
        cfg = DynamicLaunchConfig.model_validate(raw)
        if (cfg.model.action_dim, cfg.model.odim, cfg.model.action_chunk_size) != (80, 45, 30):
            raise ValueError('Psi0 requires the SONIC 80D/45D/30-step checkpoint')
        if cfg.model.rtc or cfg.model.noise_scheduler != 'flow' or cfg.model.pooled_text_encoder != 'clip':
            raise ValueError('Unsupported Psi0 RTC/scheduler/text encoder configuration')
        self.field = cfg.data.transform.field
        if not self.field.normalize_state or self.field.action_norm_type != 'bounds':
            raise ValueError('Psi0 needs the saved bounds/state normalization')
        for key, width in [('action_min', 80), ('action_max', 80), ('state_min', 45), ('state_max', 45)]:
            value = np.asarray(getattr(self.field, key))
            if value.shape != (width,) or not np.isfinite(value).all():
                raise ValueError('Invalid Psi0 checkpoint statistics: '+key)
        # Let the native loader find this explicitly selected checkpoint, even
        # when the supplied directory is an exported ckpt without its old parent.
        run = scratch(config, 'psi0-loader'); (run/'checkpoints').mkdir(parents=True)
        (run/'checkpoints/ckpt_0').symlink_to(checkpoint, target_is_directory=True)
        native.QWEN3VL_VARIANT = str(qwen)
        self.model = native.Psi0Model.from_pretrained(run, 0, cfg, device='cuda:0')
        saved = load_file(str(checkpoint/'model.safetensors'))
        alias = 'vlm_model.lm_head.weight'
        target = 'vlm_model.model.language_model.embed_tokens.weight'
        if alias not in saved:
            saved[alias] = saved[target]
        elif not torch.equal(saved[alias], saved[target]):
            raise ValueError('Psi0 checkpoint tied language weights disagree')
        self.model.load_state_dict(saved, strict=True)
        del saved
        self.model.to('cuda:0').eval().requires_grad_(False)
        self.tokenizer = CLIPTokenizer.from_pretrained(str(clip), local_files_only=True)
        self.text_encoder = CLIPTextModelWithProjection.from_pretrained(str(clip), torch_dtype=torch.bfloat16,
                            local_files_only=True).to('cuda:0').eval().requires_grad_(False)
        if self.text_encoder.config.projection_dim != cfg.model.pooled_projection_dim:
            raise ValueError('CLIP projection dimension differs from the Psi0 checkpoint')
        transform = cfg.data.transform.model
        self.images = v2.Compose([transform.resize(), transform.center_crop()])
        self.steps = config['parameters'].get('inference_steps', 8)
        self.pooled = {}

    def predict(self, observation):
        import numpy as np
        import torch
        from PIL import Image
        seed_torch(observation['seed'])
        prompt = self.instruction.lower()
        state = self.field.normalize_state_func(np.pad(observation['state'], (0, 2)))
        with torch.inference_mode():
            if prompt not in self.pooled:
                tokens = self.tokenizer([prompt], padding=True, truncation=True,
                        max_length=self.tokenizer.model_max_length, return_tensors='pt').to('cuda:0')
                self.pooled[prompt] = self.text_encoder(**tokens).text_embeds
            actions = self.model.predict_action(observations=[[self.images(Image.fromarray(observation['rgb']))]],
                       states=torch.from_numpy(state[None, None]).to('cuda:0'), instructions=[prompt],
                       num_inference_steps=self.steps, traj2ds=None, pooled_projections=self.pooled[prompt])
            physical = self.field.denormalize(actions[0].float().cpu().numpy())
        return np.asarray(physical, dtype=np.float32)[:, :78]

    def close(self):
        self.text_encoder = self.model = None
