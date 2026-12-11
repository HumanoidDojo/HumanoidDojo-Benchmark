"""Native pi0.5 JAX/Orbax loader and exact SONIC inference transforms."""
from pathlib import Path
import os
import shutil
import sys
from common import EpisodePolicy, replace_once
from paths import path, scratch


def create_policy(config):
    return Pi05Policy(config)


class Pi05Policy(EpisodePolicy):
    def __init__(self, config):
        # Explicit private overlay: defer the unused PyTorch backend import and
        # bind the tokenizer locally. The archived model computation is unchanged.
        overlay = scratch(config, 'pi05-source')
        shutil.copytree(path(config, 'source', '/model-source'), overlay)
        root = overlay/'src/openpi'
        replace_once(root/'models/model.py', 'from openpi.models_pytorch import pi0_pytorch\n', '')
        replace_once(root/'models/model.py', '        model = pi0_pytorch.PI0Pytorch(',
                     '        from openpi.models_pytorch import pi0_pytorch\n        model = pi0_pytorch.PI0Pytorch(')
        replace_once(root/'models/tokenizer.py',
                     'path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})',
                     'path = download.maybe_download(os.environ["DOJO_TOKENIZER"])', count=4)
        sys.path[:0] = [str(overlay/'src'), str(overlay/'packages/openpi-client/src')]
        import numpy as np
        import jax
        import jax.numpy as jnp
        from openpi.models.pi0_config import Pi0Config
        from openpi.models import model, tokenizer
        from openpi.policies.policy import Policy
        from openpi.policies.g1_sonic_policy import G1SonicInputs, G1SonicOutputs
        from openpi.shared import normalize
        from openpi import transforms as T
        if {d.platform for d in jax.local_devices()} != {'gpu'}:
            raise RuntimeError('pi05 requires JAX CUDA devices; CPU fallback is disabled')
        self.horizon = config['model']['action_horizon']
        parameters = config['parameters']
        cfg = Pi0Config(pi05=True, action_dim=80, action_horizon=self.horizon,
                        max_token_len=parameters.get('max_token_len', 256))
        checkpoint = Path(config['checkpoint'])
        paths = list((checkpoint/'assets').glob('*/norm_stats.json'))
        asset_id = parameters.get('asset_id')
        if asset_id:
            paths = [p for p in paths if p.parent.name == asset_id]
        if len(paths) != 1:
            raise ValueError('Select a unique checkpoint normalization asset')
        stats = normalize.load(paths[0].parent)
        for key, width in (('state', 43), ('actions', 78)):
            if key not in stats or np.asarray(stats[key].q01).shape != (width,) or np.asarray(stats[key].q99).shape != (width,):
                raise ValueError('pi05 quantile normalization width differs: '+key)
        self.model = cfg.load(model.restore_params(checkpoint/'params', dtype=jnp.bfloat16), remove_extra_params=False)
        self.policy = Policy(self.model, transforms=[
            G1SonicInputs(model_type=cfg.model_type), T.Normalize(stats, use_quantiles=True),
            T.InjectDefaultPrompt(None), T.ResizeImages(224, 224),
            T.TokenizePrompt(tokenizer.PaligemmaTokenizer(cfg.max_token_len), discrete_state_input=True),
            T.PadStatesAndActions(80)],
            output_transforms=[T.Unnormalize(stats, use_quantiles=True), G1SonicOutputs()],
            sample_kwargs={'num_steps': parameters.get('inference_steps', 10)})

    def predict(self, observation):
        import numpy as np
        noise = np.random.default_rng(observation['seed']).standard_normal((self.horizon, 80)).astype(np.float32)
        result = self.policy.infer({'state': observation['state'], 'image': {'ego_view': observation['rgb']},
                                    'prompt': self.instruction}, noise=noise)
        return np.concatenate([result[k] for k in ('motion_token', 'left_hand_joints', 'right_hand_joints')], axis=-1).astype(np.float32)

    def close(self):
        self.policy = self.model = None
