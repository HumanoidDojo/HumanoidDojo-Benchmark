"""XR-1 adapter reusing the checkpoint-aware builder from the H01 runtime."""
import json
from pathlib import Path
import sys
from paths import path, load_path_relocated_module


def create_policy(config):
    return XR1Policy(config)


class XR1Policy:
    def __init__(self, config):
        import numpy as np
        import torch
        xr = path(config, 'xr', '/xr')
        reference = path(config, 'reference', '/reference')
        sys.path[:0] = [str(xr), str(xr/'source'), str(reference/'deployment')]
        source = reference/'deployment/policy_server.py'
        replacements = {'/xr': xr, '/reference': reference, '/checkpoint': Path(config['checkpoint'])}
        if config.get('runtime_paths', {}).get('tokenizer'):
            replacements['/xr/pretrained/paligemma-3b-pt-224'] = config['runtime_paths']['tokenizer']
        accepted = load_path_relocated_module('accepted_xr1_builder', source, replacements)
        self.model, self.report = accepted.build()
        self.model.to('cuda').eval().requires_grad_(False)
        self.batch_size = config['parameters'].get('batch_size', 8)
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 8:
            raise ValueError('batch_size must be an integer in [1, 8]')
        self.horizon = config['model']['action_horizon']
        if self.horizon != 30 or config['model']['state_dim'] != 46:
            raise ValueError('This XR-1 builder requires horizon=30 and state_dim=46')
        features = json.loads((Path(config['checkpoint'])/'data_features.json').read_text())
        stats = features['normalization']
        self.means = {k: np.asarray(v['mean'], dtype=np.float32) for k, v in stats.items()}
        self.stds = {k: np.asarray(v['std'], dtype=np.float32) for k, v in stats.items()}
        for key, dim in (('state', 46), ('action', 78)):
            if self.means[key].shape != (dim,) or self.stds[key].shape != (dim,):
                raise ValueError('Checkpoint normalization dimensions differ: ' + key)
            if not np.isfinite(self.means[key]).all() or not np.isfinite(self.stds[key]).all() or not (self.stds[key] > 0).all():
                raise ValueError('Invalid normalization: ' + key)
        torch.set_num_threads(4)
        self.generator = torch.Generator(device='cuda')
        self.instruction = None

    def reset(self, episode):
        self.instruction = episode['instruction']
        self.model.reset(action_horizon=self.horizon, ensemble=False)

    def predict(self, observation):
        import numpy as np
        import torch
        n = self.batch_size
        rgb, state, seed = (observation[k] for k in ('rgb', 'state', 'seed'))
        inputs = {
            'task': [self.instruction]*n,
            'observation.state': torch.from_numpy(((state-self.means['state'])/self.stds['state'])[None]).repeat(n, 1).to('cuda'),
            'observation.images.image_0': torch.from_numpy(rgb.transpose(2, 0, 1)[None]).repeat(n, 1, 1, 1).to('cuda').float()/255,
        }
        with torch.inference_mode():
            noise = torch.cat([torch.randn(1, self.horizon, 78, device='cuda', generator=self.generator.manual_seed(seed)) for _ in range(n)])
            self.model.reset(action_horizon=self.horizon, ensemble=False)
            queue = self.model.select_action(inputs, action_horizon=self.horizon, noise=noise)
            normalized = torch.stack(list(queue)).transpose(0, 1).float().cpu().numpy()[0]
        return np.asarray(normalized*self.stds['action']+self.means['action'], dtype=np.float32)

    def close(self):
        self.model = None
