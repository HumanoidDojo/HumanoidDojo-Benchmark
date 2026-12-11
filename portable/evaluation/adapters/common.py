"""Shared offline adapter lifecycle; no ML imports in the host launcher."""
import random
from pathlib import Path


def seed_torch(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resource(config, name):
    if name not in config['model'].get('resources', {}):
        raise ValueError('Missing --resource '+name+'=/absolute/path')
    paths = config.get('runtime_paths', {})
    return Path(paths['resources'][name]) if paths else Path('/resources')/name


class EpisodePolicy:
    def reset(self, episode):
        self.instruction = episode['instruction']

    def close(self):
        self.model = None


def replace_once(path, old, new, count=1):
    text = path.read_text()
    if text.count(old) != count:
        raise ValueError('Source overlay context differs: '+str(path))
    path.write_text(text.replace(old, new))
