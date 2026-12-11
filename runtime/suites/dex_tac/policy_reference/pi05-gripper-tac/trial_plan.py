"""Persist UTC-derived trial seeds before any stochastic inference starts."""
import hashlib
import random
import time
from datetime import datetime, timezone


def make_plan(model, task, trials=20, seed=None, episode=None):
    clock_ns = time.time_ns()
    base = clock_ns if seed is None else seed
    rows = []
    for index in range(trials):
        value = int.from_bytes(hashlib.sha256(
            f'{base}:{model}:{task}:{index}'.encode()).digest()[:8], 'big') & ((1 << 63)-1)
        reset = random.Random(value).randrange(50) if episode is None else (episode+index) % 50
        rows.append(dict(trial=index+1, seed=value, training_episode=reset))
    return dict(model=model, task=task, seed_source='UTC Unix nanoseconds' if seed is None else 'explicit base seed',
        base_seed=base, generated_at_utc=datetime.now(timezone.utc).isoformat(),
        reset_selection='uniform training resets 0..49' if episode is None else 'sequential training resets', trials=rows)


def validate_plan(plan, model, task):
    if plan['model'] != model or plan['task'] != task or not plan['trials']:
        raise ValueError('Trial plan model/task mismatch or empty plan')
    seeds = []
    numbers = []
    for row in plan['trials']:
        if not (isinstance(row['seed'], int) and 0 <= row['seed'] < 2**63 and
                isinstance(row['training_episode'], int) and 0 <= row['training_episode'] < 50 and
                isinstance(row['trial'], int) and row['trial'] > 0):
            raise ValueError('Invalid trial seed/reset/index')
        seeds.append(row['seed']); numbers.append(row['trial'])
    if len(set(seeds)) != len(seeds) or len(set(numbers)) != len(numbers):
        raise ValueError('Duplicate seed or trial index')
    return plan


def seed_generators(seed, torch=None):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed % 2**32)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
