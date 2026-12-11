"""Copy this adapter and implement the two model-specific sections.

This file is an integration template, not an implemented or evaluated model.
All model libraries and weights must be present in the selected Conda environment
and checkpoint directory; nothing is downloaded by the launcher.
"""
from pathlib import Path


def create_policy(config):
    return MyPolicy(config)


class MyPolicy:
    def __init__(self, config):
        self.checkpoint = Path(config['checkpoint'])  # Explicit local checkpoint selected by the launcher
        self.parameters = config['parameters']
        self.spec = config['model']
        # Import your ML library, construct your model and load this checkpoint.
        # Keep preprocessing and inverse action normalization here.
        raise NotImplementedError('Implement your model/checkpoint loader in MyPolicy.__init__')

    def reset(self, episode):
        self.instruction = episode['instruction']
        # Clear history/action queues and any recurrent model state here.

    def predict(self, observation):
        rgb = observation['rgb']       # uint8 [480,640,3], Isaac policy camera
        state = observation['state']   # physical joint positions, optional gravity
        seed = observation['seed']     # per-call deterministic seed
        # Normalize inputs and run your model using instruction/rgb/state/seed.
        # Return float32 [action_horizon,78], physical (not normalized):
        # columns 0:64 = SONIC motion token, columns 64:78 = Dex3 positions.
        # Handle any incompatible native action representation explicitly.
        raise NotImplementedError('Implement inference and physical action conversion')

    def close(self):
        pass
