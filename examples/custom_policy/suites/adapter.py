"""Implement your real model. This template never returns placeholder actions."""
class Adapter:
    def __init__(self, checkpoint, contract):
        # Load the saved configuration, all model weights and normalization.
        # Keep each method's native preprocessing and sampling parameters.
        raise NotImplementedError("Load your complete real model checkpoint here")

    def reset(self, *, seed, task):
        raise NotImplementedError("Reset real model state and RNG here")

    def predict(self, *, rgb, state, tactile, presence, seed, task):
        # Return physical FP32 [horizon,104] for Wuji or [horizon,78] for gripper.
        # Reorder state by explicit joint names to match YOUR saved training view.
        # Gripper contact-depth66 is already /0.015 normalized.
        # Wuji has its own original TacMap. Never resize one into the other.
        raise NotImplementedError("Return your model prediction, never a dummy action")
