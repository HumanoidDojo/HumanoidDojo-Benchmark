"""Create a 72-state/104-action Xiaomi XR1 initialization (not a resumable run).

upstream60: new input/output interface weights use upstream's N(0,.02) init.
sonic80: copy only the 64 latent action coordinates and 29 named body-state
coordinates. Reset all hand/gravity channels; never copy old hand7 by position.
SONIC transfer requires the same latent encoder and normalization convention.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

INPUT = "action_projector.layers.0.weight"
OUTPUT = "action_output_layer.layers.2.weight"
CHOICE = "action_projector_choice.1.layers.0.weight"
STATES = ("state_projector.layers.0.weight", "state_projector_choice.layers.0.weight")


def adapt(state, source_layout, seed=42, n_choices=5):
    if source_layout not in ("upstream60", "sonic80"):
        raise ValueError("source_layout must explicitly name upstream60 or sonic80")

    def key(suffix):
        matches = [name for name in ("model." + suffix, suffix) if name in state]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one key for {suffix}, found {matches}")
        return matches[0]

    names = {suffix: key(suffix) for suffix in (INPUT, OUTPUT, CHOICE, *STATES)}
    old_action = 60 if source_layout == "upstream60" else 80
    checks = {INPUT: (1, old_action), OUTPUT: (0, old_action),
              CHOICE: (0, n_choices * old_action), **{s: (1, 60) for s in STATES}}
    for suffix, (axis, size) in checks.items():
        value = state[names[suffix]]
        if value.ndim != 2 or value.shape[axis] != size or not value.is_floating_point():
            raise ValueError(f"Invalid {source_layout} tensor {names[suffix]}: {value.shape}")
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def init(tensor, shape):
        if source_layout == "sonic80":
            return tensor.new_zeros(shape)
        return torch.randn(shape, generator=generator, dtype=torch.float32).mul_(0.02).to(tensor.dtype)

    out = dict(state)
    ki, ko, kc = (names[s] for s in (INPUT, OUTPUT, CHOICE))
    out[ki] = init(state[ki], (state[ki].shape[0], 104))
    out[ko] = init(state[ko], (104, state[ko].shape[1]))
    choices = init(state[kc], (n_choices, 104, state[kc].shape[1]))
    if source_layout == "sonic80":
        out[ki][:, :64] = state[ki][:, :64]
        out[ko][:64] = state[ko][:64]
        choices[:, :64] = state[kc].reshape(n_choices, old_action, -1)[:, :64]
    out[kc] = choices.reshape(n_choices * 104, -1)
    for suffix in STATES:
        name = names[suffix]
        out[name] = init(state[name], (state[name].shape[0], 72))
        if source_layout == "sonic80":
            out[name][:, :22] = state[name][:, :22]
            out[name][:, 22:29] = state[name][:, 29:36]  # right arm moves before the hands
    report = dict(source_layout=source_layout, state_dim=72, action_dim=104,
                  n_choices=n_choices, seed=seed, resume_state_saved=False,
                  changed={name: {"before": list(state[name].shape), "after": list(out[name].shape)}
                           for name in names.values()})
    return out, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-layout", required=True, choices=["upstream60", "sonic80"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    target = Path(args.output)
    if target.exists():
        raise FileExistsError(target)
    ckpt = torch.load(args.input, map_location="cpu", mmap=True, weights_only=True)
    if "module" not in ckpt:
        raise ValueError("Expected XR1 checkpoint with a module state dict")
    state, report = adapt(ckpt["module"], args.source_layout, args.seed)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Optimizer shards, parameter shapes and training step are invalid after migration.
    torch.save({"module": state}, target)
    target.with_suffix(target.suffix + ".adaptation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
