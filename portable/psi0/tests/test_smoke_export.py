"""CPU integration test with real Torch optimizer and safetensors, not a Psi0 GPU test."""
import json
from pathlib import Path
import sys
import tempfile
import torch
from safetensors.torch import load_file
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smoke_export import checkpoint_policy, export_state, verify_export


def run():
    checks = []
    def rejects(label, function, error):
        try:
            function()
        except error:
            checks.append(label)
        else:
            raise AssertionError(label)
    torch.manual_seed(17)
    model = torch.nn.ModuleDict({'vlm_model': torch.nn.Linear(4, 4), 'action_header': torch.nn.Linear(4, 2)})
    model['vlm_model'].requires_grad_(False)
    optimizer = torch.optim.AdamW(model['action_header'].parameters(), lr=.01)
    x = torch.randn(3, 4)
    initial = model['action_header'].weight.detach().clone()
    for _ in range(50):
        optimizer.zero_grad()
        model['action_header'](model['vlm_model'](x)).square().mean().backward()
        optimizer.step()
    assert not torch.equal(initial, model['action_header'].weight)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        state = model.state_dict()
        meta = dict(global_step=50, max_training_steps=50)
        path = root/'ckpt_50'
        result = export_state(state, path, meta, {})
        verify_export(path)
        restored = torch.nn.ModuleDict({'vlm_model': torch.nn.Linear(4, 4), 'action_header': torch.nn.Linear(4, 2)})
        restored.load_state_dict(load_file(str(path/'model.safetensors')), strict=True)
        assert torch.equal(model['action_header'](model['vlm_model'](x)), restored['action_header'](restored['vlm_model'](x)))
        checks.append('50_optimizer_updates_export_reload_exact_outputs')
        assert [i for i in range(1, 51) if checkpoint_policy(i, 50, 50)] == [50]
        checks.append('only_final_smoke_step_saved')
        rejects('formal_steps_rejected', lambda: checkpoint_policy(40000, 40000, 40000), ValueError)
        rejects('premature_export_rejected', lambda: export_state(state, root/'early', dict(global_step=49, max_training_steps=50), {}), ValueError)
        rejects('existing_export_preserved', lambda: export_state(state, path, meta, {}), FileExistsError)
        bad = dict(state)
        bad['action_header.weight'] = torch.full_like(bad['action_header.weight'], float('nan'))
        rejects('nonfinite_weights_rejected', lambda: export_state(bad, root/'nan', meta, {}), ValueError)
        (path/'extra').write_text('unexpected')
        rejects('extra_checkpoint_file_rejected', lambda: verify_export(path), ValueError)
        (path/'extra').unlink()
        with (path/'model.safetensors').open('ab') as f:
            f.write(b'changed')
        rejects('corrupt_checkpoint_rejected', lambda: verify_export(path), ValueError)
    return dict(status='passed', checks=checks, count=len(checks),
                scope='CPU toy-model export/reload and rejection checks; no Psi0 training, inference or closed-loop result')


if __name__ == '__main__':
    result = run()
    print(json.dumps(result, indent=2))
    if len(sys.argv) == 2:
        Path(sys.argv[1]).write_text(json.dumps(result, indent=2)+'\n')
