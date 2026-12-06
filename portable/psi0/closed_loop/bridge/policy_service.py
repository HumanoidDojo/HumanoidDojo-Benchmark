"""Offline Psi0 service: only RGB, named joint state, instruction and seed cross IPC."""
import json
import os
from pathlib import Path
import sys
import traceback

sys.path[:0] = ['/repo/portable/psi0', '/bridge']

def main():
    from smoke_export import sha256
    mounts = {x.split()[4]:x.split()[5].split(',') for x in Path('/proc/self/mountinfo').read_text().splitlines()}
    if not sys.flags.isolated or sorted(x.name for x in Path('/sys/class/net').iterdir()) != ['lo']:
        raise RuntimeError('Requires isolated Python and no network')
    for p in ['/', '/repo', '/bridge', '/weights', '/clip', '/checkpoint']:
        if 'ro' not in mounts.get(p, []):
            raise RuntimeError('Input mount must be read-only: '+p)
    for row in json.loads(Path('/repo/portable/psi0/source-lock.json').read_text()):
        p = Path('/repo')/row['path']
        if p.is_symlink() or not p.resolve().is_relative_to('/repo') or sha256(p) != row['sha256']:
            raise ValueError('Source lock differs')
    from train_entry import install_archive_bindings
    install_archive_bindings()
    from policy import Policy
    from checkpoint_binding import verify_checkpoint
    step = verify_checkpoint('/checkpoint')['global_step']
    alias = Path('/tmp/policy-run/checkpoints')
    alias.mkdir(parents=True)
    (alias/f'ckpt_{step}').symlink_to('/checkpoint', target_is_directory=True)
    policy = Policy(Path('/checkpoint'), Path('/weights'), Path('/clip'), loader_run=alias.parent)
    from ipc import serve
    import numpy as np
    def predict(request):
        if set(request) != {'sequence', 'rgb', 'state', 'instruction', 'seed'}:
            raise ValueError('Unexpected policy input; physics truth is not admitted')
        state = request['state']
        if state.shape != (43,) or not np.isfinite(state).all():
            raise ValueError('Invalid state')
        policy.reset(seed=int(request['seed']))
        actions = policy.predict(rgb=request['rgb'], joint_positions=dict(zip(policy.contract['state_names'], state, strict=True)), instruction=str(request['instruction']))
        return dict(actions=actions)
    Path('/output/policy-loaded.json').write_text(json.dumps(dict(status='passed', image=os.environ['DOJO_IMAGE'], checkpoint_sha256=sha256(Path('/checkpoint/model.safetensors')), policy_sha256=sha256(Path('/repo/portable/psi0/policy.py')), formal_denominator=0), indent=2))
    serve('/policy-ipc', predict)

if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        Path('/policy-ipc/error.json').write_text(json.dumps(dict(error=repr(error), traceback=traceback.format_exc())))
        raise
