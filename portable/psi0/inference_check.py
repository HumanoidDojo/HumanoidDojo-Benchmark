"""Real saved Psi0 reload and three real observation predictions; not closed-loop scoring."""
import json
import os
from pathlib import Path
import sys

HERE = Path('/repo/portable/psi0')
OUT = Path('/output')


def main():
    sys.path.insert(0, str(HERE))
    cluster = None
    if os.environ.get('DOJO_CLUSTER_ROOT') == '/runtime-rootfs':
        from cluster_isolation import validate
        cluster = validate()
    interfaces = cluster['network_interfaces'] if cluster else sorted(p.name for p in Path('/sys/class/net').iterdir())
    if not sys.flags.isolated or interfaces != ['lo']:
        raise RuntimeError('Requires isolated Python and offline Docker')
    mounts = {line.split()[4]: line.split()[5].split(',') for line in Path('/proc/self/mountinfo').read_text().splitlines()}
    for p in ([] if cluster else ['/']) + ['/repo', '/checkpoint', '/weights', '/clip', '/data']:
        if 'ro' not in mounts.get(p, []):
            raise RuntimeError('Input is not read-only: '+p)
    if any(Path(p).exists() for p in ['/gaozt-test1', '/mnt/pfs', '/home/wbc']):
        raise RuntimeError('Original machine root visible')
    sys.path.insert(0, str(HERE))
    from smoke_export import sha256
    from checkpoint_binding import verify_checkpoint, binding_sha256, REFERENCE_KIND
    for row in json.loads((HERE/'source-lock.json').read_text()):
        p = Path('/repo')/row['path']
        if p.is_symlink() or not p.resolve().is_relative_to('/repo') or sha256(p) != row['sha256']:
            raise ValueError('Archived source differs: '+row['path'])
    from train_entry import install_archive_bindings, inspect_view
    install_archive_bindings()
    view = inspect_view('/data')
    checkpoint = Path('/checkpoint')
    info = verify_checkpoint(checkpoint)
    reference = info['kind'] == REFERENCE_KIND
    if not reference and sha256(checkpoint/'conversion.json') != sha256(Path('/data/meta/conversion.json')):
        raise ValueError('Inference observations must come from the checkpoint-bound view')
    # Loader expects its original run/checkpoints/ckpt_50 structure. The alias lives
    # only in disposable tmpfs and points exclusively to the explicit input mount.
    layout = Path('/tmp/inference-run/checkpoints')
    layout.mkdir(parents=True)
    (layout/f"ckpt_{info['global_step']}").symlink_to(checkpoint, target_is_directory=True)
    # Policy receives the explicit input; supply the loader layout separately.
    from policy import Policy
    policy = Policy(checkpoint, Path('/weights'), Path('/clip'), loader_run=layout.parent)
    import av
    import numpy as np
    import pyarrow.parquet as pq
    source = Path('/data')
    rows = []
    data_files = sorted((source/'data').rglob('*.parquet'))
    for path in [data_files[i] for i in sorted({0, len(data_files)//2, len(data_files)-1})]:
        table = pq.read_table(path)
        index = int(table.column('episode_index')[0].as_py())
        state = table.column('states')[0].as_py()
        video = next((source/'videos').rglob(f'episode_{index:06d}.mp4'))
        with av.open(str(video)) as container:
            rgb = next(container.decode(video=0)).to_ndarray(format='rgb24')
        tasks = [json.loads(line) for line in (source/'meta/tasks.jsonl').read_text().splitlines() if line.strip()]
        task_index = int(table.column('task_index')[0].as_py())
        prompt = next(row['task'] for row in tasks if row['task_index'] == task_index)
        policy.reset(seed=292285+index)
        actions = policy.predict(rgb=rgb, joint_positions=dict(zip(policy.contract['state_names'], state, strict=True)), instruction=prompt)
        target = OUT/f'episode-{index:06d}-actions.npy'
        np.save(target, actions, allow_pickle=False)
        rows.append(dict(episode=index, shape=list(actions.shape), finite=bool(np.isfinite(actions).all()),
                         sha256=sha256(target), seed=292285+index))
    (OUT/'inference.json').write_text(json.dumps(dict(status='passed', image=os.environ['DOJO_IMAGE'],
        cluster_isolation=cluster,
        implementation_sha256={name: sha256(HERE/name) for name in
            ['policy.py', 'run_inference.py', 'inference_check.py', 'smoke_export.py', 'checkpoint_binding.py', 'source-lock.json']},
        mounts={p: mounts[p] for p in ['/', '/repo', '/data', '/checkpoint', '/weights', '/clip', '/output']},
        checkpoint_manifest_sha256=sha256(checkpoint/'integrity.json'), checkpoint_kind=info['kind'],
        checkpoint_binding_sha256=binding_sha256(checkpoint),
        observation_role='real V4 H01 observations for interface validation; not the historical training view' if reference else 'checkpoint-bound training view',
        data=view, predictions=rows, formal_denominator=0,
        scope='strict Psi0 checkpoint reload and real-observation action inference; no closed-loop or score'), indent=2)+'\n')


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        (OUT/'run-status.json').write_text(json.dumps(dict(status='failed', error=str(exc)))+'\n')
        raise
    (OUT/'run-status.json').write_text('{"status":"passed","mode":"inference-check"}\n')
