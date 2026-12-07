"""Render the clean collection sequentially with strict capture source checks."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

from g1_deferred_autorender import active_simulations, process_identity
import prepare_H01_clean
from prepare_H01_clean import ROOT, HERE
from g1_deferred_episode import _atomic


def status(state, **details):
    _atomic(ROOT / 'meta/render_job.json', dict(status=state, pid=os.getpid(),
        workers=1, updated_unix_s=time.time(), **details))


def read(path):
    return json.loads(path.read_text())


def source_command(batch, options):
    manifest = read(batch / 'meta/scene_recording/source.json')
    overlays = []
    recovery = HERE / 'failure-penalty-render-compat/captured_source'
    # Admit only exact byte-matching historical originals already held locally.
    for row in manifest['source_files']:
        target = Path(row['path'])
        if target.is_file() and target.stat().st_size == row['size'] and hashlib.sha256(target.read_bytes()).hexdigest() == row['sha256']:
            continue
        try:
            relative = target.relative_to(HERE)
        except ValueError:
            raise ValueError(f'Changed source outside the capture recovery: {target}')
        candidate = recovery / relative
        preserved = HERE / 'render-recovery/random-style-before-change' / row['sha256'] / relative
        if preserved.is_file():
            candidate = preserved
        if (not candidate.is_file() or candidate.stat().st_size != row['size']
                or hashlib.sha256(candidate.read_bytes()).hexdigest() != row['sha256']):
            raise ValueError(f'No exact historical source available: {target}')
        overlays += ['--ro-bind', str(candidate), str(target)]
    command = ['bash', str(HERE / 'run_g1_local_render.sh'), str(batch)] + options
    if overlays:
        command = ['bwrap', '--bind', '/', '/', '--dev-bind', '/dev', '/dev'] + overlays + ['--'] + command
    return command


def run_episode(batch, episode, options):
    """Run once by default; task-specific drivers may provide a recovery hook."""
    return subprocess.run(source_command(batch, options + ['--episode', str(episode)]))


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=ROOT,
                        help='Prepared clean dataset (default: original H01 clean collection)')
    parser.add_argument('--workers', type=int, choices=[1], default=1)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--wait-for-idle', action='store_true')
    args = parser.parse_args()
    ROOT = args.dataset.resolve()
    # sync() uses the preparation module's own global, not this module's alias.
    # Keep both roots aligned before writing any progress or merged metadata.
    prepare_H01_clean.ROOT = ROOT
    sources = read(ROOT / 'meta/clean_sources.json')['sources']
    batches = [ROOT / row['batch'] for row in sources if row.get('batch')]
    selected_by_batch = {str(ROOT / row['batch']): row.get('selected_local_indices')
                         for row in sources if row.get('batch')}
    print(f'Clean collection: {len(batches)} batches; {sum(r["kept"] for r in sources)} episodes; workers=1', flush=True)
    status('preflight')
    while args.wait_for_idle:
        blockers = active_simulations()
        for batch in batches:
            manifest = read(batch / 'meta/scene_recording/source.json')
            owner = manifest.get('producer', {})
            if owner.get('pid') and process_identity(owner['pid']) == str(owner.get('proc_start_ticks')):
                blockers.append(dict(role='producer', **owner))
        if not blockers:
            break
        if not args.wait_for_idle:
            raise RuntimeError(f'Please save and exit capture/simulation first: {blockers}')
        print(f'WAITING: save/exit capture and simulation before Isaac rendering. Active owners: {blockers}', flush=True)
        status('waiting', blockers=blockers)
        time.sleep(30)
    options = ['--workers', str(args.workers)]
    # Verify every batch and exact historical source before spending GPU time.
    for batch in batches:
        print(f'PREFLIGHT {batch.name}', flush=True)
        selected = selected_by_batch[str(batch)]
        if selected is None:
            subprocess.run(source_command(batch, options + ['--preflight-only']), check=True)
        else:
            for episode in selected:
                subprocess.run(source_command(batch, options + ['--episode', str(episode), '--preflight-only']), check=True)
    if args.preflight_only:
        status('preflight_pass')
        return
    for position, batch in enumerate(batches, 1):
        print(f'BATCH {position}/{len(batches)} {batch.name}', flush=True)
        selected = selected_by_batch[str(batch)]
        for episode in (selected if selected is not None else range(read(batch / 'meta/info.json')['total_episodes'])):
            status('rendering', batch=batch.name, batch_position=position, batch_episode_index=episode)
            result = run_episode(batch, episode, options)
            prepare_H01_clean.sync()
            if result.returncode:
                raise RuntimeError(f'Isaac rendering failed: {batch.name} episode {episode}; existing output preserved')
    prepare_H01_clean.sync()
    final = read(ROOT / 'meta/render_status.json')
    if final['status'] != 'complete':
        raise RuntimeError(f'Incomplete final output: {final}')
    print(f'COMPLETE: {final["rendered_episodes"]} episodes / {final["total_videos"]} videos', flush=True)
    status('complete', total_episodes=final['rendered_episodes'], total_videos=final['total_videos'])


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status('failed', reason=f'{type(exc).__name__}: {exc}')
        print(f'FAILED: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
