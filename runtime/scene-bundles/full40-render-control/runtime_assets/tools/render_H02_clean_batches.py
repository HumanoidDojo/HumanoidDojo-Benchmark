"""Strict H02 clean-batch Isaac rendering using isolated capture source views.

Reuse the existing sequential H01 clean renderer/synchronizer, scoped to the
48 explicitly selected H02 recordings. Host source and original datasets are
never rolled back; only exact archived bytes are mounted in the child tree.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE/'datasets/H02_bowl_to_sink_server_head48_clean'
SELECTION = Path('/home/wbc/文档/ChatGPT/导航部署/output/H02-visibility-audit-20261107/selected-episodes.json')
RECOVERY = HERE/'render-recovery/H02_clean/captured_source'
PINNED_MANIFESTS = {
    'H02_bowl_to_sink_server_003': '837fd550e82db40a6a6718f646f08829a6c38bbeeef9c74ff7e073d557081f25',
    'H02_bowl_to_sink_server_004': 'd9828c51163886794a76edbc60a0f6cdaba6c2d218ae09b82818902ad423b99a',
    'H02_bowl_to_sink_server_005': '2eb12784322e704ccc6c68ce9a803d6275ff998ca27404a17f58531fa39fbf34',
    'H02_bowl_to_sink_server_006': '7a436f6939945650f9bfa70857d3f45375b6e088bbf90e7e0112cdb6c89c49be',
}
HISTORICAL_TELEOP = {
    'dadb6ef3a238796fa5e9ac311623e1713b7037f81f927e52c9ebe90c1f8199d6': 53595,
}
HISTORICAL_TASK_OVERRIDES = {
    '0f28bcf66f47ba7388a0a9a03321cd6aa5f5934193ad24495cb7cfce943122b0': 2258,
}
# These exact capture-time configurations predate the H03 safety changes. Only
# the four already-pinned H02 manifests may request these read-only versions.
HISTORICAL_H03_CONFIGS = {
    'configs/g1_spatial_randomization.json': {
        '7fad7be8d088f856e3683a7d767bbd7177382c04810a5487aa4c2972c90a7632': 6095,
    },
    'configs/g1_task_scoring_thresholds.json': {
        'f73fadc94a84b8da311a9a81f75aed19e481447fa67d6db18ce27c879520b912': 3654,
    },
    'configs/g1_motion_quality_regrasp.json': {
        '5608dfe1e17524588d1ab6f9e786cfa7c9c2a84252e43d9e769c06f1f92a56b7': 63105,
    },
}
ORIGINALS = [HERE/'datasets'/('H02_bowl_to_sink_server'+(f'_{i:03d}' if i else '')) for i in range(7)]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def source_view(batch):
    """Verify all captured files; return only exact, narrowly allowed overlays."""
    batch=Path(batch).resolve()
    manifest_path=batch/'meta/scene_recording/source.json'
    manifest=read(manifest_path)
    expected=PINNED_MANIFESTS.get(batch.name)
    if expected is None or sha(manifest_path)!=expected:
        raise ValueError('H02 batch name/capture manifest does not match the pinned recording: '+str(batch))
    if manifest.get('scene')!='reference_apartment' or manifest.get('task')!='H02':
        raise ValueError('Only the selected reference_apartment H02 captures are admitted')
    if set(manifest.get('camera_names',[]))!={'ego_view','left_wrist','right_wrist'}:
        raise ValueError('Full three-camera capture configuration is required')
    if read(batch/'meta/scene_recording/source_link.json').get('manifest_sha256')!=expected:
        raise ValueError('Source link does not bind the pinned H02 manifest')
    overlays=[];seen=set()
    for row in manifest['source_files']:
        target=Path(row['path'])
        if row['path'] in seen:raise ValueError('Duplicate recorded source path')
        seen.add(row['path'])
        if target.is_file() and target.stat().st_size==row['size'] and sha(target)==row['sha256']:
            continue
        if target.resolve()==HERE/'g1_humanoidbench_teleop.py':
            if HISTORICAL_TELEOP.get(row['sha256'])!=row['size']:
                raise ValueError('Unrecognized historical H02 teleop source version')
            captured=RECOVERY/row['sha256']/'g1_humanoidbench_teleop.py'
        elif target.resolve()==HERE/'configs/humanoidbench_task_overrides.json':
            if HISTORICAL_TASK_OVERRIDES.get(row['sha256'])!=row['size']:
                raise ValueError('Unrecognized historical H02 task override version')
            captured=(HERE/'render-recovery/random-style-before-change'/row['sha256']
                      /'configs/humanoidbench_task_overrides.json')
        elif target.resolve() in {HERE/relative for relative in HISTORICAL_H03_CONFIGS}:
            relative=str(target.resolve().relative_to(HERE))
            if HISTORICAL_H03_CONFIGS[relative].get(row['sha256'])!=row['size']:
                raise ValueError('Unrecognized historical H02 configuration version: '+relative)
            captured=HERE/'render-recovery/random-style-before-change'/row['sha256']/relative
        else:
            raise ValueError('Changed source or asset has no authorized historical overlay: '+str(target))
        if not captured.is_file() or captured.stat().st_size!=row['size'] or sha(captured)!=row['sha256']:
            raise ValueError('Exact historical H02 source bytes are unavailable: '+str(target))
        overlays+=['--ro-bind',str(captured),str(target)]
    return manifest,overlays


def source_command(batch, options):
    manifest,overlays=source_view(batch)
    # Keep all original raw collections read-only even inside the child tree.
    protection=[]
    for original in ORIGINALS:
        if original.is_dir():protection+=['--ro-bind',str(original.resolve()),str(original.resolve())]
    command=['bash',str(HERE/'run_g1_local_render.sh'),str(batch),*options]
    return ['bwrap','--bind','/','/','--dev-bind','/dev','/dev',*protection,*overlays,'--',*command]


def run_episode(batch, episode, options):
    """Retry only verified native aborts before Isaac has produced any frames."""
    from h02_render_startup_retry import run_with_startup_retry

    def record(event):
        value = dict(event, batch=str(batch), episode_index=episode)
        path = Path(batch).parents[2]/'meta/h02_startup_retry.jsonl'
        with path.open('a') as stream:
            stream.write(json.dumps(value, ensure_ascii=False)+'\n')
            stream.flush(); os.fsync(stream.fileno())
        if event.get('event') != 'attempt_started':
            print('H02_STARTUP_RECOVERY '+json.dumps(value, ensure_ascii=False), flush=True)

    # Construct the command anew for every attempt so source_view rechecks all
    # captured source/asset hashes. The native child also revalidates the sealed
    # state and creates a fresh staging directory; failed attempts stay on disk.
    return run_with_startup_retry(
        lambda: subprocess.run(source_command(batch, options+['--episode', str(episode)])),
        batch, episode, max_retries=2, backoff_s=3.0, on_attempt=record)


def validate_clean(clean):
    clean=Path(clean).resolve()
    if any(clean==p.resolve() or clean.is_relative_to(p.resolve()) for p in ORIGINALS):
        raise ValueError('Rendering destination must be separate from all seven original datasets')
    rows=read(clean/'meta/clean_sources.json')['sources']
    chosen=read(SELECTION)['identifiable_during_grasp']
    expected={(row['dataset'],int(row['episode_index'])) for row in chosen}
    if len(expected)!=48:raise ValueError('The authorized 48-episode selection changed')
    actual=set();proof=[]
    for row in rows:
        if not row.get('batch'):continue
        batch=(clean/row['batch']).resolve()
        if not batch.is_relative_to(clean):raise ValueError('Clean render batch escapes its destination')
        if Path(row['source']).resolve() not in {p.resolve() for p in ORIGINALS}:
            raise ValueError('Clean batch provenance does not point to an original H02 collection')
        original=Path(row['source']).resolve()
        for relative in ('meta/info.json','meta/modality.json','meta/deferred_render.json'):
            current,saved=batch/relative,original/relative
            if current.is_file() and saved.is_file() and os.path.samefile(current,saved):
                raise ValueError('Writable render metadata must not be hardlinked to an original: '+relative)
        manifest,overlays=source_view(batch)
        mapping={int(v):int(k) for k,v in row['old_to_local'].items()}
        selected=row.get('selected_local_indices',list(mapping))
        for local in selected:
            key=(Path(row['source']).name,mapping[int(local)])
            if key in actual:raise ValueError('Duplicate selected source episode')
            actual.add(key)
        proof.append(dict(batch=str(batch),source=str(row['source']),source_files=len(manifest['source_files']),
            manifest_sha256=sha(batch/'meta/scene_recording/source.json'),overlay_count=len(overlays)//3,
            selected_local_indices=selected,writable_metadata_detached_from_original=True))
    if actual!=expected:
        raise ValueError('Clean dataset does not contain exactly the authorized 48 episodes')
    return dict(selection_path=str(SELECTION),selection_sha256=sha(SELECTION),selected_count=len(actual),batches=proof)


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--dataset',type=Path,default=DEFAULT_DATASET)
    args,_=parser.parse_known_args()
    if not shutil.which('bwrap'):raise RuntimeError('bubblewrap is required for exact source isolation')
    clean=args.dataset.resolve()
    proof=validate_clean(clean)
    lock=(clean/'meta/h02_render_driver.lock').open('a+')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('An H02 clean render driver is already running for this dataset')
    lock.seek(0);lock.truncate();json.dump({'pid':os.getpid(),'started_unix_s':time.time()},lock);lock.flush()
    import render_H01_clean_batches as driver
    from g1_deferred_episode import _atomic
    driver.ROOT=clean;driver.prepare_H01_clean.ROOT=clean
    _atomic(clean/'meta/h02_render_admission.json',proof)
    driver.source_command=source_command
    driver.run_episode=run_episode
    # The existing driver preserves source/state/video checks, one-worker
    # sequencing, resumable publications and root dataset synchronization.
    try:driver.main()
    except Exception as exc:
        driver.status('failed',reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:lock.close()


if __name__=='__main__':main()
