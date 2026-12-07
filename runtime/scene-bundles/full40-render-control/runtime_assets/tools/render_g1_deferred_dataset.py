"""Render sealed scene-state recordings after collection, without physics stepping.

The command runs in the humanoidbench CPU environment and starts Isaac only for
sequential image generation. ``render_in_isaac`` is imported by the existing
Isaac mirror after it has built the same scene, appearance, and camera rigs.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.replace(temporary, path)


def process_identity(pid):
    try:
        text = Path(f'/proc/{int(pid)}/stat').read_text()
        fields = text[text.rfind(')')+2:].split()
        return None if fields[0] == 'Z' else fields[19]
    except (OSError, ValueError, IndexError):
        return None


def reject_active_simulation():
    active = []
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit() or int(folder.name) == os.getpid():
            continue
        try:
            arguments = (folder/'cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        names = {Path(os.fsdecode(value)).name for value in arguments if value}
        if names & {'g1_humanoidbench_teleop.py', 'g1_humanoidbench_isaac.py'}:
            active.append(int(folder.name))
    if active:
        raise RuntimeError(f'Stop collection/simulation before offline rendering; active PIDs: {active}')


def _video_relative(metadata, episode, camera):
    return metadata.get('video_path', 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4').format(
        episode_chunk=episode//int(metadata.get('chunks_size', 1000)),
        episode_index=episode, video_key='observation.images.'+camera)


def _same_camera_metadata(actual, expected):
    if isinstance(actual, dict) and isinstance(expected, dict):
        return (actual.keys() == expected.keys()
                and all(_same_camera_metadata(actual[key], expected[key]) for key in actual))
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(_same_camera_metadata(a, b) for a, b in zip(actual, expected))
    if (isinstance(actual, (int, float)) and not isinstance(actual, bool)
            and isinstance(expected, (int, float)) and not isinstance(expected, bool)):
        return math.isclose(actual, expected, rel_tol=0., abs_tol=1e-12)
    return type(actual) is type(expected) and actual == expected


def build_plan(raw_dataset, staging, collector_handoff=None):
    """Strictly validate source bindings before any Isaac/GPU initialization."""
    from g1_scene_recording import load_manifest, decode_scene_snapshot
    import pyarrow.parquet as pq

    raw = Path(raw_dataset).resolve()
    handoff = None
    if collector_handoff is not None:
        from g1_deferred_autorender import validate_handoff
        handoff = validate_handoff(raw, collector_handoff)
    source_path = raw/'meta/scene_recording/source.json'
    source = json.loads(source_path.read_text())
    link_path = raw/'meta/scene_recording/source_link.json'
    link = json.loads(link_path.read_text())
    original_manifest_path = Path(link['manifest_path']).resolve()
    manifest_path = source_path
    manifest_sha = link['manifest_sha256']
    manifest = load_manifest(manifest_path, expected_sha256=manifest_sha, verify_files=True)
    if manifest.get('appearance_policy') == 'random_per_reset':
        raise ValueError('Random appearance recordings must use run_g1_local_render.sh DATASET --workers 1 '
                         'or --episode N --in-place, so each episode uses its saved appearance')
    seal_path = original_manifest_path.with_name('deferred_render_complete.json')
    seal = json.loads(seal_path.read_text())
    if seal.get('manifest_sha256') != manifest_sha or seal.get('status') not in ('complete', 'completed', 'sealed', 'ok', 'stopped', 'failed'):
        raise ValueError(f'Producer recording is not sealed: {seal_path}')
    from g1_deferred_dataset import validate_raw_dataset
    raw_validation = validate_raw_dataset(raw, require_sealed=True)
    owners = (('producer', manifest.get('producer', {})),
              ('collector', link.get('collector', {})), ('producer', source.get('producer', {})))
    for role, owner in owners:
        if owner.get('pid') and process_identity(owner['pid']) is not None:
            expected = owner.get('proc_start_ticks')
            if expected is None or str(expected) == process_identity(owner['pid']):
                # exec preserves PID/start ticks. Only a validated handoff can
                # replace this exact closed collector role, never a producer.
                if role == 'collector' and handoff and owner == handoff['collector']:
                    continue
                raise RuntimeError(f'Recording owner is still active: PID {owner["pid"]}')
    reject_active_simulation()
    metadata = json.loads((raw/'meta/info.json').read_text())
    fps = float(metadata['fps'])
    if not 0 < fps <= 1000:
        raise ValueError('Invalid dataset fps')
    cameras = list(manifest['camera_names'])
    if not cameras or any(name not in ('ego_view', 'left_wrist', 'right_wrist') for name in cameras):
        raise ValueError(f'Unsupported camera list: {cameras}')
    episodes = []
    total = 0
    for index in range(int(metadata['total_episodes'])):
        parquet_path = raw/metadata['data_path'].format(
            episode_chunk=index//int(metadata['chunks_size']), episode_index=index)
        table = pq.read_table(parquet_path, columns=['frame_index', 'timestamp'])
        frame_indices = table['frame_index'].to_pylist()
        timestamps = table['timestamp'].to_pylist()
        if frame_indices != list(range(table.num_rows)) or table.num_rows == 0:
            raise ValueError(f'Invalid/noncontiguous frame indices: {parquet_path}')
        if any(abs(float(stamp)-i/fps) > 1e-4 for i, stamp in enumerate(timestamps)):
            raise ValueError(f'Unexpected dataset timestamps: {parquet_path}')
        sidecar = raw/'scene_state'/f'episode_{index:06d}.jsonl'
        count = 0
        epochs = set()
        with sidecar.open() as lines:
            sidecar_rows = (json.loads(line) for line in lines)
            for row in sidecar_rows:
                if row['frame_index'] != count:
                    raise ValueError(f'Noncontiguous scene-state rows: {sidecar}')
                snapshot = row['snapshot']
                if snapshot.get('manifest_sha256') != manifest_sha:
                    raise ValueError(f'State belongs to another manifest: {sidecar}:{count}')
                decode_scene_snapshot(snapshot)
                epochs.add(snapshot['epoch'])
                count += 1
        if count != table.num_rows or len(epochs) != 1:
            raise ValueError(f'Parquet/state count or epoch mismatch: {sidecar}')
        episodes.append(dict(episode_index=index, frame_count=count, epoch=next(iter(epochs)),
                             sidecar_path=str(sidecar), sidecar_sha256=sha256_file(sidecar),
                             parquet_path=str(parquet_path), parquet_sha256=sha256_file(parquet_path),
                             videos={name:_video_relative(metadata,index,name) for name in cameras}))
        total += count
    if total != int(metadata['total_frames']) or not episodes:
        raise ValueError('Dataset episode/frame totals do not match scene recording')
    return dict(schema_version=1, raw_dataset=str(raw), staging=str(Path(staging).resolve()),
                manifest_path=str(manifest_path), manifest_sha256=manifest_sha,
                source_path=str(source_path), source_sha256=sha256_file(source_path),
                raw_info_sha256=sha256_file(raw/'meta/info.json'), raw_validation=raw_validation,
                producer_seal_path=str(seal_path), producer_seal_sha256=sha256_file(seal_path),
                producer_seal=seal,
                manifest=manifest, fps=fps, camera_names=cameras, episodes=episodes,
                total_frames=total, created_unix_s=time.time())


class _RawVideoWriter:
    def __init__(self, path, fps, width, height):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.partial = self.path.with_name(self.path.stem+'.partial.mp4')
        if self.path.exists() or self.partial.exists():
            raise FileExistsError(self.path)
        self.error_path = self.path.with_suffix('.ffmpeg.log')
        self.error = self.error_path.open('wb')
        self.frames = 0
        self.process = subprocess.Popen([
            shutil.which('ffmpeg') or 'ffmpeg', '-v', 'error', '-nostdin',
            '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
            '-framerate', str(Fraction(str(fps)).limit_denominator(100000)), '-i', 'pipe:0',
            '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '19',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(self.partial)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.error)

    def write(self, rgb):
        self.process.stdin.write(rgb.tobytes(order='C'))
        self.frames += 1

    def close(self, success=True):
        try:
            if self.process.stdin and not self.process.stdin.closed:
                try:
                    self.process.stdin.close()
                except BrokenPipeError:
                    pass
            try:
                code = self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                raise RuntimeError('ffmpeg did not finish after closing its input')
        finally:
            self.error.close()
        if code:
            raise RuntimeError(f'ffmpeg failed ({code}): {self.error_path.read_text()}')
        if success:
            self.partial.replace(self.path)


def video_frame_count(path):
    result = subprocess.run([shutil.which('ffprobe') or 'ffprobe', '-v', 'error',
                             '-count_frames', '-select_streams', 'v:0',
                             '-show_entries', 'stream=nb_read_frames,width,height,r_frame_rate',
                             '-of', 'json', str(path)], check=True, capture_output=True, text=True)
    stream = json.loads(result.stdout)['streams'][0]
    return int(stream['nb_read_frames']), stream


def render_in_isaac(plan_path, *, env, engine, app, decode_state, update_cameras,
                    capture, metadata, frame_unavailable=()):
    """Consume every recorded row exactly once, with zero physics integration."""
    from g1_scene_recording import load_manifest, decode_scene_snapshot
    plan = json.loads(Path(plan_path).read_text())
    manifest = load_manifest(plan['manifest_path'], expected_sha256=plan['manifest_sha256'], verify_files=True, path_map=plan.get('path_map'))
    from appearance_randomization import snapshot_profile
    cameras = plan['camera_names']
    if set(cameras) != set(metadata):
        raise ValueError('Offline renderer camera set differs from recording')
    if not _same_camera_metadata(metadata, manifest['camera_metadata']):
        raise ValueError('Offline renderer camera calibration differs from recording')
    output = Path(plan['staging'])
    report = dict(schema_version=1, status='rendering', raw_dataset=plan['raw_dataset'],
                  manifest_sha256=plan['manifest_sha256'], fps=plan['fps'],
                  raw_info_sha256=plan['raw_info_sha256'],
                  camera_metadata=metadata, physics_steps=0, state_order='sidecar frame_index, no dropping',
                  recording_scope=plan.get('recording_scope','sealed_session'),
                  path_map_sha256=plan.get('path_map_sha256'),
                  pose_error_max={'position_m':0., 'rotation_rad':0., 'deformed_vertices_m':0.},
                  episodes=[], created_unix_s=time.time())
    if plan.get('producer_seal') is not None:
        report['producer_seal']=plan['producer_seal']
    atomic_json(output/'render_report.json', report)
    for episode in plan['episodes']:
        sidecar = Path(episode['sidecar_path'])
        if sha256_file(sidecar) != episode['sidecar_sha256']:
            raise ValueError('Scene-state sidecar changed after preflight')
        writers = {}
        count = 0
        state_hashes = hashlib.sha256()
        try:
            for line in sidecar.read_text().splitlines():
                row = json.loads(line)
                if row['frame_index'] != count:
                    raise ValueError('Scene-state frame order changed')
                snapshot = row['snapshot']
                profile = snapshot_profile(manifest, snapshot)
                if profile != getattr(env, 'scene_appearance', {}).get('profile', 'original'):
                    raise ValueError('Offline renderer appearance differs from saved episode')
                raw = decode_scene_snapshot(snapshot)
                meta = decode_state(raw, env)
                if any(body >= env.model.nbody for body in snapshot.get('layout_deleted', [])):
                    raise ValueError('Deleted layout body ID exceeds recorded model dimensions')
                env.layout_deleted = set(snapshot.get('layout_deleted', []))
                engine.sync()
                update_cameras()
                before = float(env.data.time)
                qpos_before = env.data.qpos.copy()
                qvel_before = env.data.qvel.copy()
                if count == 0 and not report['episodes']:
                    # Match the live renderer's graph warm-up, without advancing
                    # MuJoCo or Isaac physics. Keep the first requested state.
                    for _ in range(30):
                        app.update()
                app.update()
                deadline = time.monotonic()+10.
                while True:
                    try:
                        rgbs = capture()
                        break
                    except frame_unavailable:
                        if time.monotonic() >= deadline:
                            raise
                        app.update()
                if float(env.data.time) != before or before != float(meta['sim_time']):
                    raise RuntimeError('Offline renderer advanced simulation time')
                if (env.data.qpos.tobytes() != qpos_before.tobytes()
                        or env.data.qvel.tobytes() != qvel_before.tobytes()):
                    raise RuntimeError('Offline rendering changed recorded generalized state')
                pose_error = engine.pose_error()
                for key in report['pose_error_max']:
                    value = float(pose_error[key])
                    report['pose_error_max'][key] = max(report['pose_error_max'][key], value)
                    if value > 1e-5:
                        raise RuntimeError(f'Offline MuJoCo/USD pose mismatch: {key}={value}')
                if set(rgbs) != set(cameras):
                    raise ValueError('Incomplete offline RGB camera group')
                for name in cameras:
                    rgb = rgbs[name]
                    if tuple(rgb.shape) != (480, 640, 3) or str(rgb.dtype) != 'uint8':
                        raise ValueError(f'Unexpected RGB shape/dtype for {name}')
                    if name not in writers:
                        writers[name] = _RawVideoWriter(output/episode['videos'][name], plan['fps'], 640, 480)
                    writers[name].write(rgb)
                state_hashes.update(bytes.fromhex(snapshot['state_sha256']))
                count += 1
                if count == 1 or count % 50 == 0:
                    print(f'OFFLINE_RGB episode={episode["episode_index"]} frames={count}/{episode["frame_count"]}', flush=True)
            if count != episode['frame_count']:
                raise ValueError('Offline frame count does not match parquet')
        except BaseException:
            for writer in writers.values():
                try:
                    writer.close(success=False)
                except Exception:
                    pass
            raise
        else:
            for writer in writers.values():
                writer.close()
        videos = {}
        for name, writer in writers.items():
            actual, stream = video_frame_count(writer.path)
            if actual != episode['frame_count']:
                raise ValueError('Encoded MP4 frame count does not match parquet')
            videos[name] = dict(path=str(writer.path), relative_path=episode['videos'][name],
                                frame_count=actual, sha256=sha256_file(writer.path), fps=plan['fps'],
                                width=640, height=480,
                                stream=stream)
        report['episodes'].append(dict(episode_index=episode['episode_index'], frame_count=count,
                                      sidecar_sha256=episode['sidecar_sha256'],
                                      parquet_sha256=episode['parquet_sha256'],
                                      ordered_state_hashes_sha256=state_hashes.hexdigest(), videos=videos))
        atomic_json(output/'render_report.json', report)
    report.update(status='complete', total_frames=sum(row['frame_count'] for row in report['episodes']),
                  completed_unix_s=time.time())
    atomic_json(output/'render_report.json', report)
    return report


def _stop_owned_renderer(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def _execute_plan(plan, destination, isaac_python=None):
    staging = Path(plan['staging'])
    manifest = plan['manifest']
    if plan.get('path_map'):
        from g1_render_paths import load_path_map
        mapper = load_path_map(plan['path_map'])
        if mapper.sha256 != plan.get('path_map_sha256'):
            raise ValueError('Path mapping changed after episode preflight')
        root = mapper.resolve(manifest['humanoidbench_root'])
    else:
        root = Path(manifest['humanoidbench_root'])
    isaac_python = isaac_python or root/'.isaac-venv/bin/python'
    if not isaac_python.is_file():
        raise FileNotFoundError(isaac_python)
    staging.mkdir(parents=True, exist_ok=False)
    plan_path = staging/'render_plan.json'
    atomic_json(plan_path, plan)
    if plan.get('producer_seal') is not None:
        atomic_json(staging/'producer_complete.json', plan['producer_seal'])
    command = [str(isaac_python), '-u', str(HERE/'g1_humanoidbench_isaac.py'),
               '--humanoidbench-root', str(root), '--scene', manifest['scene'], '--task', manifest['task'],
               '--factory-background-physics', manifest['factory_background_physics'],
               '--appearance-profile', plan.get('appearance_profile', manifest.get('appearance_profile', 'original')),
               '--capture-camera-fps', str(next(iter(manifest['camera_metadata'].values()))['requested_fps']),
               '--output-dir', str(staging), '--offline-plan', str(plan_path), '--headless']
    if plan.get('path_map'):
        command.extend(['--path-map', str(plan['path_map'])])
    if not any(name.endswith('_wrist') for name in plan['camera_names']):
        command.append('--no-capture-wrist-cameras')
    print(f'Offline RGB rendering {plan["total_frames"]} frames; logs: {staging}', flush=True)
    with (staging/'isaac.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait()
            if code:
                raise subprocess.CalledProcessError(code, command)
        except BaseException:
            # This process group contains only our new Isaac/ffmpeg children.
            # Existing user simulations are never signalled.
            _stop_owned_renderer(process)
            raise
    # Assembly revalidates state/parquet/video alignment and never edits raw.
    if plan.get('episode_mode') is True:
        from g1_deferred_episode import publish_episode_rgb
        return publish_episode_rgb(plan['raw_dataset'],staging,plan['episodes'][0]['episode_index'],path_map=plan.get('path_map'))
    from g1_deferred_dataset import assemble_deferred_dataset
    return assemble_deferred_dataset(plan['raw_dataset'], staging, destination)


def run_episode_driver(args, *, runner=None):
    """Dedicated saved-episode capability; session liveness rules stay intact."""
    from g1_deferred_autorender import render_job_lock
    from g1_deferred_episode import (build_episode_plan,existing_episode_publication,
                                     publication_path,_atomic)
    raw=args.dataset.resolve();episode=args.episode
    if (episode is None or not args.in_place or args.output_dir is not None
            or getattr(args,'collector_handoff',None) is not None):
        raise ValueError('--episode N --in-place must be used together without --output-dir/handoff')
    with render_job_lock(raw):
        previous=existing_episode_publication(raw,episode,path_map=getattr(args,'path_map',None),refresh_metadata=not args.preflight_only)
        if previous:return {**previous,'already_complete':True}
        staging=raw/'.deferred_render'/f'episode_{episode:06d}-{uuid.uuid4().hex[:8]}'
        plan=build_episode_plan(raw,episode,staging,path_map=getattr(args,'path_map',None))
        if args.preflight_only:
            result={'status':'preflight_pass','recording_scope':'sealed_episode','episode_index':episode,
                    'frame_count':plan['total_frames'],'raw_dataset':str(raw)}
            print(json.dumps(result,ensure_ascii=False,indent=2));return result
        marker=publication_path(raw,episode)
        try:
            _atomic(marker,{'schema_version':1,'status':'rendering','episode_index':episode,
                            'raw_dataset':str(raw),'staging':str(staging),'started_unix_s':time.time()})
            print(f'第{episode}条数据已保存，正在原目录生成RGB；仿真窗口可保持打开。日志：{staging}',flush=True)
            return (runner or _execute_plan)(plan,raw,args.isaac_python)
        except KeyboardInterrupt:
            _atomic(marker,{'schema_version':1,'status':'cancelled','episode_index':episode,
                            'raw_dataset':str(raw),'staging':str(staging)})
            raise
        except Exception as exc:
            _atomic(marker,{'schema_version':1,'status':'failed','episode_index':episode,
                            'raw_dataset':str(raw),'staging':str(staging),'reason':f'{type(exc).__name__}: {exc}'})
            raise



def run_all_episode_driver(args, *, runner=None):
    """Resume a dataset in place; each saved episode is independently sealed."""
    if not args.in_place or args.episode is not None or args.output_dir is not None or args.collector_handoff:
        raise ValueError('--all-episodes requires --in-place without --episode/output-dir/handoff')
    raw=args.dataset.resolve()
    count=int(json.loads((raw/'meta/info.json').read_text()).get('total_episodes',0))
    if count<=0: raise ValueError('No saved episodes to render')
    results=[]
    report_path=raw/'meta/episode_render'/('batch-'+uuid.uuid4().hex[:8]+'.json')
    report_path.parent.mkdir(parents=True,exist_ok=True)
    def progress(status):
        value=dict(schema_version=1,status=status,raw_dataset=str(raw),episode_count=count,
                   results=results,updated_unix_s=time.time(),path_map=str(args.path_map) if args.path_map else None)
        if not args.preflight_only: atomic_json(report_path,value)
        return value
    try:
        for episode in range(count):
            one=argparse.Namespace(**vars(args));one.episode=episode;one.all_episodes=False
            try:
                result=run_episode_driver(one,runner=runner)
                results.append(dict(episode_index=episode,status=result.get('status'),
                                    already_complete=result.get('already_complete',False)))
            except Exception as exc:
                results.append(dict(episode_index=episode,status='failed',reason=f'{type(exc).__name__}: {exc}'))
                print(f'第{episode}条渲染失败，原始数据保留：{exc}',file=sys.stderr,flush=True)
            progress('rendering')
    except KeyboardInterrupt:
        progress('cancelled');raise
    return progress('partial_failed' if any(row['status']=='failed' for row in results) else 'complete')


def run_driver(args, *, runner=None, wait_fn=None):
    from g1_deferred_autorender import (validate_handoff, wait_until_idle,
                                       write_auto_status, render_job_lock, _safe_status)
    raw = args.dataset.resolve()
    token = getattr(args, 'collector_handoff', None)
    automatic = token is not None
    if automatic:
        # Invalid tokens must not alter another job's auto-render status.
        validate_handoff(raw, token)
    destination = (args.output_dir or raw.with_name(raw.name+'_rgb')).resolve()
    try:
        with render_job_lock(raw):
            if destination.exists():
                raise FileExistsError(f'Output exists; choose a new --output-dir: {destination}')
            if automatic:
                (wait_fn or wait_until_idle)(raw, token)
            staging = destination.with_name(destination.name+'.rendering-'+uuid.uuid4().hex[:8])
            plan = build_plan(raw, staging, collector_handoff=token)
            if args.preflight_only:
                print(json.dumps(dict(status='preflight_pass', raw_dataset=str(raw), total_frames=plan['total_frames'],
                                      episodes=len(plan['episodes']), cameras=plan['camera_names']), indent=2))
                return {'status':'preflight_pass'}
            if automatic:
                write_auto_status(raw, 'rendering', output_dir=str(destination), staging_dir=str(staging))
                print(f'仿真已退出，开始自动生成RGB：{destination}', flush=True)
            result = (runner or _execute_plan)(plan, destination, args.isaac_python)
            if automatic:
                # Assembly copies capture provenance while this job is still
                # rendering. Publish the terminal scheduler state in both roots.
                write_auto_status(destination, 'complete', source_raw_dataset=raw,
                                  output_dir=str(destination), result=result)
                write_auto_status(raw, 'complete', output_dir=str(destination), result=result)
            return result
    except KeyboardInterrupt:
        if automatic:
            _safe_status(raw, 'cancelled', output_dir=str(destination), reason='user_interrupt')
        raise
    except Exception as exc:
        if automatic:
            _safe_status(raw, 'failed', output_dir=str(destination), reason=f'{type(exc).__name__}: {exc}')
            print(f'自动RGB渲染失败：{exc}；原始采集数据已保留。', file=sys.stderr, flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, help='Sealed raw dataset from --camera-mode deferred')
    parser.add_argument('--output-dir', type=Path, help='New RGB dataset; must not exist')
    parser.add_argument('--isaac-python', type=Path)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--collector-handoff', help=argparse.SUPPRESS)
    parser.add_argument('--episode', type=int, help='Render only this sealed saved episode')
    parser.add_argument('--path-map', type=Path, help='Explicit read-only source-root to packaged-root mapping')
    parser.add_argument('--all-episodes', action='store_true', help='Resume all saved episodes in the original dataset')
    parser.add_argument('--in-place', action='store_true', help='Publish --episode videos into the same dataset')
    args = parser.parse_args()
    if args.all_episodes:
        if not args.in_place or args.episode is not None:
            parser.error('--all-episodes requires --in-place without --episode')
    elif (args.episode is None) != (not args.in_place):
        parser.error('--episode N and --in-place must be used together')
    if args.path_map and not args.in_place:
        parser.error('--path-map requires --episode N/--all-episodes with --in-place')
    if args.collector_handoff or args.in_place:
        def stop(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
    try:
        result = run_all_episode_driver(args) if args.all_episodes else run_episode_driver(args) if args.in_place else run_driver(args)
    except KeyboardInterrupt:
        print('已取消离线RGB渲染；原始采集数据已保留。', flush=True)
        return 130
    if result.get('status')=='partial_failed':
        print(json.dumps(result,ensure_ascii=False,indent=2));return 1
    if args.preflight_only:
        return 0
    destination = args.dataset.resolve() if args.in_place else (args.output_dir or args.dataset.with_name(args.dataset.name+'_rgb')).resolve()
    print(json.dumps(dict(status='complete', output_dir=str(destination), result=result),
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
