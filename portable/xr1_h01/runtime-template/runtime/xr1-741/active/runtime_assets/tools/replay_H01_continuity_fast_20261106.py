"""Replay all sealed H01 states with display-only GPU/geometry optimizations.

Every saved scene state is assigned and passed to mj_forward. The right panel
substitutes action.wbc joint targets while retaining the same root/object state.
Neither panel integrates physics; the target panel is a command diagnostic,
not a reproduction of SONIC's closed-loop dynamics.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def selected_episodes(value, total):
    values = list(range(total)) if value == 'all' else [int(x) for x in value.split(',')]
    if not values or len(set(values)) != len(values) or any(x < 0 or x >= total for x in values):
        raise ValueError('Episode indices must be unique and within the dataset')
    return values


def probe(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                             '-show_entries', 'stream=nb_read_frames,width,height,avg_frame_rate',
                             '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    if result.stderr.strip():
        raise ValueError('ffprobe emitted errors: ' + result.stderr)
    return json.loads(result.stdout)['streams'][0]


def existing_complete(args, episode, source_sidecar, source_parquet, count):
    report_path = args.output_dir / f'episode_{episode:06d}.json'
    video = args.output_dir / f'episode_{episode:06d}_measured_and_target.mp4'
    if not report_path.exists() and not video.exists():
        return None
    if not args.resume:
        raise FileExistsError(f'Output already exists: {report_path} or {video}')
    report = read_json(report_path)
    expected = dict(source_sidecar_sha256=sha256(source_sidecar),
                    source_parquet_sha256=sha256(source_parquet),
                    frame_count=count, panel_width=args.width, panel_height=args.height,
                    isolated_scene=bool(args.isolate_scene))
    if report.get('status') != 'complete' or any(report.get(k) != v for k, v in expected.items()):
        raise ValueError('Existing episode does not match this request: ' + str(report_path))
    if report['video_sha256'] != sha256(video):
        raise ValueError('Existing video checksum mismatch')
    stream = probe(video)
    if int(stream['nb_read_frames']) != count or (stream['width'], stream['height']) != (2*args.width, args.height):
        raise ValueError('Existing video frame count/dimensions mismatch')
    return report


def render_worker(args):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    import numpy as np
    import mujoco
    import pyarrow.parquet as pq
    import av
    from PIL import Image, ImageDraw, ImageFont
    from g1_deferred_episode import validate_saved_episode
    from g1_scene_recording import load_manifest, validate_manifest, decode_scene_snapshot, model_fingerprint
    from g1_humanoidbench_bridge import decode_state
    from g1_humanoidbench_tasks import configure
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    from g1_scene_appearance import apply_mujoco as apply_scene_appearance

    source_rows = [json.loads(line) for line in (args.dataset/'meta/episode_sources.jsonl').read_text().splitlines() if line.strip()]
    sources = {int(row['episode_index']): row for row in source_rows}
    info = read_json(args.dataset/'meta/info.json')
    episodes = selected_episodes(args.worker_episodes, int(info['total_episodes']))
    manifest_path = args.worker_batch/'meta/scene_recording/source.json'
    manifest = load_manifest(manifest_path, verify_files=True)
    sys.path.insert(0, manifest['humanoidbench_root'])
    from humanoidbench.env import SceneEnv
    # Match the saved renderer's compile/configure order before changing any
    # display settings, and reject incompatible topology/appearance.
    first = sources[episodes[0]]
    saved_first = validate_saved_episode(args.worker_batch, int(first['batch_episode_index']), verify_sources=False)
    profile = saved_first['appearance_profile']
    env = SceneEnv(manifest['scene'], robot=True, task=manifest['task'])
    configure(env, factory_background_physics=manifest['factory_background_physics'])
    attach_camera_mounts(env, appearance_profile=profile)
    apply_scene_appearance(env, profile)
    validate_manifest(manifest, env=env, verify_files=False)
    fingerprint = model_fingerprint(env.model)
    model, data = env.model, env.data
    if manifest['scene'] != 'reference_apartment' or manifest['task'] != 'H01':
        raise ValueError('This task-specific helper only accepts reference_apartment/H01')
    names = info['features']['action.wbc']['names']
    if names != info['features']['observation.state']['names'] or len(names) != 43 or len(set(names)) != 43:
        raise ValueError('Expected matching named 43-dimensional state/action schemas')
    joint_ids = []
    for name in names:
        matches = [j for j in range(model.njnt) if model.joint(j).name in (name, 'g1_'+name)]
        if len(matches) != 1 or model.jnt_type[matches[0]] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError('Missing or ambiguous hinge joint: ' + name)
        joint_ids.append(matches[0])
    qids = model.jnt_qposadr[np.asarray(joint_ids)]
    if len(set(qids.tolist())) != 43:
        raise ValueError('Joint mapping is not one-to-one')
    root_id = model.joint('g1_floating_base_joint').id
    body_columns = np.asarray([i for i, name in enumerate(names) if '_hand_' not in name])
    hand_columns = np.asarray([i for i, name in enumerate(names) if '_hand_' in name])
    root = int(model.jnt_qposadr[root_id])
    pelvis = model.body('g1_pelvis').id
    model.vis.global_.offwidth = max(args.width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(args.height, model.vis.global_.offheight)
    model.vis.headlight.ambient[:] = [.45, .45, .45]
    model.vis.headlight.diffuse[:] = [.7, .7, .7]
    previous_offsamples = int(model.vis.quality.offsamples)
    model.vis.quality.offsamples = 0
    original_alpha = model.geom_rgba[:, 3].copy()
    hidden = []
    group_changes = []
    kept_group_changes = []
    if args.isolate_scene:
        # Retain the robot, H01 carton, and floors. This is a display-only mask;
        # no collision, state, joint or topology is changed.
        for geom in range(model.ngeom):
            body_name = model.body(int(model.geom_bodyid[geom])).name or ''
            geom_name = model.geom(geom).name or ''
            keep = body_name.startswith('g1_') or 'H_carton' in body_name or 'floor' in (body_name+' '+geom_name).lower()
            if not keep:
                group_changes.append(dict(geom_id=geom, name=geom_name or f'geom_{geom}',
                                          previous_group=int(model.geom_group[geom]), new_group=4))
                model.geom_group[geom] = 4
                hidden.append(geom_name or f'geom_{geom}')
            elif model.geom_group[geom] == 4:
                # Group 4 is reserved for hidden geometry in this diagnostic;
                # preserve visibility of any retained geometry originally in it.
                kept_group_changes.append(dict(geom_id=geom, name=geom_name or f'geom_{geom}',
                                               previous_group=4, new_group=3))
                model.geom_group[geom] = 3
    option = mujoco.MjvOption()
    option.geomgroup[:] = 1
    option.geomgroup[2] = 0
    option.geomgroup[5] = 0
    if args.isolate_scene:
        option.geomgroup[4] = 0
    option.sitegroup[:] = 0
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    disabled_flags = ('mjRND_SHADOW', 'mjRND_REFLECTION', 'mjRND_FOG', 'mjRND_HAZE', 'mjRND_SKYBOX')
    previous_flags = {name:bool(renderer.scene.flags[getattr(mujoco.mjtRndFlag, name)]) for name in disabled_flags}
    def disable_visual_costs():
        for name in disabled_flags:
            renderer.scene.flags[getattr(mujoco.mjtRndFlag, name)] = 0
    disable_visual_costs()
    diagnostic_visual_optimization = dict(
        model_fingerprint_checked_before_display_changes=True,
        mj_forward_unchanged=True, original_offscreen_msaa_samples=previous_offsamples,
        offscreen_msaa_samples=0, original_render_flags=previous_flags,
        disabled_render_flags=list(disabled_flags), hidden_geometry_display_group=4 if args.isolate_scene else None,
        hidden_geometry_group_enabled=False if args.isolate_scene else None,
        hidden_geometry_group_changes=group_changes,
        kept_geometry_group_changes=kept_group_changes,
        collision_parameters_modified=False, state_assignment_modified=False)
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font = ImageFont.truetype(font_path, 14) if Path(font_path).exists() else ImageFont.load_default()
    summary = []
    fps = float(info['fps'])
    if fps != 50:
        raise ValueError('Expected the saved 50 Hz H01 collection')
    try:
        for episode in episodes:
            started = time.monotonic()
            source = sources[episode]
            if (args.dataset/source['batch']).resolve() != args.worker_batch:
                raise ValueError('Worker received an episode from another batch')
            local = int(source['batch_episode_index'])
            saved = validate_saved_episode(args.worker_batch, local, verify_sources=False)
            if saved['appearance_profile'] != profile or saved['manifest_sha256'] != source['manifest_sha256']:
                raise ValueError('Episode profile/manifest changed within worker')
            sidecar = args.dataset/'scene_state'/f'episode_{episode:06d}.jsonl'
            parquet = args.dataset/info['data_path'].format(episode_chunk=episode//int(info['chunks_size']), episode_index=episode)
            if sha256(sidecar) != saved['sidecar_sha256']:
                raise ValueError('Merged episode sidecar differs from its sealed batch source')
            columns = ['observation.state', 'action.wbc', 'frame_index', 'timestamp']
            table = pq.read_table(parquet, columns=columns)
            batch_table = pq.read_table(saved['parquet_path'], columns=columns)
            if table.to_pydict() != batch_table.to_pydict():
                raise ValueError('Merged episode numeric replay fields differ from sealed batch source')
            values = table.to_pydict()
            actions = np.asarray(values['action.wbc'], dtype=float)
            observations = np.asarray(values['observation.state'], dtype=float)
            count = len(actions) if args.max_frames is None else min(args.max_frames, len(actions))
            if len(actions) != saved['frame_count'] or actions.shape != (len(actions), 43) or not np.isfinite(actions).all():
                raise ValueError('Invalid action row count/shape/values')
            previous = existing_complete(args, episode, sidecar, parquet, count)
            if previous is not None:
                summary.append(previous)
                print(f'REPLAY_SKIP episode={episode:06d} frames={count}', flush=True)
                continue
            destination = args.output_dir/f'episode_{episode:06d}_measured_and_target.mp4'
            partial = destination.with_suffix('.partial.mp4')
            if partial.exists():
                raise FileExistsError(partial)
            measured_error = target_error = scene_observation_delta = object_root_error = 0.
            native_times = []
            ordered_hash = hashlib.sha256()
            qpos_max_step = action_max_step = 0.
            previous_q = previous_a = None
            previous_sequence = None
            duplicate_sequence_count = 0
            camera = None
            with av.open(str(partial), 'w') as container, sidecar.open() as lines:
                stream = container.add_stream('libx264', rate=Fraction(str(fps)))
                stream.width = 2*args.width
                stream.height = args.height
                stream.pix_fmt = 'yuv420p'
                stream.options = {'crf': '20', 'preset': 'fast'}
                for index, line in enumerate(lines):
                    if index >= count:
                        break
                    row = json.loads(line)
                    snapshot = row['snapshot']
                    if row['frame_index'] != index or snapshot['manifest_sha256'] != source['manifest_sha256']:
                        raise ValueError('Frame order/manifest binding mismatch')
                    raw = decode_scene_snapshot(snapshot)
                    native = decode_state(raw, env)
                    native_dt = None if not native_times else float(native['sim_time'])-native_times[-1]
                    duplicate_sequence = previous_sequence is not None and snapshot['sequence'] == previous_sequence
                    duplicate_sequence_count += int(duplicate_sequence)
                    previous_sequence = snapshot['sequence']
                    native_times.append(float(native['sim_time']))
                    ordered_hash.update(bytes.fromhex(snapshot['state_sha256']))
                    recorded_qpos = data.qpos.copy()
                    recorded_qvel = data.qvel.copy()
                    if any(body >= model.nbody for body in snapshot['layout_deleted']):
                        raise ValueError('Deleted body outside model')
                    model.geom_rgba[:, 3] = original_alpha
                    if snapshot['layout_deleted']:
                        model.geom_rgba[np.isin(model.geom_bodyid, snapshot['layout_deleted']), 3] = 0
                    mujoco.mj_forward(model, data)
                    measured_error = max(measured_error, float(np.max(np.abs(data.qpos-recorded_qpos))),
                                         float(np.max(np.abs(data.qvel-recorded_qvel))))
                    scene_observation_delta = max(scene_observation_delta, float(np.max(np.abs(data.qpos[qids]-observations[index]))))
                    if camera is None:
                        camera = mujoco.MjvCamera()
                        camera.lookat[:] = data.xpos[pelvis] + [0, 0, .1]
                        w, x, y, z = recorded_qpos[root+3:root+7]
                        camera.azimuth = float(np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))+135)
                        camera.elevation = -13
                        camera.distance = 2.8
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    disable_visual_costs()
                    left = renderer.render().copy()
                    measured_body_step = measured_hand_step = target_body_step = target_hand_step = 0.
                    if previous_q is not None:
                        measured_step = np.abs(recorded_qpos[qids]-previous_q)
                        target_step = np.abs(actions[index]-previous_a)
                        measured_body_step = float(measured_step[body_columns].max())
                        measured_hand_step = float(measured_step[hand_columns].max())
                        target_body_step = float(target_step[body_columns].max())
                        target_hand_step = float(target_step[hand_columns].max())
                        qpos_max_step = max(qpos_max_step, float(measured_step.max()))
                        action_max_step = max(action_max_step, float(target_step.max()))
                    previous_q, previous_a = recorded_qpos[qids].copy(), actions[index].copy()
                    data.qpos[qids] = actions[index]
                    mujoco.mj_forward(model, data)
                    target_error = max(target_error, float(np.max(np.abs(data.qpos[qids]-actions[index]))))
                    other = np.ones(model.nq, dtype=bool)
                    other[qids] = False
                    object_root_error = max(object_root_error, float(np.max(np.abs(data.qpos[other]-recorded_qpos[other]))))
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    disable_visual_costs()
                    right = renderer.render().copy()
                    canvas = Image.fromarray(np.concatenate([left, right], axis=1))
                    draw = ImageDraw.Draw(canvas)
                    draw.rectangle((0, 0, 2*args.width, 83), fill=(17, 21, 27))
                    draw.text((8, 5), 'MEASURED SCENE POSE', font=font, fill=(130, 220, 255))
                    draw.text((args.width+8, 5), 'RAW ACTION.WBC TARGET POSE', font=font, fill=(255, 200, 100))
                    draw.text((8, 25), f'episode {episode:06d} | frame {index}/{count-1} | {index/fps:.2f}s | native {native["sim_time"]:.3f}s', font=font, fill='white')
                    state_color = (255, 110, 100) if max(measured_body_step, measured_hand_step) > .2 else (205, 230, 240)
                    draw.text((8, 44), f'state step: body {measured_body_step:.3f} | hand {measured_hand_step:.3f} rad', font=font, fill=state_color)
                    draw.text((args.width+8, 44), f'command step: body {target_body_step:.3f} | hand {target_hand_step:.3f} rad', font=font, fill=(255, 210, 140))
                    native_text = 'first frame' if native_dt is None else f'native dt {native_dt*1000:.1f} ms'
                    native_color = (255, 150, 105) if native_dt is not None and (native_dt == 0 or native_dt > .04) else (205, 210, 220)
                    draw.text((8, 64), f'{native_text} | duplicate sequence: {"YES" if duplicate_sequence else "no"}', font=font, fill=native_color)
                    draw.rectangle((0, args.height-23, 2*args.width, args.height), fill=(17, 21, 27))
                    draw.text((8, args.height-20), 'Kinematics only | same saved root + objects | raw targets, no clipping | no physics integration', font=font, fill=(205, 210, 220))
                    if index in {0, count//2, count-1}:
                        canvas.save(args.output_dir/f'episode_{episode:06d}_frame_{index:06d}.png')
                    frame = av.VideoFrame.from_ndarray(np.asarray(canvas), format='rgb24')
                    for packet in stream.encode(frame):
                        container.mux(packet)
                    data.qpos[:] = recorded_qpos
                    data.qvel[:] = recorded_qvel
                    if index % 250 == 0 or index == count-1:
                        print(f'REPLAY episode={episode:06d} frames={index+1}/{count}', flush=True)
                for packet in stream.encode():
                    container.mux(packet)
            partial.replace(destination)
            video_probe = probe(destination)
            if int(video_probe['nb_read_frames']) != count or len(native_times) != count:
                raise ValueError('Output or simulator replay frame count mismatch')
            if max(measured_error, target_error, object_root_error) != 0:
                raise ValueError('Simulation modified the assigned replay coordinates')
            time_deltas = np.diff(native_times)
            report = dict(status='complete', episode_index=episode, batch_episode_index=local,
                batch=str(args.worker_batch), source_sidecar=str(sidecar), source_parquet=str(parquet),
                source_sidecar_sha256=sha256(sidecar), source_parquet_sha256=sha256(parquet),
                manifest_sha256=source['manifest_sha256'], model_fingerprint=fingerprint,
                model_nq=int(model.nq), model_nv=int(model.nv), frame_count=count,
                source_frame_count=len(actions), fps=fps, panel_width=args.width, panel_height=args.height,
                replay_mode='full saved scene qpos/qvel + mj_forward; paired action.wbc target pose',
                physics_steps=0, interpolation=False, frame_skipping=False,
                faithful_dynamic_action_resimulation=False,
                limitation='The saved dataset lacks complete 500 Hz PD command/controller history; the right panel shows target kinematics, not resimulated behavior.',
                max_measured_assignment_error=measured_error, max_target_assignment_error_rad=target_error,
                max_nonrobot_joint_or_root_assignment_error=object_root_error,
                max_scene_vs_exported_observation_joint_delta_rad=scene_observation_delta,
                max_measured_adjacent_joint_delta_rad=qpos_max_step,
                max_target_adjacent_joint_delta_rad=action_max_step,
                native_time_first_s=native_times[0], native_time_last_s=native_times[-1],
                native_dt_min_s=float(time_deltas.min()) if len(time_deltas) else None,
                native_dt_max_s=float(time_deltas.max()) if len(time_deltas) else None,
                native_duplicate_time_count=int(np.sum(time_deltas == 0)),
                native_duplicate_sequence_count=duplicate_sequence_count,
                ordered_rendered_state_hashes_sha256=ordered_hash.hexdigest(),
                isolated_scene=bool(args.isolate_scene), hidden_geoms=hidden,
                diagnostic_visual_optimization=diagnostic_visual_optimization,
                camera=dict(lookat=camera.lookat.tolist(), distance=camera.distance,
                            azimuth=camera.azimuth, elevation=camera.elevation, fixed_per_episode=True),
                joint_mapping={name:dict(model_joint=model.joint(j).name,qpos_index=int(q))
                               for name,j,q in zip(names,joint_ids,qids)},
                video=str(destination), video_sha256=sha256(destination), video_probe=video_probe,
                elapsed_s=time.monotonic()-started)
            atomic_json(args.output_dir/f'episode_{episode:06d}.json', report)
            summary.append(report)
            print(f'REPLAY_DONE episode={episode:06d} frames={count} elapsed={report["elapsed_s"]:.1f}s', flush=True)
    finally:
        renderer.close()
        env.close()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--episodes', default='all', help='Comma-separated global episodes, or all')
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--width', type=int, default=480, help='Width of each of two panels')
    parser.add_argument('--height', type=int, default=360)
    parser.add_argument('--isolate-scene', action='store_true', help='Display only robot, carton, and floors')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--worker-batch', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--worker-episodes', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.dataset = args.dataset.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.width < 320 or args.height < 240 or args.width % 2 or args.height % 2:
        parser.error('Panel dimensions must be even and at least 320x240')
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive')
    if args.worker_batch:
        args.worker_batch = args.worker_batch.resolve()
        render_worker(args)
        return
    if args.output_dir.exists() and not args.resume:
        raise FileExistsError('Choose a new output directory or use --resume: ' + str(args.output_dir))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    info = read_json(args.dataset/'meta/info.json')
    selected = selected_episodes(args.episodes, int(info['total_episodes']))
    sources = [json.loads(line) for line in (args.dataset/'meta/episode_sources.jsonl').read_text().splitlines() if line.strip()]
    by_batch = {}
    for source in sources:
        if int(source['episode_index']) in selected:
            by_batch.setdefault(source['batch'], []).append(int(source['episode_index']))
    if sorted(x for values in by_batch.values() for x in values) != sorted(selected):
        raise ValueError('Merged source mapping does not cover selected episodes')
    started = time.monotonic()
    job = dict(status='running', dataset=str(args.dataset), episodes=selected,
               helper_sha256=sha256(__file__), physics_steps=0, max_frames=args.max_frames,
               width=args.width, height=args.height, isolate_scene=args.isolate_scene)
    atomic_json(args.output_dir/'job.json', job)
    from render_H01_clean_batches import source_command
    try:
        for batch_relative, episodes in by_batch.items():
            batch = args.dataset/batch_relative
            # Preserve exact captured-source overlays produced by the existing
            # historical-source resolver; replace only its final entrypoint.
            base = source_command(batch, [])
            if base[-3:] != ['bash', str(HERE/'run_g1_local_render.sh'), str(batch)]:
                raise ValueError('Unexpected historical source command shape')
            command = base[:-3] + [sys.executable, '-u', str(Path(__file__).resolve()),
                '--dataset', str(args.dataset), '--output-dir', str(args.output_dir),
                '--worker-batch', str(batch), '--worker-episodes', ','.join(map(str, episodes)),
                '--width', str(args.width), '--height', str(args.height)]
            if args.max_frames is not None:
                command += ['--max-frames', str(args.max_frames)]
            if args.isolate_scene:
                command += ['--isolate-scene']
            if args.resume:
                command += ['--resume']
            print('REPLAY_BATCH ' + batch_relative + ' episodes=' + ','.join(map(str, episodes)), flush=True)
            subprocess.run(command, check=True)
        reports = [read_json(args.output_dir/f'episode_{episode:06d}.json') for episode in selected]
        job.update(status='complete', replayed_episodes=len(reports),
                   replayed_frames=sum(r['frame_count'] for r in reports),
                   videos=[r['video'] for r in reports], elapsed_s=time.monotonic()-started)
        atomic_json(args.output_dir/'job.json', job)
    except BaseException as exc:
        job.update(status='failed', reason=f'{type(exc).__name__}: {exc}', elapsed_s=time.monotonic()-started)
        atomic_json(args.output_dir/'job.json', job)
        raise


if __name__ == '__main__':
    main()
