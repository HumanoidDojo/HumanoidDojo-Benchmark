#!/usr/bin/env python3
"""Interactive full-scene state replay with frame-aligned recorded camera RGB.

Replays sealed qpos/qvel snapshots using mj_forward only, with recorded floating
base and object motion. Does not integrate physics, run a policy or score a task.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import time

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def load_recording(dataset, episode, sources):
    from g1_deferred_episode import validate_saved_episode
    from g1_scene_recording import decode_scene_snapshot
    source = sources[episode]
    batch = (dataset/source['batch']).resolve()
    if not batch.is_relative_to(dataset):
        raise ValueError('Batch escapes dataset')
    saved = validate_saved_episode(batch, int(source['batch_episode_index']), verify_sources=False)
    sidecar = dataset/'scene_state'/f'episode_{episode:06d}.jsonl'
    raw = sidecar.read_bytes()
    if sha256(raw).hexdigest() != saved['sidecar_sha256']:
        raise ValueError('Merged scene states differ from sealed source')
    snapshots, packets = [], []
    for index, line in enumerate(raw.splitlines()):
        row = json.loads(line)
        if row['frame_index'] != index or row['snapshot']['manifest_sha256'] != source['manifest_sha256']:
            raise ValueError('Frame order or manifest binding mismatch')
        snapshots.append(row['snapshot'])
        packets.append(decode_scene_snapshot(row['snapshot']))
    if len(packets) != saved['frame_count']:
        raise ValueError('Scene-state count mismatch')
    return saved, snapshots, packets


class Cameras:
    def __init__(self, dataset, info, episode, names):
        import cv2
        self.cv2, self.latest_images, self.captures = cv2, {}, {}
        self.previous = None
        for name in names:
            path = dataset/info['video_path'].format(episode_chunk=episode//int(info['chunks_size']),
                episode_index=episode, video_key='observation.images.'+name)
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                self.close()
                raise ValueError('Cannot open recorded camera '+str(path))
            self.captures[name] = cap

    def frame(self, index):
        if index == self.previous:
            return
        images = {}
        for name, cap in self.captures.items():
            if self.previous is None or index != self.previous+1:
                cap.set(self.cv2.CAP_PROP_POS_FRAMES, index)
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f'Cannot decode {name} frame {index}')
            images[name] = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
        self.latest_images, self.previous = images, index

    def close(self):
        for cap in self.captures.values():
            cap.release()
        self.captures.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--episode', default=0, type=int)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--no-camera-preview', action='store_true',
                        help='Show only the 3D trajectory without opening recorded videos')
    parser.add_argument('--path-map', type=Path, help='Archived capture assets and source root mapping')
    parser.add_argument('--alternate-path-map', type=Path, action='append', default=[],
                        help='Additional frozen model versions for other recorded episodes')
    args = parser.parse_args()
    dataset = args.dataset.resolve(strict=True)
    info = read(dataset/'meta/info.json')
    total = int(info['total_episodes'])
    if not 0 <= args.episode < total:
        parser.error('Episode index outside dataset')
    sources = {int(row['episode_index']): row for row in
               (json.loads(line) for line in (dataset/'meta/episode_sources.jsonl').read_text().splitlines() if line)}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    episode = args.episode
    saved, snapshots, packets = load_recording(dataset, episode, sources)
    manifest = saved['manifest']
    if args.path_map:
        from g1_render_paths import load_path_map, install_runtime
        mapper = load_path_map(args.path_map)
        mapper.verify_manifest(manifest)
        sys.path.insert(0, str(mapper.resolve(HERE)))
        install_runtime(mapper, manifest, work_dir=args.output_dir/'mapped_runtime')
    else:
        sys.path.insert(0, manifest['humanoidbench_root'])
    import glfw
    import mujoco
    import numpy as np
    from humanoidbench.env import SceneEnv
    from g1_humanoidbench_tasks import configure
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    from g1_scene_appearance import apply_mujoco
    from g1_scene_recording import validate_manifest
    from g1_humanoidbench_bridge import decode_state

    print('Loading recorded scene:', manifest['scene'],manifest['task'],flush=True)
    env = SceneEnv(manifest['scene'], robot=True, task=manifest['task'])
    configure(env, factory_background_physics=manifest['factory_background_physics'])
    attach_camera_mounts(env, appearance_profile=saved['appearance_profile'])
    apply_mujoco(env, saved['appearance_profile'])
    validate_manifest(manifest, env=env, verify_files=False)
    # The frozen package contains render assets, while interactive display
    # widgets (e.g. tactile layout) use the installed desktop implementation.
    # Keep already-loaded capture/model modules frozen; only UI imports follow.
    sys.path.insert(0, str(HERE))
    from g1_humanoidbench_viewer import MuJoCoTeleopViewer
    from g1_camera_preview import CameraPreviewPanel
    original_alpha = env.model.geom_rgba[:,3].copy()
    wrapper = cameras = panel = None
    index, paused, speed = 0, False, 1.
    anchor = time.monotonic()
    anchor_index = 0
    last_status = 0.
    assignment_error = 0.
    loops = 0

    def assign(i):
        nonlocal assignment_error
        decode_state(packets[i],env)
        expected = env.data.qpos.copy()
        env.model.geom_rgba[:,3] = original_alpha
        deleted = snapshots[i]['layout_deleted']
        if any(body >= env.model.nbody for body in deleted):
            raise ValueError('Invalid deleted body index')
        if deleted:
            env.model.geom_rgba[np.isin(env.model.geom_bodyid,deleted),3] = 0
        mujoco.mj_forward(env.model, env.data)
        assignment_error = max(assignment_error,float(np.max(np.abs(env.data.qpos-expected))))

    def bind_cameras():
        nonlocal cameras,panel
        if args.no_camera_preview:
            return
        cameras = Cameras(dataset,info,episode,manifest['camera_names'])
        cameras.frame(index)
        panel = CameraPreviewPanel(wrapper.viewer,image_source=cameras)
        panel.status = 'RECORDED RGB | SAME FRAME'

    def status():
        value = dict(dataset=str(dataset), task=manifest['task'], episode_index=episode,
            total_episodes=total, frame_index=index, frame_count=len(packets),
            fps=saved['fps'], playback_seconds=index/saved['fps'], speed=speed, paused=paused,
            loops=loops, mode='recorded full-scene qpos/qvel + mj_forward', physics_stepped=False,
            policy_executed=False, camera_frames_aligned=not args.no_camera_preview,
            recorded_video_playback=not args.no_camera_preview, scene_fingerprint_verified=True,
            sidecar_sha256=saved['sidecar_sha256'], max_qpos_assignment_error=assignment_error,
            source_file_hashes_checked=bool(args.path_map),
            path_map=str(args.path_map) if args.path_map else None,
            source_validation='Sealed episode/manifest hashes and compiled topology/assets fingerprint verified; archived source files verified when a path map is supplied',
            controls='Space pause/resume; N/P next/previous episode; arrows frame step; R restart; +/- speed; 1 overview; 2 focus; Esc close')
        tmp=args.output_dir/'status.tmp'
        tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
        tmp.replace(args.output_dir/'status.json')
        return value

    try:
        assign(0)
        ui_args=SimpleNamespace(scene=env.scene,task=manifest['task'],teleop_source='external',
             camera_mode='live',camera_preview=False,capture_camera_fps=int(info['fps']),capture_wrist_cameras=True)
        wrapper=MuJoCoTeleopViewer(env,ui_args)
        viewer=wrapper.viewer
        glfw.set_window_title(viewer.window, f'RECORDED TRAJECTORY | {manifest["task"]} | {dataset.name}')
        viewer.help_text=('RECORDED DEMONSTRATION | full scene state | no policy / physics integration\n'
             'Space: pause/resume | N/P: next/previous episode | Left/Right: one frame\n'
             'R: restart | +/-: speed | 1: overview | 2: focus | Esc: close\n'
             'Mouse: orbit/pan/zoom | '+('3D TRAJECTORY ONLY' if args.no_camera_preview else 'Right panel: frame-aligned recorded cameras'))
        bind_cameras()
        anchor=time.monotonic()
        print('REPLAY_READY',json.dumps(status()),flush=True)
        while viewer.is_running():
            started=time.monotonic()
            for key in wrapper.keys[:]:
                if key==glfw.KEY_SPACE:
                    paused=not paused
                elif key in (glfw.KEY_N,glfw.KEY_P):
                    new=(episode+(1 if key==glfw.KEY_N else -1))%total
                    new_saved,new_snapshots,new_packets=load_recording(dataset,new,sources)
                    if new_saved['manifest']['model_fingerprint']!=manifest['model_fingerprint'] or new_saved['appearance_profile']!=saved['appearance_profile']:
                        candidates=[p for p in [args.path_map,*args.alternate_path_map] if p]
                        selected=None
                        for candidate in candidates:
                            metadata=candidate.parent/'original_capture_manifest.json'
                            if metadata.is_file() and read(metadata)['model_fingerprint']==new_saved['manifest']['model_fingerprint']:
                                selected=candidate
                                break
                        if selected is None:
                            raise ValueError('No archived model package for selected episode')
                        # Capture packages must be loaded in a fresh interpreter:
                        # never reuse cached modules/model IDs from another model.
                        command=[sys.executable,str(Path(__file__).resolve()),str(dataset),
                            '--episode',str(new),'--path-map',str(selected),
                            '--output-dir',str(args.output_dir.parent/f'{dataset.name}_episode{new:06d}_{time.time_ns()}')]
                        for candidate in candidates:
                            if candidate!=selected:command+=['--alternate-path-map',str(candidate)]
                        if args.no_camera_preview:command+=['--no-camera-preview']
                        if panel:panel.close()
                        if cameras:cameras.close()
                        wrapper.close();env.close()
                        os.execv(sys.executable,command)
                    if panel:panel.close()
                    if cameras:cameras.close()
                    episode,saved,snapshots,packets=new,new_saved,new_snapshots,new_packets
                    index=0;loops=0;assign(0);wrapper.focus();bind_cameras()
                elif key in (glfw.KEY_LEFT,glfw.KEY_RIGHT):
                    paused=True;index=max(0,min(len(packets)-1,index+(1 if key==glfw.KEY_RIGHT else -1)))
                elif key==glfw.KEY_R:
                    index=0
                elif key in (glfw.KEY_EQUAL,glfw.KEY_KP_ADD):
                    speed=min(4.,speed*2)
                elif key in (glfw.KEY_MINUS,glfw.KEY_KP_SUBTRACT):
                    speed=max(.125,speed/2)
                elif key==glfw.KEY_1:
                    cam=env.camera('overview')
                    viewer.cam.lookat[:]=cam.lookat
                    for attr in ('distance','azimuth','elevation'):setattr(viewer.cam,attr,getattr(cam,attr))
                elif key==glfw.KEY_2:
                    wrapper.focus()
                anchor,anchor_index=time.monotonic(),index
            wrapper.keys.clear()
            if not paused:
                index=anchor_index+int((time.monotonic()-anchor)*float(saved['fps'])*speed)
                if index>=len(packets):
                    loops+=1;index=0;anchor_index=0;anchor=time.monotonic()
            assign(index)
            if cameras:cameras.frame(index)
            viewer.status=(f'RECORDED {manifest["task"]} | episode {episode+1}/{total} | frame {index+1}/{len(packets)}\n'
                f'{index/saved["fps"]:.2f}s / {len(packets)/saved["fps"]:.2f}s | {speed:g}x | '+('PAUSED' if paused else 'PLAYING'))
            viewer.sync()
            if time.monotonic()-last_status>1:
                status();last_status=time.monotonic()
            time.sleep(max(0.,1/float(saved['fps'])-(time.monotonic()-started)))
    finally:
        if panel:panel.close()
        if cameras:cameras.close()
        if wrapper:wrapper.close()
        env.close()


if __name__=='__main__':
    main()
