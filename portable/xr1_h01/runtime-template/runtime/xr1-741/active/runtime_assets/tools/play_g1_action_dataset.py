#!/usr/bin/env python3
"""Execute saved action.wbc joint targets in free-root MuJoCo physics.

Only reset loads a recorded state. Every subsequent state comes from env.step().
The 50 Hz targets are an approximate open-loop reconstruction: capture does not
store exact command timing, original gains, warmstart or internal servo history.
"""
import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
from play_g1_scene_dataset import read, load_recording


def load_gains(root, body_names):
    import numpy as np
    path = root/'gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp'
    source = path.read_text()
    values = {}

    def expression(text):
        tree = ast.parse(text, mode='eval')
        allowed = (ast.Expression, ast.Constant, ast.Name, ast.Load, ast.BinOp,
                   ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd)
        if any(not isinstance(node, allowed) for node in ast.walk(tree)):
            raise ValueError('Unexpected gain expression')
        return eval(compile(tree, str(path), 'eval'), {'__builtins__': {}}, values)

    for name, expr in re.findall(r'const double (\w+)\s*=\s*([^;]+);', source):
        values[name] = expression(expr)
    arrays = {}
    for key in ('kps', 'kds'):
        body = re.search(r'const std::array<float, 29> '+key+r'\s*=\s*\{(.*?)\};', source, re.S).group(1)
        names = [re.search(r'//\s*(\w+_joint)', line).group(1)
                 for line in body.splitlines() if '//' in line]
        if names != body_names:
            raise ValueError('Gain joint order differs from adapter')
        expressions = [line.split('//')[0].strip().rstrip(',') for line in body.splitlines()]
        arrays[key] = np.asarray([expression(x) for x in expressions if x], dtype=np.float32).astype(float)
        if arrays[key].shape != (29,) or not np.isfinite(arrays[key]).all():
            raise ValueError('Invalid gains')
    return arrays, dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--episode', type=int, default=0)
    parser.add_argument('--path-map', type=Path, required=True)
    parser.add_argument('--alternate-path-map', type=Path, action='append', default=[])
    parser.add_argument('--sonic-root', type=Path, default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--video', action='store_true', help='Record simulated task view to replay.mp4')
    args = parser.parse_args()
    dataset = args.dataset.resolve(strict=True)
    info = read(dataset/'meta/info.json')
    total = int(info['total_episodes'])
    if not 0 <= args.episode < total:
        parser.error('Episode index outside dataset')
    sources = {int(row['episode_index']): row for row in map(json.loads,
               (dataset/'meta/episode_sources.jsonl').read_text().splitlines())}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    saved, snapshots, packets = load_recording(dataset, args.episode, sources)
    manifest = saved['manifest']
    from g1_render_paths import load_path_map, install_runtime
    mapper = load_path_map(args.path_map)
    mapper.verify_manifest(manifest)
    sys.path.insert(0, str(mapper.resolve(HERE)))
    install_runtime(mapper, manifest, work_dir=args.output_dir/'mapped_runtime')
    import mujoco
    import numpy as np
    import pyarrow.parquet as pq
    from humanoidbench.env import SceneEnv
    from g1_humanoidbench_tasks import configure
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    from g1_scene_appearance import apply_mujoco
    from g1_scene_recording import validate_manifest
    from g1_humanoidbench_bridge import SonicAdapter, BODY_NAMES, HAND_NAMES, decode_state
    env = SceneEnv(manifest['scene'], robot=True, task=manifest['task'])
    configure(env, factory_background_physics=manifest['factory_background_physics'])
    attach_camera_mounts(env, appearance_profile=saved['appearance_profile'])
    apply_mujoco(env, saved['appearance_profile'])
    validate_manifest(manifest, env=env, verify_files=False)
    # Validate the archived scene before installing the capture's motor adapter.
    # Use archived, hash-verified motor XML; the gain header was not archived.
    adapter = SonicAdapter(env, mapper.resolve(Path(manifest['sonic_root'])))
    gains, gain_source = load_gains(args.sonic_root, BODY_NAMES)
    names = BODY_NAMES+HAND_NAMES
    recorded_names = info['features']['action.wbc']['names']
    if len(recorded_names) != 43 or set(recorded_names) != set(names):
        raise ValueError('Invalid action joint names')
    remap = [recorded_names.index(name) for name in names]
    parquet = dataset/info['data_path'].format(episode_chunk=args.episode//info['chunks_size'], episode_index=args.episode)
    table = pq.read_table(parquet, columns=['action.wbc'])
    actions = np.asarray(table['action.wbc'].to_pylist(), dtype=float)[:, remap]
    if actions.shape != (len(packets), 43) or not np.isfinite(actions).all():
        raise ValueError('Invalid action shape/count/values')
    fps, dt = float(saved['fps']), float(env.model.opt.timestep)
    substeps = round(1/fps/dt)
    if not np.isclose(substeps*dt, 1/fps, atol=1e-10):
        raise ValueError('Control interval is not an integer number of physics steps')
    command = np.zeros(219)
    motors = command[:215].reshape(43, 5)
    motors[:29, 2], motors[:29, 3] = gains['kps'], gains['kds']
    index = steps = loops = 0
    initial_time = 0.
    paused, speed, balance_loss = False, 1., None
    stopped = None
    wrapper = panel = renderer = writer = camera_source = None
    trace = []
    original_alpha = env.model.geom_rgba[:, 3].copy()

    def reset():
        nonlocal index, steps, balance_loss, stopped, initial_time, trace
        mujoco.mj_resetData(env.model, env.data)
        env.magnet.previous[:] = 0
        env.magnet.previous_drag[:] = 0
        env.whiteboard.reset(env.model)
        decode_state(packets[0], env)
        env.layout_deleted = set(snapshots[0]['layout_deleted'])
        env.model.geom_rgba[:, 3] = original_alpha
        env.model.geom_rgba[np.isin(env.model.geom_bodyid, list(env.layout_deleted)), 3] = 0
        env.data.ctrl[:] = 0
        env.data.qacc_warmstart[:] = 0
        mujoco.mj_forward(env.model, env.data)
        adapter.hand_targets[:] = env.data.qpos[adapter.qa[29:]]
        initial_time = float(env.data.time)
        index = steps = 0
        balance_loss = stopped = None
        trace = [env.data.qpos.copy()]

    def status():
        value = dict(dataset=str(dataset), episode_index=args.episode, total_episodes=total,
            action_frame_index=index, action_frame_count=len(actions), physics_steps=steps,
            physics_timestep_s=dt, steps_per_action=substeps,
            simulated_duration_s=float(env.data.time-initial_time), paused=paused, speed=speed,
            loops=loops, mode='action.wbc -> motor PD/hand servo -> env.step',
            recorded_state_used='initialization/reset only', physics_stepped=steps>0,
            policy_executed=False, camera_source='current simulated state',
            scene_fingerprint_verified=True, archived_sources_verified=True,
            action_joint_names_remapped=True, gain_source=gain_source,
            first_balance_loss=balance_loss, stop_reason=stopped,
            limitations='Approximate open-loop replay: original command timing, per-command gains and internal servo history were not recorded; installed gains are used.',
            controls='Space pause; Right one action; R restart; N/P episode; +/- speed; 1 overview; 2 task view; Esc close')
        temporary = args.output_dir/'status.tmp'
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
        temporary.replace(args.output_dir/'status.json')
        return value

    def advance():
        nonlocal index, steps, balance_loss, stopped
        motors[:, 0] = actions[index]
        for _ in range(substeps):
            adapter.apply_command(command)
            env.step()
            steps += 1
            if not all(np.isfinite(x).all() for x in (env.data.qpos, env.data.qvel)) or any(w.number for w in env.data.warning):
                stopped = 'Nonfinite state or MuJoCo numerical warning'
                break
            try:
                adapter.check()
            except RuntimeError as exc:
                if 'lost balance' not in str(exc):
                    raise
                if balance_loss is None:
                    balance_loss = dict(action_frame=index, elapsed_s=float(env.data.time-initial_time))
        mujoco.mj_kinematics(env.model, env.data)
        index += 1
        trace.append(env.data.qpos.copy())

    try:
        reset()
        if not args.headless:
            import glfw
            from g1_humanoidbench_cameras import camera_rigs, world_camera, set_mujoco_camera, camera_fovy
            from g1_humanoidbench_visibility import hidden_floor_visual_ids, hide_mujoco_visuals

            class SimCameras:
                def __init__(self):
                    self.renderer = mujoco.Renderer(env.model, height=480, width=640)
                    self.option = mujoco.MjvOption()
                    self.option.geomgroup[:] = 1
                    self.option.geomgroup[2] = self.option.geomgroup[5] = 0
                    self.option.sitegroup[:] = 0
                    self.hidden = hidden_floor_visual_ids(env.model, env.scene)

                @property
                def latest_images(self):
                    images = {}
                    for name, rig in camera_rigs(True).items():
                        self.renderer.update_scene(env.data, scene_option=self.option)
                        hide_mujoco_visuals(self.renderer.scene, self.hidden)
                        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = False
                        set_mujoco_camera(self.renderer.scene, *world_camera(env.model, env.data, rig), fovy=camera_fovy(name))
                        images[name] = self.renderer.render()
                    return images

                def close(self):
                    self.renderer.close()

            # Frozen capture modules remain loaded; desktop-only UI uses its
            # installed tactile layout, not the incomplete render-only archive.
            sys.path.insert(0, str(HERE))
            from g1_humanoidbench_viewer import MuJoCoTeleopViewer
            from g1_camera_preview import CameraPreviewPanel
            ui_args = SimpleNamespace(scene=env.scene, task=manifest['task'], teleop_source='external',
                camera_mode='live', camera_preview=False, capture_camera_fps=int(fps), capture_wrist_cameras=True)
            wrapper = MuJoCoTeleopViewer(env, ui_args)
            viewer = wrapper.viewer
            glfw.set_window_title(viewer.window, f'ACTION REPLAY | {manifest["task"]} | episode {args.episode+1}/{total}')
            viewer.help_text = ('ACTION REPLAY | saved 43 joint targets -> live physics | approximate open loop\n'
                'Space: pause | Right: single action | R: restart | N/P: episode | +/-: speed\n'
                '1: overview | 2: task view | Mouse: orbit/pan/zoom | Esc: close\n'
                'Right panel: CURRENT SIMULATION cameras')
            camera_source = SimCameras()
            panel = CameraPreviewPanel(viewer, image_source=camera_source)
            panel.source = 'mujoco_live'
            panel.status = 'LIVE SIM | ACTION REPLAY'
        if args.video:
            import cv2
            renderer = mujoco.Renderer(env.model, height=480, width=640)
            option = mujoco.MjvOption()
            option.geomgroup[0] = 0
            camera = env.camera('overview', aspect=640/480)
            if wrapper:
                camera = wrapper.viewer.cam
            else:
                from humanoidbench.execution.camera import choose, ignore_robot_for_rays
                groups = env.model.geom_group.copy()
                try:
                    ignore_robot_for_rays(env)
                    eye, target = choose(env)
                except RuntimeError:
                    target = env.data.xpos[adapter.pelvis]+[0, 0, .15]
                    eye = target+[-1.5, -1.5, 1.5]
                finally:
                    env.model.geom_group[:] = groups
                delta = np.asarray(eye)-np.asarray(target)
                camera.lookat[:] = target
                camera.distance = np.linalg.norm(delta)
                camera.azimuth = 180+np.degrees(np.arctan2(delta[1], delta[0]))
                camera.elevation = -np.degrees(np.arctan2(delta[2], np.linalg.norm(delta[:2])))
            writer = cv2.VideoWriter(str(args.output_dir/'replay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps/2, (640, 480))
            if not writer.isOpened():
                raise RuntimeError('Cannot create replay video')
        print('ACTION_REPLAY_READY', json.dumps(status()), flush=True)
        next_action = time.monotonic()
        last_status = 0.
        while args.headless or viewer.is_running():
            single = False
            if wrapper:
                for key in wrapper.keys[:]:
                    if key == glfw.KEY_ESCAPE:
                        return
                    if key == glfw.KEY_SPACE:
                        paused = not paused
                    elif key == glfw.KEY_RIGHT:
                        paused = True
                        single = True
                    elif key == glfw.KEY_R:
                        reset()
                    elif key in (glfw.KEY_N, glfw.KEY_P):
                        new = (args.episode+(1 if key == glfw.KEY_N else -1)) % total
                        new_saved, _, _ = load_recording(dataset, new, sources)
                        candidates = [args.path_map, *args.alternate_path_map]
                        selected = next((p for p in candidates if read(p.parent/'original_capture_manifest.json')['model_fingerprint'] == new_saved['manifest']['model_fingerprint']), None)
                        if selected is None:
                            raise ValueError('No archived assets matching selected episode')
                        command_line = [sys.executable, str(Path(__file__).resolve()), str(dataset),
                            '--episode', str(new), '--path-map', str(selected), '--sonic-root', str(args.sonic_root),
                            '--output-dir', str(args.output_dir.parent/f'actions_episode{new:06d}_{time.time_ns()}')]
                        for candidate in candidates:
                            if candidate != selected:
                                command_line += ['--alternate-path-map', str(candidate)]
                        panel.close(); camera_source.close(); wrapper.close(); env.close()
                        if writer: writer.release()
                        if renderer: renderer.close()
                        os.execv(sys.executable, command_line)
                    elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
                        speed = min(4., speed*2)
                    elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
                        speed = max(.125, speed/2)
                    elif key == glfw.KEY_2:
                        wrapper.focus()
                    elif key == glfw.KEY_1:
                        camera_view = env.camera('overview')
                        viewer.cam.lookat[:] = camera_view.lookat
                        for attr in ('distance', 'azimuth', 'elevation'):
                            setattr(viewer.cam, attr, getattr(camera_view, attr))
                    next_action = time.monotonic()
                wrapper.keys.clear()
            if (not paused or single) and (args.headless or time.monotonic() >= next_action):
                if index == len(actions):
                    if args.headless:
                        break
                    np.savez_compressed(args.output_dir/'last_loop.npz', qpos=np.asarray(trace), action_target=actions, motor_names=names)
                    loops += 1
                    reset()
                advance()
                next_action = max(next_action+1/fps/speed, time.monotonic()-1/fps/speed)
                if writer and index % 2 == 0 and loops == 0:
                    renderer.update_scene(env.data, camera=camera, scene_option=option)
                    image = renderer.render()
                    writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                    if index == 2:
                        cv2.imwrite(str(args.output_dir/'preview.jpg'), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            if wrapper:
                viewer.status = (f'ACTION REPLAY | episode {args.episode+1}/{total} | action {index}/{len(actions)}\n'
                    f'{env.data.time-initial_time:.2f}s simulated | {speed:g}x | '+('PAUSED' if paused else 'PLAYING')+
                    (' | BALANCE LOST' if balance_loss else ''))
                viewer.sync()
            if time.monotonic()-last_status > 1:
                status()
                last_status = time.monotonic()
            if stopped or (args.max_frames and index >= args.max_frames):
                break
            if not args.headless:
                time.sleep(.001)
        np.savez_compressed(args.output_dir/'sim_trajectory.npz', qpos=np.asarray(trace), action_target=actions, motor_names=names)
        print('ACTION_REPLAY_DONE', json.dumps(status()), flush=True)
    finally:
        if writer: writer.release()
        if renderer: renderer.close()
        if panel: panel.close()
        if camera_source: camera_source.close()
        if wrapper: wrapper.close()
        env.close()


if __name__ == '__main__':
    main()
