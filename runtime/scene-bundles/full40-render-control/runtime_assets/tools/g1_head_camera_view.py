#!/usr/bin/env python3
"""Read-only head camera for a running deferred HumanoidBench teleop session.

Subscribe to published scene snapshots and render locally. No controller,
physics stepping, input commands, or changes to the running session.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


# The existing capture environment owns pyzmq; the simulation environment owns
# MuJoCo. Keep their Python extension modules in their original interpreters.
SUBSCRIBER = r'''
import sys, time, zmq
context = zmq.Context()
subscriber = context.socket(zmq.SUB)
subscriber.setsockopt(zmq.LINGER, 0)
subscriber.setsockopt(zmq.CONFLATE, 1)
subscriber.setsockopt(zmq.SUBSCRIBE, b'dex3_tactile ')
subscriber.connect(sys.argv[1])
period = 1 / float(sys.argv[2])
try:
    while True:
        if subscriber.poll(200):
            raw = subscriber.recv()
            if len(raw) <= 1000000:
                sys.stdout.buffer.write(raw.split(b' ', 1)[1] + b'\n')
                sys.stdout.buffer.flush()
            time.sleep(period)
finally:
    subscriber.close()
    context.term()
'''


class SceneSubscriber:
    def __init__(self, python, endpoint, fps):
        self.latest = None
        self.error = None
        self.process = subprocess.Popen(
            [str(python), '-u', '-c', SUBSCRIBER, endpoint, str(fps)],
            stdout=subprocess.PIPE, stderr=None)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                packet = json.loads(line)
                snapshot = packet.get('scene_snapshot')
                if snapshot is not None:
                    if snapshot['epoch'] != packet['simulation_epoch']:
                        raise ValueError('Scene snapshot epoch mismatch')
                    self.latest = snapshot
            self.error = 'Scene subscriber stopped; check the terminal output.'
        except Exception as exc:
            self.error = str(exc)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.thread.join(timeout=2)
        self.process.stdout.close()


class HeadRenderer:
    def __init__(self):
        self.env = self.renderer = None
        self.identity = self.root = None
        self.manifests = {}
        self.frames = 0

    def _load(self, snapshot):
        from g1_scene_recording import load_manifest, validate_manifest
        digest = snapshot['manifest_sha256']
        if digest not in self.manifests:
            self.manifests[digest] = load_manifest(
                snapshot['manifest_path'], expected_sha256=digest)
        manifest = self.manifests[digest]
        root = str(Path(manifest['humanoidbench_root']).resolve())
        if self.root is not None and root != self.root:
            raise ValueError('HumanoidBench source root changed; reopen this viewer.')
        self.root = root
        sys.path.insert(0, root)
        import mujoco
        from humanoidbench.env import SceneEnv
        from g1_humanoidbench_tasks import configure
        from g1_humanoidbench_camera_mounts import attach_camera_mounts
        from g1_humanoidbench_visibility import hidden_floor_visual_ids
        from g1_scene_appearance import apply_mujoco
        from g1_humanoidbench_cameras import camera_rigs
        from appearance_randomization import snapshot_profile

        self.close()
        self.env = SceneEnv(manifest['scene'], robot=True, task=manifest['task'])
        configure(self.env, factory_background_physics=manifest['factory_background_physics'])
        profile = snapshot_profile(manifest, snapshot)
        attach_camera_mounts(self.env, appearance_profile=profile)
        apply_mujoco(self.env, profile)
        validate_manifest(manifest, env=self.env, verify_files=False)
        self.alpha = self.env.model.geom_rgba[:, 3].copy()
        self.hidden_floor = hidden_floor_visual_ids(self.env.model, self.env.scene)
        self.renderer = mujoco.Renderer(self.env.model, height=480, width=640)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 1
        self.option.geomgroup[2] = self.option.geomgroup[5] = 0
        self.option.sitegroup[:] = 0
        self.identity = (digest, profile)
        self.head_rig = camera_rigs(False, scene=manifest['scene'], task=manifest['task'],
                                    recorded_metadata=manifest['camera_metadata'])['ego_view']
        self.head_fovy = float(manifest['camera_metadata']['ego_view']['fovy_deg'])
        print(f"Head camera connected: {manifest['scene']} / {manifest['task']}", flush=True)

    def render(self, snapshot):
        import mujoco
        import numpy as np
        from g1_scene_recording import decode_scene_snapshot
        from g1_humanoidbench_bridge import decode_state
        from g1_humanoidbench_cameras import world_camera, set_mujoco_camera
        from g1_humanoidbench_visibility import hide_mujoco_visuals

        raw = decode_scene_snapshot(snapshot)
        if self.identity != (snapshot['manifest_sha256'], snapshot['appearance_profile']):
            self._load(snapshot)
        env = self.env
        packet = decode_state(raw, env)
        before = (env.data.time, env.data.qpos.tobytes(), env.data.qvel.tobytes())
        deleted = snapshot['layout_deleted']
        if any(body < 0 or body >= env.model.nbody for body in deleted):
            raise ValueError('Invalid hidden layout body')
        env.layout_deleted = set(deleted)
        env.model.geom_rgba[:, 3] = self.alpha
        if deleted:
            env.model.geom_rgba[np.isin(env.model.geom_bodyid, deleted), 3] = 0
        for erased, geoms, initial in zip(env.whiteboard.erased, env.whiteboard.geoms, env.whiteboard.initial):
            env.model.geom_rgba[geoms] = initial
            if erased:
                env.model.geom_rgba[geoms, 3] = 0
        mujoco.mj_forward(env.model, env.data)
        self.renderer.update_scene(env.data, scene_option=self.option)
        hide_mujoco_visuals(self.renderer.scene, self.hidden_floor)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = False
        set_mujoco_camera(self.renderer.scene,
                         *world_camera(env.model, env.data, self.head_rig),
                         fovy=self.head_fovy)
        rgb = self.renderer.render().copy()
        if before != (env.data.time, env.data.qpos.tobytes(), env.data.qvel.tobytes()):
            raise RuntimeError('Head camera rendering changed generalized state')
        self.frames += 1
        return rgb, packet

    def close(self):
        self.identity = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.env is not None:
            self.env.close()
            self.env = None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', default='tcp://127.0.0.1:15558')
    parser.add_argument('--fps', type=float, default=30)
    parser.add_argument('--subscriber-python', type=Path, default=Path(os.environ.get(
        'SONIC_ROOT', '/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')) / '.venv_data_collection/bin/python')
    parser.add_argument('--headless', action='store_true', help='Render without a window for validation')
    parser.add_argument('--frames', type=int, default=0, help='Exit after this many frames (0: unlimited)')
    parser.add_argument('--timeout', type=float, default=0, help='Exit after this many seconds (0: unlimited)')
    parser.add_argument('--snapshot', type=Path, help='Save the last rendered head image on exit')
    args = parser.parse_args(argv)
    if not 1 <= args.fps <= 30 or args.frames < 0 or args.timeout < 0:
        parser.error('Require 1 <= fps <= 30, frames >= 0 and timeout >= 0')
    if not args.subscriber_python.is_file():
        parser.error(f'Capture Python not found: {args.subscriber_python}')
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    from PIL import Image
    subscriber = SceneSubscriber(args.subscriber_python, args.endpoint, args.fps)
    renderer = HeadRenderer()
    started = time.monotonic()
    last_key = latest_rgb = last_packet = None
    window = None

    def frame():
        nonlocal last_key, latest_rgb, last_packet
        if subscriber.error:
            raise RuntimeError(subscriber.error)
        snapshot = subscriber.latest
        key = None if snapshot is None else (snapshot['manifest_sha256'], snapshot['epoch'], snapshot['sequence'])
        if snapshot is not None and key != last_key:
            latest_rgb, last_packet = renderer.render(snapshot)
            last_key = key
            return True
        return False

    def finished():
        return ((args.frames > 0 and renderer.frames >= args.frames)
                or (args.timeout > 0 and time.monotonic()-started >= args.timeout))

    try:
        if args.headless:
            while not finished():
                tick_started = time.monotonic()
                frame()
                time.sleep(max(0, 1 / args.fps - (time.monotonic()-tick_started)))
        else:
            import tkinter as tk
            from PIL import ImageTk
            window = tk.Tk()
            window.title('G1 head camera | waiting for deferred teleop')
            window.geometry('800x650')
            window.configure(bg='#101821')
            canvas = tk.Label(window, bg='#101821')
            canvas.pack(fill='both', expand=True)
            status = tk.Label(window, text='Waiting for the running teleop scene...',
                              bg='#101821', fg='white', pady=10)
            status.pack(fill='x')
            window.bind('<Escape>', lambda event: window.quit())
            window.protocol('WM_DELETE_WINDOW', window.quit)
            failure = []

            def tick():
                tick_started = time.monotonic()
                try:
                    if frame():
                        image = Image.fromarray(latest_rgb)
                        image.thumbnail((max(1, canvas.winfo_width()), max(1, canvas.winfo_height())))
                        canvas.photo = ImageTk.PhotoImage(image)
                        canvas.configure(image=canvas.photo)
                        window.title(f'G1 head camera | {renderer.env.scene} / {renderer.env.task["id"]}')
                    if last_packet:
                        age = max(0, time.time()-last_packet['source_unix_s'])
                        text = last_packet['status'] if age < 1 else 'waiting for fresh state'
                        status.configure(text=f'Head camera | {text} | age {age:.1f}s | Esc: close')
                    if finished():
                        window.quit()
                    else:
                        remaining_ms = 1000 * (1 / args.fps - (time.monotonic()-tick_started))
                        window.after(max(1, round(remaining_ms)), tick)
                except Exception as exc:
                    failure.append(exc)
                    window.quit()

            window.after(0, tick)
            window.mainloop()
            if failure:
                raise failure[0]
        if args.frames and renderer.frames < args.frames:
            raise RuntimeError(f'Only received {renderer.frames}/{args.frames} requested frames')
        if args.snapshot and latest_rgb is not None:
            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(latest_rgb).save(args.snapshot)
        print(json.dumps({'frames': renderer.frames, 'physics_steps': 0,
                          'state_unchanged': True, 'camera': 'ego_view'}), flush=True)
    finally:
        subscriber.close()
        renderer.close()
        if window is not None:
            window.destroy()


if __name__ == '__main__':
    main()
