"""Read-only MuJoCo camera mirror; never advances physics or controls."""
import argparse
import io
import json
import os
from pathlib import Path
import socket
import sys
import time

from g1_scene_appearance import add_appearance_argument, apply_mujoco as apply_scene_appearance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--humanoidbench-root', type=Path, required=True)
    p.add_argument('--scene', required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--factory-background-physics', choices=('task_selective', 'fixed', 'full'), default='task_selective')
    p.add_argument('--state-fd', type=int, required=True)
    p.add_argument('--return-images-fd', type=int, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--render-hz', type=float, default=30)
    p.add_argument('--capture-camera-fps', type=float, default=20)
    p.add_argument('--capture-wrist-cameras', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--headless', action='store_true')
    add_appearance_argument(p)
    args = p.parse_args()
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    sys.path.insert(0, str(args.humanoidbench_root))
    import mujoco
    from PIL import Image
    from humanoidbench.env import SceneEnv
    from g1_humanoidbench_tasks import configure
    from g1_humanoidbench_bridge import decode_state, recv_latest
    from g1_humanoidbench_cameras import RESOLUTION, camera_rigs, world_camera, set_mujoco_camera, camera_fovy
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    from g1_humanoidbench_stream import send_images
    from g1_humanoidbench_visibility import hidden_floor_visual_ids, hide_mujoco_visuals
    from g1_humanoidbench_scanner_visual import ScannerRayVisual

    state = socket.socket(fileno=args.state_fd)
    output = socket.socket(fileno=args.return_images_fd)
    output.settimeout(2)
    env = renderer = None
    report = dict(renderer='MuJoCo', physics_steps=0, image_groups=0, status='failed')

    def reply(**message):
        try:
            state.send(json.dumps(message).encode(), socket.MSG_DONTWAIT)
        except BlockingIOError:
            pass

    try:
        env = SceneEnv(args.scene, robot=True, task=args.task)
        configure(env, factory_background_physics=args.factory_background_physics)
        attach_camera_mounts(env, appearance_profile=getattr(args, 'appearance_profile', 'original'))
        report['scene_appearance'] = apply_scene_appearance(
            env, getattr(args, 'appearance_profile', 'original'))
        hidden_floor = hidden_floor_visual_ids(env.model, args.scene)
        report['hidden_floor_visuals'] = [env.model.geom(gid).name for gid in sorted(hidden_floor)]
        report['physics_profile'] = env.task.get('physics_profile', {'factory_background_physics': 'not_applicable'})
        scanner_ray = ScannerRayVisual(env)
        renderer = mujoco.Renderer(env.model, height=RESOLUTION[1], width=RESOLUTION[0])
        option = mujoco.MjvOption()
        option.geomgroup[:] = 1
        option.geomgroup[2] = option.geomgroup[5] = 0
        option.sitegroup[:] = 0
        rigs = camera_rigs(args.capture_wrist_cameras, scene=args.scene, task=args.task)
        last_state = time.monotonic()
        ready = False
        last_heartbeat = -float('inf')
        while True:
            started = time.monotonic()
            raw = recv_latest(state)
            if raw is None:
                if started-last_heartbeat >= .2:
                    reply(heartbeat=True, image_groups=report['image_groups'])
                    last_heartbeat = started
                if started-last_state > 180:
                    raise RuntimeError('No MuJoCo camera state for 180 seconds')
                time.sleep(.005)
                continue
            packet = decode_state(raw, env)
            last_state = started
            if packet['status'] in ('stopped', 'failed'):
                break
            mujoco.mj_forward(env.model, env.data)
            for erased, geoms, initial in zip(env.whiteboard.erased, env.whiteboard.geoms, env.whiteboard.initial):
                env.model.geom_rgba[geoms] = initial
                if erased:
                    env.model.geom_rgba[geoms, 3] = 0
            images = {}
            for name, rig in rigs.items():
                renderer.update_scene(env.data, scene_option=option)
                hide_mujoco_visuals(renderer.scene, hidden_floor)
                scanner_ray.append_to_scene(renderer.scene)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = False
                set_mujoco_camera(renderer.scene, *world_camera(env.model, env.data, rig),
                                  fovy=camera_fovy(name, scene=args.scene, task=args.task))
                rgb = renderer.render()
                buffer = io.BytesIO()
                Image.fromarray(rgb).save(buffer, format='JPEG', quality=85)
                images[name] = buffer.getvalue()
            send_images(output, dict(packet, renderer='MuJoCo'), images)
            report['image_groups'] += 1
            if not ready:
                for name, jpeg in images.items():
                    (args.output_dir/f'mujoco_{name}_first.jpg').write_bytes(jpeg)
                reply(ready=True)
                ready = True
            reply(heartbeat=True, sequence=packet['sequence'], image_groups=report['image_groups'])
            time.sleep(max(0, 1/args.capture_camera_fps-(time.monotonic()-started)))
        report['status'] = 'ok'
    except BaseException as exc:
        report['error'] = str(exc)
        reply(error=str(exc))
        raise
    finally:
        (args.output_dir/'mujoco_cameras_report.json').write_text(json.dumps(report, indent=2))
        if renderer:
            renderer.close()
        if env:
            env.close()
        state.close()
        output.close()


if __name__ == '__main__':
    main()
