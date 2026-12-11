"""Capture one genuine reference PathTracing frame; never certify a rollout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from core import read, write, sha
from execution import identity, stop_processes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request', type=Path, required=True, help='Completed native preflight request')
    p.add_argument('--isaac-python', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--wall-timeout', type=float, default=1200)
    args = p.parse_args()
    args.request = args.request.expanduser().absolute()
    args.output = args.output.expanduser().absolute()
    args.isaac_python = args.isaac_python.expanduser().absolute()
    args.output.mkdir(parents=True, exist_ok=False)
    request = read(args.request)
    config = read(request['capture_config'])
    sys.path[:0] = [request['service_dir'], config['batch_dir'], config['scoring_dir'],
                    config['humanoidbench_dir'], config['controller_dir']]
    short = Path(tempfile.mkdtemp(prefix='dojo-frame-'))
    request.update(render_socket=str(short/'figure.sock'), renderer_output=str(args.output/'renderer'))
    write(args.output/'request.json', request)
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA='YES', MUJOCO_GL='disable',
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', XDG_CACHE_HOME=str(args.output/'cache'))
    for key in ('PYTHONPATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'PYOPENGL_PLATFORM'):
        env.pop(key, None)
    cmd = [str(args.isaac_python), '-I', '-B', str(HERE/'renderer_worker.py'),
           '--request', str(args.output/'request.json')]
    processes = []
    controller = observation = scene = None
    report = dict(status='starting', scope='One reference frame, not closed-loop/scoring acceptance',
                  public_task=request['public_task'], internal_task=request['internal_task'],
                  wall_timeout_s=args.wall_timeout, command=cmd,
                  renderer_worker_sha256=sha(HERE/'renderer_worker.py'),
                  original_renderer_sha256=sha(Path(request['service_dir'])/'figure_renderer_optimized.py'),
                  simulation_environment=identity(sys.executable), isaac_environment=identity(str(args.isaac_python)))
    write(args.output/'probe.json', report)
    try:
        with (args.output/'renderer.log').open('w') as log:
            child = subprocess.Popen(cmd, env=env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
            processes.append(child)
            write(args.output/'process.json', dict(pid=child.pid, process_group=child.pid))
            deadline = time.monotonic()+args.wall_timeout
            while not Path(request['render_socket']).is_socket():
                if child.poll() is not None:
                    raise RuntimeError('Original renderer exited; inspect renderer.log')
                if time.monotonic()>deadline:
                    raise TimeoutError('Renderer outer startup wall timeout')
                time.sleep(.5)
            import numpy as np
            from PIL import Image
            from native_worker import load_environment, restore, settle
            from g1_humanoidbench_bridge import SonicAdapter
            from sonic_policy_backend import SonicMotionEncoder, SonicPolicyBackend
            from simulation_visibility import apply_live_visibility
            from shared_renderer import SharedObservation
            import mujoco
            task = read(config['assets_manifest'])['tasks'][request['internal_task']]
            scene = load_environment(task)
            adapter = SonicAdapter(scene, Path(config['sonic_root']))
            restore(scene, adapter, task['cases'][request['trial']])
            apply_live_visibility(scene.model, mujoco, request['internal_task'])
            if request['internal_task'] in config.get('camera_overrides', {}):
                from camera_profile import apply_camera
                apply_camera(scene, config['camera_overrides'][request['internal_task']])
            encoder = SonicMotionEncoder(sonic_root=Path(config['sonic_root']))
            controller = SonicPolicyBackend(scene.model, scene.data, adapter, sonic_root=Path(config['sonic_root']))
            os.environ['GUOBENCH_RENDER_SOCKET'] = request['render_socket']
            settings = dict(config['rendering'], task_id=request['internal_task'], save_observations=False)
            observation = SharedObservation(scene, settings, args.output/'observation')
            # Original collect_trial opens the camera before the original
            # 1000-step standing preparation. Keep that order for independent
            # renderer controls, including native PathTracing accumulation.
            settle(scene, adapter, encoder, controller)
            render_state = {name: getattr(scene.data, name).copy() for name in ('qpos', 'qvel', 'ctrl')}
            np.savez_compressed(args.output/'renderer-input-state.npz', **render_state)
            before = float(scene.data.time)
            started = time.monotonic()
            rgb = observation.rgb()
            elapsed = time.monotonic()-started
            Image.fromarray(rgb).save(args.output/'frame.png')
            report.update(status='passed', frame_sequence=0, sim_time=before,
                          sim_time_after=float(scene.data.time), shape=list(rgb.shape), dtype=str(rgb.dtype),
                          finite=bool(np.isfinite(rgb).all()), rgb_std=float(rgb.std()),
                          frame_wall_seconds=elapsed, png_sha256=sha(args.output/'frame.png'),
                          physics_hz=500, control_hz=50, preparation_physics_steps=1000,
                          renderer='PathTracing', reference_render_settings=config['rendering'],
                          initialization_order='Original collect_trial: camera open, 1000-step settle, first RGB request',
                          render_input_sha256={name:hashlib.sha256(value.tobytes()).hexdigest()
                                               for name, value in render_state.items()},
                          policy_started=False, task_score_produced=False)
    except BaseException as error:
        report.update(status='failed', error=type(error).__name__+': '+str(error))
        raise
    finally:
        if observation is not None:
            observation.close()
        if controller is not None:
            controller.close()
        if scene is not None:
            scene.close()
        report['renderer_stopped'] = stop_processes(processes)
        import shutil
        shutil.rmtree(short)
        write(args.output/'probe.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
