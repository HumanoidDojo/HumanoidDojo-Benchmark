"""Render recorded H01 states on NVIDIA EGL without physics steps or policy calls."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


WIDTH, HEIGHT, FPS = 640, 480, 20
NEAR_M, FAR_M = .01, 1000.
CAMERA_NAME = 'guobench_ego'
RENDER_FLAGS = {
    'mjRND_SHADOW': 1, 'mjRND_REFLECTION': 1, 'mjRND_FOG': 0,
    'mjRND_SKYBOX': 1, 'mjRND_WIREFRAME': 0, 'mjRND_ADDITIVE': 0,
    'mjRND_HAZE': 1, 'mjRND_SEGMENT': 0, 'mjRND_IDCOLOR': 0,
    'mjRND_CULL_FACE': 0,
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sample_indices(times, fps=FPS):
    """Nearest recorded states to the presentation grid, including both endpoints."""
    import numpy as np
    if len(times) < 2 or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0):
        raise ValueError('Expected at least two finite, increasing timestamps')
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('FPS must be positive and finite')
    targets = times[0] + np.arange(int(np.floor((times[-1]-times[0])*fps))+1)/fps
    right = np.minimum(np.searchsorted(times, targets), len(times)-1)
    left = np.maximum(right-1, 0)
    indices = np.where(abs(times[right]-targets) < abs(times[left]-targets), right, left).tolist()
    if len(set(indices)) != len(indices):
        raise ValueError('Requested FPS exceeds recorded state cadence')
    if indices[-1] != len(times)-1:
        indices.append(len(times)-1)
    return indices


def apply_render_settings(scene, mj):
    """Override final GL planes in meters while preserving lens FOV and aspect."""
    for key, value in RENDER_FLAGS.items():
        scene.flags[getattr(mj.mjtRndFlag, key)] = value
    for camera in scene.camera:
        scale = NEAR_M / camera.frustum_near
        for field in ['frustum_top', 'frustum_bottom', 'frustum_center', 'frustum_width']:
            setattr(camera, field, getattr(camera, field) * scale)
        camera.frustum_near = NEAR_M
        camera.frustum_far = FAR_M


def require_nvidia(gl):
    if 'NVIDIA' not in gl['vendor']:
        raise RuntimeError('NVIDIA EGL hardware rendering is required; got '+str(gl)+
                           '. Check NVIDIA graphics libraries / container graphics capability.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('/input/simulation/trajectory'),
                        help='Directory containing scene.mjb and states.npz')
    parser.add_argument('--output', type=Path, default=Path('/output'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview-only', action='store_true')
    mode.add_argument('--video', action='store_true', help='Encode xr1-h01.mp4 with ffmpeg; otherwise stream RGB24 to stdout')
    parser.add_argument('--task-id', default='H01', help='Internal task ID for task-specific visibility')
    parser.add_argument('--azimuth', type=float, default=225)
    parser.add_argument('--fps', type=float, default=FPS)
    args = parser.parse_args()
    # These must precede the imports; the NVIDIA vendor/device is checked below.
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    import mujoco as mj
    import numpy as np
    from OpenGL import GL
    from PIL import Image

    if mj.__version__ != '3.3.1':
        raise RuntimeError('This replay requires MuJoCo 3.3.1')
    model_path, states_path = args.input/'scene.mjb', args.input/'states.npz'
    source_hashes = {'scene.mjb': digest(model_path), 'states.npz': digest(states_path)}
    model = mj.MjModel.from_binary_path(str(model_path))
    data = mj.MjData(model)
    with np.load(states_path, allow_pickle=False) as saved:
        states, times, spec = saved['states'], saved['timestamps'], int(saved['state_spec'])
    if states.shape != (len(times), mj.mj_stateSize(model, spec)):
        raise ValueError('Recorded state shape does not match this model/state_spec')
    indices = sample_indices(times, args.fps)
    if np.max(np.diff(times)) > .0200001:
        raise ValueError('Expected the complete 50 Hz H01 state archive')
    ego_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, CAMERA_NAME)
    if ego_id < 0:
        raise ValueError('Missing named head camera: '+CAMERA_NAME)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'replay-render.json').exists() or (args.output/'xr1-h01.mp4').exists():
        raise ValueError('Use a new output directory for each replay')
    # Keep materials, lights, physical model and recorded camera poses unchanged.
    model.vis.quality.shadowsize = 4096
    model.vis.quality.offsamples = 4
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 0, 1, 1, 0]
    opt.sitegroup[:] = 0
    mj.mj_setState(model, data, states[0], spec)
    mj.mj_forward(model, data)
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = (data.xpos[model.body('g1_pelvis').id]+data.xpos[model.body('H_carton').id])/2
    camera.lookat[2] = .85
    camera.distance, camera.elevation, camera.azimuth = 2.8, -22, args.azimuth
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'active/releases/outcome_compact_v2_20261202'))
    from simulation_visibility import hidden_geom_ids, apply_visibility
    hidden = hidden_geom_ids(model, mj, args.task_id)
    renderer = mj.Renderer(model, height=HEIGHT, width=WIDTH)
    encoder = stream = encode_log = None
    frames = []
    try:
        gl = {key: GL.glGetString(getattr(GL, name)).decode() for key, name in
              [('vendor', 'GL_VENDOR'), ('renderer', 'GL_RENDERER'), ('version', 'GL_VERSION')]}
        require_nvidia(gl)

        def render(view):
            renderer.update_scene(data, camera=view, scene_option=opt)
            apply_render_settings(renderer.scene, mj)
            apply_visibility(renderer.scene, mj, hidden)
            return renderer.render().copy()

        if args.preview_only:
            mj.mj_setState(model, data, states[min(100, len(states)-1)], spec)
            mj.mj_forward(model, data)
            for azimuth in [45, 90, 135, 225, 270, 315]:
                camera.azimuth = azimuth
                Image.fromarray(render(camera)).save(args.output/f'camera-{azimuth}.png')
            Image.fromarray(render(ego_id)).save(args.output/'ego.png')
        else:
            if args.video:
                encode_log = (args.output/'ffmpeg.log').open('w')
                encoder = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'warning',
                    '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{WIDTH*2}x{HEIGHT}',
                    '-r', str(args.fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                    '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    str(args.output/'xr1-h01.mp4')], stdin=subprocess.PIPE, stdout=encode_log, stderr=encode_log)
                stream = encoder.stdin
            else:
                stream = os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=1024*1024)
                os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
            for frame_index, state_index in enumerate(indices):
                mj.mj_setState(model, data, states[state_index], spec)
                before, qpos = float(data.time), data.qpos.copy()
                mj.mj_forward(model, data)
                if data.time != before or not np.array_equal(data.qpos, qpos):
                    raise RuntimeError('Replay changed the recorded time or positions')
                external, ego = render(camera), render(ego_id)
                combined = np.concatenate((external, ego), axis=1)
                raw = combined.tobytes()
                if stream.write(raw) != len(raw):
                    raise IOError('Incomplete video frame write')
                frames.append(dict(frame_index=frame_index, state_index=state_index,
                                   sim_time=before, rgb_sha256=hashlib.sha256(raw).hexdigest()))
                if frame_index in [0, 50, len(indices)-1]:
                    Image.fromarray(combined).save(args.output/f'frame-{frame_index:05d}.png')
                if frame_index % 100 == 0:
                    print(json.dumps(dict(rendered_frames=frame_index+1, sim_seconds=before)), file=sys.stderr, flush=True)
            stream.close()
            if encoder is not None and encoder.wait(timeout=60):
                raise RuntimeError('ffmpeg encoding failed; inspect ffmpeg.log')
        if source_hashes != {'scene.mjb': digest(model_path), 'states.npz': digest(states_path)}:
            raise RuntimeError('Source archive changed during replay')
        gl_cameras = [{k: float(getattr(c, k)) for k in ['frustum_near', 'frustum_far', 'frustum_top', 'frustum_bottom', 'frustum_width']}
                      for c in renderer.scene.camera]
        report = dict(status='completed', mode='preview' if args.preview_only else 'video' if args.video else 'rgb24',
            renderer='MuJoCo 3.3.1 OpenGL EGL', gl=gl, source_sha256=source_hashes,
            physics_steps_during_replay=0, policy_calls_during_replay=0,
            fps=args.fps, width=WIDTH*2, height=HEIGHT, frame_count=len(frames),
            start_time=float(times[0]), end_time=float(times[-1]),
            final_state_included=bool(frames and frames[-1]['state_index'] == len(states)-1),
            sampling='Nearest recorded state to FPS grid; terminal state appended; no interpolation',
            effective_gl_cameras=gl_cameras,
            render_flags={k: int(renderer.scene.flags[getattr(mj.mjtRndFlag, k)]) for k in RENDER_FLAGS},
            shadowsize=int(model.vis.quality.shadowsize), offsamples=int(model.vis.quality.offsamples),
            geomgroup=opt.geomgroup.tolist(), sitegroup=opt.sitegroup.tolist(),
            external_camera=dict(lookat=camera.lookat.tolist(), distance=camera.distance, azimuth=camera.azimuth, elevation=camera.elevation),
            ego_camera_id=ego_id, ego_camera_name=CAMERA_NAME, vertical_fov_degrees=float(model.cam_fovy[ego_id]),
            ego_local_position=model.cam_pos[ego_id].tolist(), ego_local_quaternion=model.cam_quat[ego_id].tolist(),
            camera_pose_from_recorded_model=True, frames=frames)
        (args.output/'replay-render.json').write_text(json.dumps(report, indent=2)+'\n')
    finally:
        renderer.close()
        if encoder is not None and encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        if stream is not None and not stream.closed:
            stream.close()
        if encode_log is not None:
            encode_log.close()


if __name__ == '__main__':
    main()
