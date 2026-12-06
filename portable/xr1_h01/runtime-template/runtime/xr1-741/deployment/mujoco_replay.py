"""Render recorded states without stepping physics or loading a policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview-only', action='store_true')
    parser.add_argument('--azimuth', type=float, default=225)
    args = parser.parse_args()
    video_stream = os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=1024*1024)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    import mujoco as mj
    import numpy as np
    from PIL import Image

    source = Path('/input/simulation/trajectory')
    output = Path('/output')
    model = mj.MjModel.from_binary_path(str(source/'scene.mjb'))
    data = mj.MjData(model)
    with np.load(source/'states.npz', allow_pickle=False) as saved:
        states = saved['states']
        times = saved['timestamps']
        spec = int(saved['state_spec'])
    assert mj.__version__ == '3.3.1'
    assert states.shape[0] == len(times) and len(times)>1
    assert np.max(np.diff(times)) <= .0200001 and np.min(np.diff(times))>0
    indices = list(range(0, len(times), 2))
    if indices[-1] != len(times)-1:
        indices.append(len(times)-1)
    assert np.max(np.diff(times[indices])) <= .0400001 and np.min(np.diff(times[indices]))>0
    # The exact terminal state can fall between the 25 fps presentation times.
    opt = mj.MjvOption()
    opt.geomgroup[:] = 1
    opt.geomgroup[[2, 5]] = 0
    opt.sitegroup[:] = 0
    mj.mj_setState(model, data, states[0], spec)
    mj.mj_forward(model, data)
    root = data.xpos[model.body('g1_pelvis').id]
    box = data.xpos[model.body('H_carton').id]
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = (root+box)/2
    camera.lookat[2] = .85
    camera.distance = 2.8
    camera.elevation = -22
    camera.azimuth = args.azimuth
    renderer = mj.Renderer(model, height=480, width=640)
    frames = []
    try:
        if args.preview_only:
            index = min(100, len(states)-1)
            mj.mj_setState(model, data, states[index], spec)
            mj.mj_forward(model, data)
            for azimuth in [45, 90, 135, 225, 270, 315]:
                camera.azimuth = azimuth
                renderer.update_scene(data, camera=camera, scene_option=opt)
                Image.fromarray(renderer.render()).save(output/f'camera-{azimuth}.png')
            return
        for frame_index, state_index in enumerate(indices):
            mj.mj_setState(model, data, states[state_index], spec)
            before = float(data.time)
            qpos = data.qpos.copy()
            mj.mj_forward(model, data)
            assert data.time == before and np.array_equal(data.qpos, qpos)
            renderer.update_scene(data, camera=camera, scene_option=opt)
            external = renderer.render().copy()
            renderer.update_scene(data, camera=0, scene_option=opt)
            ego = renderer.render().copy()
            assert ego.std()>1 and external.std()>1
            combined = np.concatenate((external, ego), axis=1)
            raw = combined.tobytes()
            assert video_stream.write(raw) == len(raw)
            frames.append({'frame_index': frame_index, 'state_index': state_index,
                           'sim_time': before, 'rgb_sha256': hashlib.sha256(raw).hexdigest()})
            if frame_index in [0, 50, len(indices)-1]:
                Image.fromarray(combined).save(output/f'frame-{frame_index:05d}.png')
            if frame_index % 750 == 0:
                print(json.dumps({'rendered_frames': frame_index+1, 'sim_seconds': before}), flush=True)
        report = {'renderer': 'MuJoCo 3.3.1 OpenGL EGL', 'policy_inputs': 'Isaac Sim 5.1 Figure Dojo PathTracing (741 profile)',
                  'source': 'Full integration trajectory from the recorded XR-1 trial',
                  'physics_steps_during_replay': 0, 'policy_calls_during_replay': 0,
                  'fps': 25, 'width': 1280, 'height': 480, 'frame_count': len(frames),
                  'start_time': float(times[0]), 'end_time': float(times[-1]),
                  'external_camera': {'lookat': camera.lookat.tolist(), 'distance': camera.distance,
                                      'azimuth': camera.azimuth, 'elevation': camera.elevation},
                  'ego_camera_id': 0, 'ego_pitch_relative_to_torso_degrees': -50,
                  'vertical_fov_degrees': 70, 'frames': frames}
        (output/'replay-render.json').write_text(json.dumps(report, indent=2)+'\n')
    finally:
        renderer.close()
        video_stream.close()


if __name__ == '__main__':
    main()
