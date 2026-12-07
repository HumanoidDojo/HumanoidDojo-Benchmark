"""Verify head/wrist mount kinematics and render their real RoboCasa views."""
import argparse
import json
import os
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ['MUJOCO_GL'] = 'egl'; os.environ['PYOPENGL_PLATFORM'] = 'egl'
    import mujoco
    import robosuite
    import robocasa
    from PIL import Image
    from g1_sonic_demo import initialize_pose
    from g1_capture_stream import unpack_images
    # Framing must preserve view names / sizes, including malformed-payload rejection.
    assert unpack_images({'image_sizes': {'ego_view': 2, 'left_wrist': 3, 'right_wrist': 1}}, b'abcdef') == {
        'ego_view': b'ab', 'left_wrist': b'cde', 'right_wrist': b'f'}
    try:
        unpack_images({'image_sizes': {'ego_view': 9}}, b'a')
    except ValueError:
        pass
    else:
        raise AssertionError('Truncated JPEG bundle was accepted')
    env = robosuite.make('G1Dex3PickPlace', robots='G1Dex3', layout_ids=1, style_ids=1, seed=0,
        controller_configs={'type': 'G1_SONIC_DEX3', 'body_parts': {}}, control_freq=50,
        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, initialization_noise=None)
    renderer = None
    try:
        env.reset(); initialize_pose(env, .3)
        c = env.robots[0].composite_controller
        names = {'ego_view': 'robot0_head', 'left_wrist': 'robot0_left_eye_in_hand', 'right_wrist': 'robot0_eye_in_hand'}
        ids = {key: c.model.camera(name).id for key, name in names.items()}
        renderer = mujoco.Renderer(c.model, height=480, width=640)
        opt = mujoco.MjvOption(); opt.geomgroup[0] = 0
        for key, name in names.items():
            renderer.update_scene(c.data, camera=name, scene_option=opt)
            rgb = renderer.render()
            assert np.std(rgb) > 5
            Image.fromarray(rgb).save(args.output_dir / f'{key}.png')
        q = c.data.qpos.copy()
        positions = {key: c.data.cam_xpos[i].copy() for key, i in ids.items()}
        rotations = {key: c.data.cam_xmat[i].copy() for key, i in ids.items()}
        for side, other in [('left', 'right'), ('right', 'left')]:
            c.data.qpos[:] = q
            c.data.qpos[c.qids[side][-1]] += .2
            mujoco.mj_forward(c.model, c.data)
            for key in ('ego_view', other + '_wrist'):
                np.testing.assert_allclose(c.data.cam_xpos[ids[key]], positions[key], atol=1e-12)
                np.testing.assert_allclose(c.data.cam_xmat[ids[key]], rotations[key], atol=1e-12)
            assert np.linalg.norm(c.data.cam_xpos[ids[side + '_wrist']] - positions[side + '_wrist']) > .001
        report = {'status': 'passed', 'views': names, 'wrists_move_independently': True,
                  'head_independent_of_wrist_joints': True, 'jpeg_bundle_framing': 'passed'}
        (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        if renderer:
            renderer.close()
        env.close()


if __name__ == '__main__':
    main()
