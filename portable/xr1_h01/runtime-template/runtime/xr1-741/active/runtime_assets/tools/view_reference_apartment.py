"""Inspect the imported RoboCasa apartment and native G1 with physics paused."""

import argparse
import os
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['A02', 'A03', 'A05'], default='A05')
    args = parser.parse_args()
    os.environ['MUJOCO_GL'] = 'glfw'
    os.environ.pop('PYOPENGL_PLATFORM', None)
    import glfw
    import robosuite
    import robocasa
    from g1_sonic_demo import initialize_pose
    from g1_viewer import G1Viewer

    keys = []

    env = robocasa.make(
        'G1ReferenceApartmentScene', layout_ids=102, style_ids=103, task_id=args.task,
        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
        initialization_noise=None, control_freq=50, seed=0,
    )
    viewer = None
    try:
        env.reset()
        env.hard_reset = False
        initialize_pose(env, 0.)
        model, data = env.sim.model._model, env.sim.data._data
        print(f'RoboCasa apartment | {args.task}: {env.scene_metadata["instruction"]}', flush=True)
        print('Physics paused. Mouse: rotate/pan/zoom. R: reset. Close window: exit.', flush=True)
        # The stock passive viewer copies the large deformable scene into
        # its own scene-state buffers. Use the project's single-thread viewer
        # to inspect the live model without that additional allocation.
        viewer = G1Viewer(model, data, keys.append, tactile=False)
        glfw.set_window_title(viewer.window, f'RoboCasa apartment | {args.task}')
        viewer.help_text = (
            f'RoboCasa apartment | {args.task} | PHYSICS PAUSED\n'
            'Mouse: rotate / pan / zoom | R: reset | Esc: exit\n'
        )
        env.configure_viewer_camera(viewer.cam)
        viewer.sync()
        print(f'{args.task} preview ready', flush=True)
        while viewer.is_running():
            if glfw.KEY_R in keys:
                env.reset()
                initialize_pose(env, 0.)
                env.configure_viewer_camera(viewer.cam)
            keys.clear()
            viewer.sync()
            time.sleep(.02)
    finally:
        if viewer is not None:
            viewer.close()
        env.close()


if __name__ == '__main__':
    main()
