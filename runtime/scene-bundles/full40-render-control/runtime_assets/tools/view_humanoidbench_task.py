"""Open the source MuJoCo viewer with a task camera and a 3-key shortcut."""
import argparse
import json
import os
from pathlib import Path
import sys


def task_camera(env):
    """Use the source execution camera without retaining its ray-mask edits."""
    import mujoco
    import numpy as np
    from humanoidbench.execution.camera import choose, ignore_robot_for_rays

    if not env.task or not env.robot:
        raise ValueError('Task view requires --robot and --task')
    groups = env.model.geom_group.copy()
    try:
        ignore_robot_for_rays(env)
        eye, target = choose(env)
    finally:
        env.model.geom_group[:] = groups
    delta = np.asarray(eye)-np.asarray(target)
    if not np.isfinite(np.r_[delta, target]).all() or np.linalg.norm(delta) < .1:
        raise ValueError('Task camera returned an invalid pose')
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = target
    camera.distance = np.linalg.norm(delta)
    camera.azimuth = 180+np.degrees(np.arctan2(delta[1], delta[0]))
    camera.elevation = -np.degrees(np.arctan2(delta[2], np.linalg.norm(delta[:2])))
    return camera


def task_view_class(base, glfw):
    class TaskView(base):
        def __init__(self, args):
            # The original viewer consumes this env value during initialization.
            # Keep its camera after an automatic reload of newly saved assets.
            try:
                saved = json.loads(os.environ.get('HB_RELOAD_VIEW', '{}'))
                restored = saved.get('backend') == 'mujoco' and saved.get('scene') == args.scene
            except (ValueError, AttributeError):
                restored = False
            super().__init__(args)
            self.m.vis.global_.fovy = 50  # The source camera planner uses 50°.
            glfw.set_window_title(self.window, f'MuJoCo | {args.scene}/{args.task} | '
                                  '3: Task view | 1: Top | 2: Overview')
            if not restored:
                self.act('task_view')

        def act(self, action):
            if action != 'task_view':
                return super().act(action)
            self.finish_drag()
            try:
                self.cam = task_camera(self.e)
                self.message = f'{self.args.task} 任务操作视角 | 3 任务 / 1 俯视 / 2 总览'
            except (ValueError, RuntimeError) as exc:
                self.message = '任务视角不可用：'+str(exc)
                print(self.message, file=sys.stderr, flush=True)

        def key(self, window, key, scancode, action, mods):
            if key == glfw.KEY_3:
                if action == glfw.PRESS and not mods & glfw.MOD_CONTROL:
                    self.act('task_view')
                return
            return super().key(window, key, scancode, action, mods)

    return TaskView


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', nargs='?', default='reference_apartment')
    parser.add_argument('--task', required=True, help='Task ID, for example H06 or O04')
    parser.add_argument('--robot', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--backend', choices=['mujoco'], default='mujoco')
    parser.add_argument('--layout', action='store_true', help='Native mouse layout editing remains available')
    parser.add_argument('--smoke-frames', type=int, default=0)
    parser.add_argument('--humanoidbench-root', type=Path,
                        default=Path(os.environ.get('HUMANOIDBENCH_ROOT', '/home/wbc/projects/humanoidbench')))
    args = parser.parse_args(argv)
    if not args.robot:
        parser.error('Task execution view requires --robot')
    root = args.humanoidbench_root.resolve()
    if not (root/'humanoidbench/env.py').is_file():
        parser.error(f'HumanoidBench source not found at {root}')
    sys.path.insert(0, str(root))
    from humanoidbench.env import SCENES
    from humanoidbench.tasks import spec
    if args.scene not in SCENES:
        parser.error(f'Unknown scene {args.scene}; choose {", ".join(SCENES)}')
    try:
        spec(args.scene, args.task)
    except ValueError as exc:
        parser.error(str(exc))
    import glfw
    from humanoidbench.mouse_view import MouseView
    app = task_view_class(MouseView, glfw)(args)
    try:
        print(f'{args.scene}/{args.task}: 3=任务操作视角，1=俯视，2=总览；鼠标可继续调整。', flush=True)
        app.loop()
    finally:
        app.close()
    if app.reload:
        os.execv(sys.executable, [sys.executable, *sys.argv])


if __name__ == '__main__':
    main()
