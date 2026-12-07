"""Real process/physics timing test; desktop drawing is a slow GUI fixture."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np


class SlowViewer:
    def __init__(self, env, args):
        self.env, self.draws, self.sent, self.reset_sent = env, 0, False, False
    def sync(self, epoch, status, returned_images, sonic, *, mujoco_images=None):
        time.sleep(.06)  # Intentionally block rendering for 60 ms every frame.
        self.draws += 1
        self.env.data.qvel[0] = 1000.  # Must never modify authoritative physics.
        if not self.sent:
            sonic.key('w')
            self.sent = True
        if returned_images.images_for(epoch) and not self.reset_sent:
            self.reset_sent = True
            from g1_sonic_demo import SceneReset
            raise SceneReset()
        if status == 'stopped':
            from g1_sonic_demo import TeleopStopped
            raise TeleopStopped('fixture stop')
    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    sys.path.insert(0, '/home/wbc/projects/humanoidbench')
    from humanoidbench.env import SceneEnv
    from g1_humanoidbench_tasks import configure
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    from g1_humanoidbench_bridge import SonicAdapter
    from g1_humanoidbench_teleop import parser as launch_parser
    from g1_humanoidbench_display import IsolatedTeleopViewer
    from g1_sonic_demo import SceneReset, TeleopStopped
    args = launch_parser().parse_args(['--humanoidbench-scene', 'reference_apartment', '--task', 'H06',
                                      '--teleop-source', 'keyboard'])
    keys = []
    anchor = time.monotonic()
    sonic = SimpleNamespace(teleop=False, wall_anchor=anchor, sim_anchor=0., key=keys.append)
    rgb = np.full((480, 640, 3), 127, dtype=np.uint8)
    images = SimpleNamespace(images_for=lambda epoch: {name: rgb for name in ('ego_view', 'left_wrist', 'right_wrist')},
                             age_for=lambda epoch: .05)
    with SceneEnv('reference_apartment', robot=True, task='H06') as env:
        configure(env, factory_background_physics=args.factory_background_physics)
        attach_camera_mounts(env)
        adapter = SonicAdapter(env, args.sonic_root)
        adapter.initialize()
        original_mass = env.model.body_mass.copy()
        ui = IsolatedTeleopViewer(env, args, viewer_type=SlowViewer)
        command = np.zeros(225)
        motors = command[:215].reshape(43, 5)
        motors[:, 0] = env.data.qpos[adapter.qa]
        motors[:29, 2:4] = [100, 5]
        durations, gaps = [], []
        reset = False
        epoch = 'initial-epoch'
        start = previous = time.monotonic()
        sonic.wall_anchor = start
        try:
            for index in range(1000):
                now = time.monotonic()
                gaps.append(now-previous)
                previous = now
                motors[:29, 4] = env.data.qfrc_bias[adapter.va[:29]]
                adapter.apply_command(command)
                env.step()
                if index % 10 == 0:
                    then = time.perf_counter()
                    try:
                        ui.sync(epoch, 'running', images, sonic, mujoco_images=images)
                    except SceneReset:
                        reset, epoch = True, 'reset-epoch'
                    durations.append(time.perf_counter()-then)
                assert abs(env.data.qvel[0]) < 100, 'Display modified physics velocity'
                delay = start+(index+1)*env.model.opt.timestep-time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            wall = time.monotonic()-start
            assert reset and 'w' in keys
            np.testing.assert_array_equal(env.model.body_mass, original_mass)
            assert np.percentile(durations, 95) < .005, durations
            assert wall < 2.15, wall
            ui.sync(epoch, 'stopped', images, sonic)
            deadline = time.monotonic()+2
            stopped = False
            while time.monotonic() < deadline:
                try:
                    ui.sync(epoch, 'stopped', images, sonic)
                except TeleopStopped:
                    stopped = True
                    break
                time.sleep(.01)
            assert stopped
            report = {'status': 'passed', 'actual_mujoco_and_display_process_tested': True,
                      'native_desktop_gui_tested': False, 'actual_sonic_dds_pico_tested': False,
                      'synthetic_ui_block_ms': 60, 'simulated_s': float(env.data.time), 'wall_s': wall,
                      'physics_steps': 1000, 'display_publish_p95_ms': float(np.percentile(durations, 95)*1000),
                      'max_feedback_loop_gap_ms': float(max(gaps)*1000),
                      'reset_stop_keyboard_and_rgb_forwarded': True,
                      'display_mutations_do_not_affect_physics': True}
            options.output.write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(report, indent=2))
        finally:
            ui.close()


if __name__ == '__main__':
    main()
