"""Check control timing and replay real soft-body physics with synthetic I/O."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from g1_humanoidbench_bridge import ControlCadence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checks = []
    for dt in (.00025, .0005, .001, .002, .004):
        cadence = ControlCadence()
        count = sum(cadence.due(float(t)) for t in np.arange(0., 1., dt))
        assert count == min(500, round(1/dt)), (dt, count)
        checks.append({'physics_timestep_s': dt, 'physics_steps': round(1/dt),
                       'control_exchanges': count})
    cadence = ControlCadence()
    assert cadence.due(7.) and not cadence.due(7.) and not cadence.due(7.001)
    assert cadence.due(7.002) and not cadence.due(7.002)

    import g1_humanoidbench_teleop as runner

    class Renderer:
        def __init__(self, *unused, **kw):
            self.ready, self.dropped = True, 0
            self.returned_images = SimpleNamespace(groups=0)
            self.process = SimpleNamespace(returncode=None, poll=lambda: None, wait=lambda **kw: None)
            self.diagnostics = {}
        def poll(self, *unused):
            pass
        def send(self, env, epoch, status, sequence):
            self.diagnostics = {'sequence': sequence}
            if status in ('failed', 'stopped'):
                self.process.returncode = 0
        def close(self):
            pass

    class Sonic:
        def __init__(self, root, directory, **kw):
            directory.mkdir(parents=True, exist_ok=True)
            self.wall_anchor = self.sim_anchor = None
            self.tracking_waits, self.pose_pauses = [], []
        def activate(self, adapter, **kw):
            self.adapter = adapter
            adapter.transport = self
            snapshot = np.load(Path(__file__).parent/'g1-humanoidbench-teleop'/
                               'reference_apartment_H06_20261030_172906_f2c38c/failure_physics.npz')
            for name in ('qpos', 'qvel', 'ctrl'):
                getattr(adapter.data, name)[:] = snapshot[name]
            adapter.data.time = float(snapshot['time'])
            import mujoco
            mujoco.mj_forward(adapter.model, adapter.data)
            self.target = adapter.data.qpos[adapter.qa].copy()
            self.wall_anchor, self.sim_anchor = time.monotonic(), adapter.data.time
        def exchange(self, state):
            delay = self.wall_anchor+state[0]-self.sim_anchor-time.monotonic()
            if delay > 0:
                time.sleep(min(delay, .02))
            result = np.zeros(225)
            motors = result[:215].reshape(43, 5)
            motors[:, 0] = self.target
            motors[:29, 2:4] = [100, 5]
            motors[:29, 4] = self.adapter.data.qfrc_bias[self.adapter.va[:29]]
            return result
        def close(self):
            pass

    output = args.output_dir/'native-full-loop'
    error = None
    with patch.object(runner, 'RenderProcess', Renderer), patch.object(runner, 'SonicProcess', Sonic), \
         patch.object(runner.shutil, 'which', return_value='/synthetic/nvidia-smi'), \
         patch.object(runner.subprocess, 'run', return_value=SimpleNamespace(returncode=0)):
        try:
            runner.main(['--humanoidbench-scene', 'reference_apartment', '--task', 'H06',
                         '--sonic-backend', 'tensorrt',
                         '--teleop-source', 'external', '--headless', '--duration', '.5',
                         '--isaac-python', sys.executable, '--output-dir', str(output)])
        except RuntimeError as exc:
            error = str(exc)
    report = json.loads((output/'teleop_report.json').read_text())
    session = report['sessions'][0]
    assert error and '250 ms behind SONIC' in error, (error, report['status'])
    assert session['physics_timestep_s'] == .00025
    assert session['physics_steps'] == 8*session['control_exchanges']
    assert session['control_exchanges'] == 10*session['stage_timing']['control_cycle']['calls']
    result = {'status': 'passed', 'cadence_checks': checks, 'paused_sim_clock_does_not_resend': True,
              'actual_mujoco_replay_tested': True, 'actual_sonic_dds_pico_or_gpu_tested': False,
              'native_full_model_still_exceeds_realtime_budget': True,
              'lag_guard_preserved': True, 'native_loop': {
                  'physics_steps': session['physics_steps'], 'control_exchanges': session['control_exchanges'],
                  'max_physics_lag_s': session['max_physics_lag_s'], 'stage_timing': session['stage_timing']}}
    (args.output_dir/'validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'native_loop'}, indent=2))


if __name__ == '__main__':
    main()
