"""Exercise production spatial-reset/session/case persistence on native MuJoCo.

Uses the current H05 scene and current adapter pose. External SONIC/DDS,
renderer, publisher sockets and the GPU-presence probe are replaced; scene
loading, preflight, PD, physics stepping, reset randomization, cadence and case
files use the production code. No historical physics fixtures are loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np


def array_hash(value):
    return hashlib.sha256(np.asarray(value, dtype='<f8').tobytes()).hexdigest()


def yaw(quaternion):
    w, x, y, z = quaternion
    return float(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def run_pipeline(args, output, *, enabled, inject_reset):
    import g1_humanoidbench_teleop as runner
    import g1_sonic_instances
    from g1_spatial_randomization import SpatialRandomizer
    from g1_spatial_case_io import case_summary

    stats = {'sonic': [], 'publish': [], 'render': [], 'reset_calls': []}
    original_reset = SpatialRandomizer.reset
    original_run, original_which = runner.subprocess.run, runner.shutil.which

    def record_reset(instance, *values, **kwargs):
        manifest = original_reset(instance, *values, **kwargs)
        stats['reset_calls'].append({'episode_seed': manifest['episode_seed'],
                                     'qpos_sha256': array_hash(instance.env.data.qpos),
                                     'manifest_identity': id(manifest)})
        return manifest

    class Renderer:
        def __init__(self, *unused, **kwargs):
            self.ready, self.dropped, self.returned_images = True, 0, None
            self.process = SimpleNamespace(returncode=None)
            self.process.poll = lambda: self.process.returncode
            self.process.wait = lambda **unused: 0
            self.diagnostics = {}

        def poll(self, *unused):
            pass

        def send(self, env, epoch, status, sequence):
            self.diagnostics = {'sequence': sequence, 'sim_time': float(env.data.time)}
            manifest = getattr(env, 'spatial_randomization', None)
            stats['render'].append({'epoch': epoch, 'status': status, 'sequence': sequence,
                                    'case_id': manifest['case_id'] if manifest else None})
            if status in ('stopped', 'failed'):
                self.process.returncode = 0

        def close(self):
            pass

    class Publisher:
        def __init__(self, env, launch_args):
            self.env, self.dropped = env, 0
            self.camera_sock = SimpleNamespace(fileno=lambda: 0, close=lambda: None)

        def sample(self, epoch, status, teleop):
            manifest = getattr(self.env, 'spatial_randomization', None)
            stats['publish'].append({'epoch': epoch, 'status': status,
                                     'sim_time': float(self.env.data.time),
                                     'manifest_identity': id(manifest) if manifest else None,
                                     'metadata': case_summary(manifest) if manifest else None,
                                     'resolved_qpos_sha256': manifest['resolved']['qpos_sha256'] if manifest else None})

        def close(self):
            pass

    class Sonic:
        def __init__(self, root, directory, **kwargs):
            directory.mkdir(parents=True, exist_ok=True)
            self.index = len(stats['sonic'])
            self.wall_anchor = self.sim_anchor = None
            self.tracking_waits, self.pose_pauses = [], []
            self.record = {'index': self.index, 'exchange_times': [], 'reset_at': None}
            stats['sonic'].append(self.record)

        def activate(self, adapter, **kwargs):
            self.adapter = adapter
            adapter.transport = self
            # Use this very model's startup pose, never an old saved qpos.
            self.target = adapter.data.qpos[adapter.qa].copy()
            self.record['initial_qpos'] = adapter.data.qpos.copy()
            self.record['model'] = adapter.model
            kwargs['on_wait']()
            self.wall_anchor = time.monotonic()
            self.sim_anchor = float(adapter.data.time)

        def exchange(self, state):
            sim_time = float(state[0])
            if inject_reset and self.index == 0 and sim_time >= .04-1e-9:
                self.record['reset_at'] = sim_time
                raise runner.SceneReset('synthetic reset after 40 ms of real physics')
            delay = self.wall_anchor+sim_time-self.sim_anchor-time.monotonic()
            if delay > 0:
                time.sleep(min(delay, .02))
            self.record['exchange_times'].append(sim_time)
            command = np.zeros(225)
            motors = command[:215].reshape(43, 5)
            motors[:, 0] = self.target
            motors[:29, 2:4] = [100., 5.]
            motors[:29, 4] = self.adapter.data.qfrc_bias[self.adapter.va[:29]]
            return command

        def close(self):
            if hasattr(self, 'adapter'):
                self.adapter.transport = None

    def gpu_which(name, *values, **kwargs):
        return '/synthetic/nvidia-smi' if name == 'nvidia-smi' else original_which(name, *values, **kwargs)

    def gpu_run(command, *values, **kwargs):
        if command == ['/synthetic/nvidia-smi', '-L']:
            return SimpleNamespace(returncode=0, stdout='synthetic GPU-presence probe', stderr='')
        return original_run(command, *values, **kwargs)

    command = ['--humanoidbench-root', str(args.humanoidbench_root),
               '--humanoidbench-scene', 'reference_apartment', '--task', 'H05',
               '--sonic-root', str(args.sonic_root), '--sonic-backend', 'tensorrt',
               '--teleop-source', 'external', '--headless', '--no-camera-preview',
               '--capture-camera-fps', '0', '--publish-data', '--duration', '.1',
               '--isaac-python', sys.executable, '--output-dir', str(output),
               '--randomization-seed', str(args.seed)]
    if not enabled:
        command.append('--no-spatial-randomization')
    with patch.object(runner, 'RenderProcess', Renderer), \
         patch.object(runner, 'SonicProcess', Sonic), \
         patch.object(runner, 'DataPublisher', Publisher), \
         patch.object(g1_sonic_instances, 'prepare_simulation') as prepare, \
         patch.object(runner.shutil, 'which', side_effect=gpu_which), \
         patch.object(runner.subprocess, 'run', side_effect=gpu_run), \
         patch.object(SpatialRandomizer, 'reset', new=record_reset):
        runner.main(command)
        assert prepare.call_count == 1
    report = json.loads((output/'teleop_report.json').read_text())
    assert report['status'] == 'duration_complete', report
    expected_sessions = 2 if inject_reset else 1
    assert len(report['sessions']) == len(stats['sonic']) == expected_sessions
    assert report['spatial_randomization_enabled'] == enabled
    assert len(stats['reset_calls']) == (expected_sessions if enabled else 0), 'Runtime resampled the case'
    epochs = [row['epoch'] for row in report['sessions']]
    assert len(set(epochs)) == expected_sessions
    if inject_reset:
        assert report['sessions'][0]['status'] == 'reset'
        assert np.isclose(stats['sonic'][0]['reset_at'], .04)
        assert report['sessions'][1]['status'] == 'duration_complete'
    cadence_rows = []
    for session, sonic in zip(report['sessions'], stats['sonic']):
        np.testing.assert_array_equal(session['initial_qpos'], sonic['initial_qpos'])
        dt = float(session['physics_timestep_s'])
        elapsed = float(session['sim_time_s'])
        assert session['physics_steps'] == round(elapsed/dt)
        assert session['control_exchanges'] == len(sonic['exchange_times'])
        expected_exchanges = round(elapsed/max(.002, dt))
        assert session['control_exchanges'] == expected_exchanges
        assert session['control_exchange_hz'] == report['control_exchange_hz'] == 500
        if len(sonic['exchange_times']) > 1:
            np.testing.assert_allclose(np.diff(sonic['exchange_times']), max(.002, dt), atol=1e-10)
        cadence_rows.append({key: session[key] for key in
                             ('status', 'sim_time_s', 'physics_timestep_s', 'physics_steps', 'control_exchanges')})
    evidence = []
    if enabled:
        seeds, resolved_hashes = [], []
        for session, sonic, reset_call in zip(report['sessions'], stats['sonic'], stats['reset_calls']):
            summary = session['spatial_randomization']
            manifest_path, initial_path = Path(summary['manifest_path']), Path(summary['initial_state_path'])
            manifest = json.loads(manifest_path.read_text())
            assert manifest['simulation_epoch'] == session['epoch']
            assert manifest['episode_seed'] == reset_call['episode_seed']
            assert manifest['initial_state_sha256'] == hashlib.sha256(initial_path.read_bytes()).hexdigest()
            assert manifest['config_sha256'] == hashlib.sha256(
                (Path(__file__).parent/'configs/g1_spatial_randomization.json').read_bytes()).hexdigest()
            with np.load(initial_path, allow_pickle=False) as saved:
                qpos, qvel = saved['qpos'], saved['qvel']
                np.testing.assert_array_equal(qpos, session['initial_qpos'])
                assert manifest['resolved']['qpos_sha256'] == array_hash(qpos) == reset_call['qpos_sha256']
                assert manifest['resolved']['qvel_sha256'] == array_hash(qvel)
                assert int(saved['model_nq']) == len(qpos) == sonic['model'].nq
                replay = mujoco.MjData(sonic['model'])
                mujoco.mj_setState(sonic['model'], replay, saved['state'], int(saved['state_spec']))
                np.testing.assert_array_equal(replay.qpos, qpos)
                np.testing.assert_array_equal(replay.qvel, qvel)
            before = manifest['nominal']['poses']['g1_pelvis']
            after = manifest['resolved']['poses']['g1_pelvis']
            distance = float(np.linalg.norm(np.asarray(after['position'][:2])-before['position'][:2]))
            delta_yaw = (yaw(after['quaternion'])-yaw(before['quaternion'])+np.pi)%(2*np.pi)-np.pi
            limits = manifest['sampling_limits']['robot']
            assert distance <= limits['radius_m']+1e-10 and abs(delta_yaw) <= np.deg2rad(limits['yaw_deg'])+1e-10
            np.testing.assert_allclose(after['position'][2], before['position'][2], atol=1e-12)
            samples = [x for x in stats['publish'] if x['epoch'] == session['epoch']]
            assert samples and any(x['status'] == 'running' for x in samples)
            for sample in samples:
                assert sample['metadata'] == summary
                assert sample['manifest_identity'] == reset_call['manifest_identity']
                assert sample['resolved_qpos_sha256'] == manifest['resolved']['qpos_sha256']
            seeds.append(manifest['episode_seed'])
            resolved_hashes.append(manifest['resolved']['qpos_sha256'])
            evidence.append({'case_id': manifest['case_id'], 'episode_seed': manifest['episode_seed'],
                             'epoch': session['epoch'], 'manifest_path': str(manifest_path),
                             'initial_state_sha256': manifest['initial_state_sha256'],
                             'root_distance_m': distance, 'root_yaw_deg': float(np.rad2deg(delta_yaw)),
                             'publisher_samples': len(samples)})
        assert len(set(seeds)) == expected_sessions
        assert len(set(resolved_hashes)) == expected_sessions
    else:
        assert all('spatial_randomization' not in session for session in report['sessions'])
        assert all(sample['metadata'] is None for sample in stats['publish'])
        assert not (output/'randomization').exists()
    return {'status': 'passed', 'enabled': enabled, 'native_model_nq': report['model_dimensions']['nq'],
            'production_preflight': report['physics_preflight'], 'sessions': cadence_rows,
            'reset_calls': len(stats['reset_calls']), 'cases': evidence,
            'runtime_resampling': False, 'report': str(output/'teleop_report.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    parser.add_argument('--sonic-root', type=Path, default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--seed', type=int, default=20261031)
    args = parser.parse_args()
    args.output_dir = (args.output_dir or Path(tempfile.mkdtemp(prefix='g1-spatial-pipeline-'))).resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.humanoidbench_root))
    report = {'status': 'running', 'scope': 'Real production main loop, scene, adapter, spatial reset and case files; synthetic external I/O',
              'actual_dds_gui_rtx_tested': False, 'historical_physics_fixtures_loaded': False}
    try:
        report['randomized'] = run_pipeline(args, args.output_dir/'randomized', enabled=True, inject_reset=True)
        report['disabled'] = run_pipeline(args, args.output_dir/'disabled', enabled=False, inject_reset=False)
        report['status'] = 'passed'
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        (args.output_dir/'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'status': report['status'], 'report': str(args.output_dir/'validation.json')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
