"""Real SONIC CPU weights / MuJoCo latency experiment, without DDS or PICO.

This is a Python observation reconstruction fixture, not the deployment C++
control loop. It uses a static DEFAULT_Q reference, zero-padded cold history,
and a reference heading following current yaw. No planner is involved.
Inference is synchronous in simulation time; a FIFO delays its actions by a
controlled number of 20 ms ticks. CPU wall time is not a latency measurement.
"""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation


# IsaacLab joint order expressed as indices in the hardware / MuJoCo order.
TO_ISAAC = np.array([0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
                     16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28])
TO_HARDWARE = np.argsort(TO_ISAAC)
ARMATURE = np.array([.025101925, .025101925, .010177520, .025101925,
                     .003609725, .003609725]*2 + [.010177520]
                    + [.003609725]*7 + [.00425]*2 + [.003609725]*5 + [.00425]*2)
KP = ARMATURE*(20*np.pi)**2
KD = 4*ARMATURE*(20*np.pi)
KP[[4, 5, 10, 11, 13, 14]] *= 2
KD[[4, 5, 10, 11, 13, 14]] *= 2
ACTION_SCALE = (.25*np.array([139, 139, 88, 139, 25, 25]*2 + [88]
                            + [25]*7 + [5]*2 + [25]*5 + [5]*2)
                / (ARMATURE*(20*np.pi)**2))


def fingerprint(path):
    path = Path(path)
    return {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def sessions(root):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    deploy = root/'gear_sonic_deploy'
    encoder_path = deploy/'policy/release/model_encoder.onnx'
    decoder_path = deploy/'policy/release/model_decoder.onnx'
    encoder = ort.InferenceSession(str(encoder_path), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    decoder = ort.InferenceSession(str(decoder_path), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    assert encoder.get_inputs()[0].shape == [1, 1762]
    assert encoder.get_outputs()[0].shape == [1, 64]
    assert decoder.get_inputs()[0].shape == [1, 994]
    assert decoder.get_outputs()[0].shape == [1, 29]
    return encoder, decoder, {
        'encoder': fingerprint(encoder_path), 'decoder': fingerprint(decoder_path),
        'policy_parameters': fingerprint(deploy/'src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp'),
        'observation_config': fingerprint(deploy/'policy/release/observation_config.yaml'),
    }


def run_case(args, encoder, decoder, delay_ms):
    from humanoidbench.env import SceneEnv
    from g1_humanoidbench_tasks import configure
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    from g1_humanoidbench_bridge import SonicAdapter, DEFAULT_Q

    with SceneEnv(args.scene, robot=True, task=args.task) as env:
        configure(env)
        attach_camera_mounts(env)
        adapter = SonicAdapter(env, args.sonic_root)
        adapter.initialize()
        model, data = env.model, env.data
        if not np.isclose(model.opt.timestep, .002, rtol=0, atol=1e-12):
            raise ValueError('This controlled comparison requires a 2 ms source physics step')
        qa, va = adapter.qa[:29], adapter.va[:29]
        history = {key: deque(maxlen=10) for key in ('g', 'q', 'v', 'a', 'w')}
        for _ in range(9):
            for key, size in [('g', 3), ('q', 29), ('v', 29), ('a', 29), ('w', 3)]:
                history[key].append(np.zeros(size))
        previous_action = np.zeros(29)
        delayed = deque(np.zeros(29) for _ in range(delay_ms//20))
        pitch, waist = [], []
        lost_balance = False
        command = np.zeros(225)
        motors = command[:215].reshape(43, 5)
        for _ in range(round(args.duration/.02)):
            base = Rotation.from_quat(np.roll(data.qpos[adapter.rootqa+3:adapter.rootqa+7], -1))
            heading = Rotation.from_euler('z', base.as_euler('xyz')[2])
            values = [('g', base.inv().apply([0, 0, -1])),
                      ('q', (data.qpos[qa]-DEFAULT_Q)[TO_ISAAC]),
                      ('v', data.qvel[va][TO_ISAAC]), ('a', previous_action),
                      ('w', data.qvel[adapter.rootva+3:adapter.rootva+6])]
            for key, value in values:
                history[key].append(value.copy())
            # Encoder mode 0 requires only mode, full joint positions and
            # velocities, and 10 future anchor orientations. Unused slots zero.
            encoder_obs = np.zeros((1, 1762), np.float32)
            encoder_obs[0, 4:294] = np.tile(DEFAULT_Q[TO_ISAAC], 10)
            orientation = (base.inv()*heading).as_matrix()[:, :2].ravel()
            encoder_obs[0, 601:661] = np.tile(orientation, 10)
            token = encoder.run(None, {'obs_dict': encoder_obs})[0].ravel()
            policy_obs = np.concatenate([token]+[np.concatenate(history[key])
                                        for key in ('w', 'q', 'v', 'a', 'g')]).astype(np.float32)[None]
            previous_action = decoder.run(None, {'obs_dict': policy_obs})[0].ravel().copy()
            assert np.isfinite(previous_action).all()
            delayed.append(previous_action)
            target = DEFAULT_Q+ACTION_SCALE*delayed.popleft()[TO_HARDWARE]
            motors[:29] = np.c_[target, np.zeros(29), KP, KD, np.zeros(29)]
            for _ in range(10):
                adapter.apply_command(command)
                env.step()
            pitch.append(float(np.rad2deg(base.as_euler('xyz')[1])))
            waist.append(float(np.rad2deg(target[14])))
            try:
                adapter.check()
            except RuntimeError as error:
                if 'lost balance' not in str(error):
                    raise
                lost_balance = True
                break
        return {
            'action_delay_ms': delay_ms, 'simulated_s': float(data.time),
            'lost_balance': lost_balance,
            'pelvis_pitch_range_deg': [min(pitch), max(pitch)],
            'waist_pitch_target_range_deg': [min(waist), max(waist)],
            'final_pelvis_height_m': float(data.xpos[adapter.pelvis, 2]),
            'model_dimensions': {'nq': model.nq, 'nv': model.nv, 'ngeom': model.ngeom},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    parser.add_argument('--sonic-root', type=Path,
                        default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    parser.add_argument('--scene', default='reference_apartment')
    parser.add_argument('--task', default='H06')
    parser.add_argument('--duration', type=float, default=10.)
    parser.add_argument('--delays-ms', type=int, nargs='+', default=[0, 20, 40, 60])
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).with_name('g1-humanoidbench-policy-latency-validation.json'))
    args = parser.parse_args()
    if args.duration <= 0 or not np.isfinite(args.duration):
        parser.error('--duration must be positive and finite')
    if any(delay < 0 or delay % 20 for delay in args.delays_ms):
        parser.error('--delays-ms must be nonnegative multiples of 20')
    sys.path.insert(0, str(args.humanoidbench_root))
    encoder, decoder, weights = sessions(args.sonic_root)
    report = {
        'status': 'running', 'scene': args.scene, 'task': args.task,
        'scope': 'Real weights and MuJoCo; Python observation reconstruction; static DEFAULT_Q reference',
        'python_observation_fixture': {'history_initialization': 'zero padded',
                                       'reference_heading': 'current pelvis yaw',
                                       'history_order': 'oldest first'},
        'onnx_provider': 'CPUExecutionProvider', 'policy_hz': 50, 'pd_hz': 500,
        'requested_duration_s': args.duration, 'weights': weights,
        'source_scene': fingerprint(args.humanoidbench_root/'scenes'/args.scene/'scene_g1.xml'),
        'actual_cpp_deployment_tested': False, 'actual_dds_pico_tested': False,
        'dynamic_planner_tested': False, 'wall_clock_realtime_tested': False,
        'observed_live_latency_measured_by_this_test': False, 'cases': [],
    }
    for delay in args.delays_ms:
        result = run_case(args, encoder, decoder, delay)
        report['cases'].append(result)
        print(json.dumps(result), flush=True)
        args.output.write_text(json.dumps(report, indent=2)+'\n')
    report['status'] = 'experiment_complete'
    if args.delays_ms == [0, 20, 40, 60] and args.duration >= 10:
        assert not any(case['lost_balance'] for case in report['cases'][:2])
        assert all(case['lost_balance'] for case in report['cases'][2:])
        report['controlled_latency_regression_passed'] = True
    args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
