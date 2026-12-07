"""CPU integration checks with real aligned assets, motors and contact sampling."""
import argparse
import json
from pathlib import Path
import socket
import sys
import time

import mujoco
import numpy as np

from g1_humanoidbench_bridge import (BODY_NAMES, HAND_NAMES, SonicAdapter, decode_state,
                                     encode_state, recv_latest, send_latest, validate_exports)
from g1_humanoidbench_stream import camera_is_current
from g1_tactile import SimTactile


def validate(root, sonic_root, scenes=None, *, factory_background_physics='task_selective'):
    sys.path.insert(0, str(root))
    from humanoidbench.env import SceneEnv, SCENES
    from humanoidbench.tasks import catalog
    from g1_humanoidbench_tasks import spec
    from g1_humanoidbench_camera_mounts import attach_camera_mounts, CONFIG
    report = {'status': 'ok', 'physics': 'MuJoCo', 'mujoco_version': mujoco.__version__,
              'wrist_camera_profile': CONFIG['profile'],
              'gpu_render_tested': False, 'sonic_policy_tested': False,
              'scene_task_combinations': 0, 'scenes': []}
    for scene in scenes or SCENES:
        meta = validate_exports(root, scene)
        with SceneEnv(scene, robot=True) as env:
            attach_camera_mounts(env)
            m, d = env.model, env.data
            adapter = SonicAdapter(env, sonic_root)
            adapter.initialize()
            tactile = SimTactile(m, d, collision_mesh_prefix='g1_')
            packet = tactile.sample()
            assert len(tactile.geom_slots) == 16
            assert packet['taxel_valid'] == [1]*66  # Explicit read-only virtual mounts, not hardware pressure sensors.
            assert adapter.snapshot().shape == (174,)
            assert len(set(adapter.acts)) == 43
            # Synthetic motor IDs detect accidental contiguous actuator slicing.
            command = np.zeros(219)
            motors = command[:215].reshape(43, 5)
            motors[:, 0] = d.qpos[adapter.qa]
            motors[:29, 4] = np.linspace(-.2, .2, 29)
            adapter.apply_command(command)
            np.testing.assert_allclose(d.ctrl[adapter.acts[:29]], motors[:29, 4])
            # Name-based DDS hand ordering must differ from middle/index MJCF ordering.
            for i, name in enumerate(BODY_NAMES+HAND_NAMES):
                assert m.joint(int(adapter.joints[i])).name == 'g1_'+name
            # Distinct per-finger commands exercise index/middle remapping and
            # motor torque application, beyond checking only joint labels.
            d.time = 1.1
            # Keep the remapping probe within the real hand servo's per-step
            # motion limit even when a soft-body asset uses sub-ms physics.
            delta = np.arange(1, 15)*min(.00005, 1.5*m.opt.timestep/28)
            motors[29:, 0] = d.qpos[adapter.qa[29:]]+delta
            adapter.apply_command(command)
            np.testing.assert_allclose(d.ctrl[adapter.acts[29:]], 6*delta, atol=1e-12)
            snapshot = adapter.snapshot()
            np.testing.assert_array_equal(snapshot[146:153], d.qpos[adapter.qa[29:36]])
            np.testing.assert_array_equal(snapshot[160:167], d.qpos[adapter.qa[36:43]])
            command[215] = .3
            try:
                adapter.apply_command(command)
            except RuntimeError:
                pass
            else:
                raise AssertionError('Stale body command was accepted')
            report_row = {'scene': scene, 'nq': m.nq, 'nu': m.nu, 'mapped_bodies': len(meta['mappings']),
                          'tactile_collision_geoms': len(tactile.geom_slots), 'tasks': []}
            mapped = {row['body'] for row in meta['mappings']}
            bodies = {m.body(i).name for i in range(1, m.nbody)}
            # Volume nodes have no USD body transform; the source Skinner
            # mirrors their deformation into the owning skin mesh instead.
            flex_bodies = {m.body(int(body)).name for body in m.flex_vertbodyid}
            assert mapped <= bodies and bodies-mapped <= flex_bodies
            assert {row['owner'] for row in meta.get('skins', [])} <= mapped
            for row in catalog():
                if scene not in row['scenes']:
                    continue
                env.task = spec(scene, row['id'], factory_background_physics=factory_background_physics)
                if (getattr(env, 'model_object_scales', {}) != env.task.get('object_scales', {})
                        or getattr(env, 'model_support_geoms', {}) != env.task.get('support_geoms', {})
                        or getattr(env, 'model_disabled_free_bodies', []) != env.task.get('disabled_free_bodies', [])
                        or getattr(env, 'model_fixed_free_bodies', []) != env.task.get('fixed_free_bodies', [])):
                    attach_camera_mounts(env)
                    m, d = env.model, env.data
                    adapter = SonicAdapter(env, sonic_root)
                    tactile = SimTactile(m, d, collision_mesh_prefix='g1_')
                report_row.setdefault('task_model_dimensions', {})[row['id']] = {
                    'nq': m.nq, 'nv': m.nv, 'ngeom': m.ngeom,
                    'disabled_free_bodies': list(getattr(env, 'model_disabled_free_bodies', [])),
                    'fixed_free_body_count': len(getattr(env, 'model_fixed_free_bodies', []))}
                report_row.setdefault('local_task_overrides', {})[row['id']] = env.task.get(
                    'local_override_status', {'status': 'none'})
                env.reset()
                reference = d.qpos.copy()
                adapter.initialize()
                # A robot startup pose must not rearrange any authored task joint.
                nonrobot = np.ones(m.nq, bool)
                nonrobot[adapter.qa] = False
                nonrobot[adapter.rootqa:adapter.rootqa+7] = False
                np.testing.assert_array_equal(d.qpos[nonrobot], reference[nonrobot])
                adapter.check()
                np.testing.assert_allclose(d.qpos[adapter.qa[:29]],
                                           adapter.snapshot()[1:30])
                # Real physics and mechanisms, no fake state integration.
                command[:] = 0
                motors = command[:215].reshape(43, 5)
                motors[:, 0] = d.qpos[adapter.qa]
                motors[:29, 2] = 40
                motors[:29, 3] = 2
                physics_start = float(d.time)
                for _ in range(10):
                    adapter.apply_command(command)
                    env.step()
                assert (np.isfinite(d.qpos).all()
                        and abs(d.time-physics_start-10*m.opt.timestep) < 1e-10)
                # Full qpos/qvel, mechanisms, visibility and epoch round trip.
                original_q, original_v = d.qpos.copy(), d.qvel.copy()
                if len(env.whiteboard.erased):
                    env.whiteboard.erased[0] = True
                encoded = encode_state(env, 'test-epoch', 'running', 42)
                d.qpos[:] = 0
                d.qvel[:] = 0
                msg = decode_state(encoded, env)
                np.testing.assert_array_equal(d.qpos, original_q)
                np.testing.assert_array_equal(d.qvel, original_v)
                assert msg['epoch'] == 'test-epoch' and msg['sequence'] == 42
                if len(env.whiteboard.erased):
                    assert env.whiteboard.erased[0]
                try:
                    decode_state(encoded[:-8], env)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Truncated state accepted')
                env.reset()
                np.testing.assert_array_equal(d.qpos, reference)
                assert not env.whiteboard.erased.any()
                report_row['tasks'].append(row['id'])
                report['scene_task_combinations'] += 1
            report['scenes'].append(report_row)
            print(f'PASS {scene}: {len(report_row["tasks"])} task resets, 43 motors, state codec, physics and tactile', flush=True)
    # A stalled renderer must not block physics. Queue overflow is expected.
    tx, rx = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sent = 0
        while send_latest(tx, b'x'*8192):
            sent += 1
            assert sent < 10000
        assert recv_latest(rx) == b'x'*8192
        assert recv_latest(rx) is None
        report['render_queue_overflow_does_not_block'] = True
    except PermissionError as exc:
        report['render_queue_overflow_does_not_block'] = None
        report['ipc_runtime_test_unavailable'] = str(exc)
        print('SKIP live socket transport: execution sandbox denies socket.send; binary state round trips passed', flush=True)
    finally:
        tx.close()
        rx.close()
    now = time.time()
    packet = dict(epoch='new', status='running', source_unix_s=now-.05)
    current = dict(simulation_epoch='new', simulation_state='running')
    assert camera_is_current(packet, current, now)
    assert not camera_is_current(dict(packet, epoch='old'), current, now)
    assert not camera_is_current(dict(packet, source_unix_s=now-1), current, now)
    assert not camera_is_current(packet, dict(current, simulation_state='pose_paused'), now)
    report['stale_epoch_camera_rejected'] = True
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    p.add_argument('--sonic-root', type=Path, default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    p.add_argument('--scene', action='append')
    p.add_argument('--factory-background-physics', choices=('task_selective', 'fixed', 'full'), default='task_selective')
    p.add_argument('--output', type=Path, default=Path(__file__).parent/'g1-humanoidbench-validation.json')
    args = p.parse_args()
    report = validate(args.humanoidbench_root, args.sonic_root, args.scene,
                      factory_background_physics=args.factory_background_physics)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'Validated {report["scene_task_combinations"]} scene/task combinations. Report: {args.output}')


if __name__ == '__main__':
    main()
