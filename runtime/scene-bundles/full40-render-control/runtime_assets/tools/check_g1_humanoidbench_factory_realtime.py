"""Factory profile regression: real physics, explicit synthetic live-loop fixture."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from g1_humanoidbench_camera_mounts import attach_camera_mounts
from g1_humanoidbench_tasks import configure, spec
from g1_humanoidbench_bridge import SonicAdapter, encode_state, decode_state


def transfer_state(source, target):
    """Copy retained named joints when the background profile removes free DOFs."""
    for jid in range(target.model.njnt):
        name = target.model.joint(jid).name
        old = source.model.joint(name).id
        kind = target.model.jnt_type[jid]
        nq = 7 if kind == mujoco.mjtJoint.mjJNT_FREE else 4 if kind == mujoco.mjtJoint.mjJNT_BALL else 1
        nv = 6 if kind == mujoco.mjtJoint.mjJNT_FREE else 3 if kind == mujoco.mjtJoint.mjJNT_BALL else 1
        a, b = target.model.jnt_qposadr[jid], source.model.jnt_qposadr[old]
        target.data.qpos[a:a+nq] = source.data.qpos[b:b+nq]
        a, b = target.model.jnt_dofadr[jid], source.model.jnt_dofadr[old]
        target.data.qvel[a:a+nv] = source.data.qvel[b:b+nv]
    target.data.ctrl[:] = source.data.ctrl
    target.data.time = source.data.time
    mujoco.mj_forward(target.model, target.data)


def check_physics(args):
    from humanoidbench.env import SceneEnv
    from humanoidbench.tasks import catalog
    with SceneEnv('factory', robot=True, task='I01') as full, SceneEnv('factory', robot=True, task='I01') as fixed:
        adapters = []
        for env, profile in ((full, 'full'), (fixed, 'fixed')):
            configure(env, factory_background_physics=profile)
            attach_camera_mounts(env)
            adapter = SonicAdapter(env, args.sonic_root)
            adapter.initialize()
            adapters.append(adapter)
        m, old = fixed.model, full.model
        assert len(fixed.model_fixed_free_bodies) == 234
        assert m.nq == old.nq-234*7 and m.nv == old.nv-234*6
        assert (m.nbody, m.ngeom, m.nu) == (old.nbody, old.ngeom, old.nu)
        for field in ('body_mass', 'body_inertia', 'geom_size', 'geom_contype', 'geom_conaffinity'):
            np.testing.assert_array_equal(getattr(m, field), getattr(old, field))
        np.testing.assert_allclose(fixed.data.geom_xpos, full.data.geom_xpos, atol=1e-11)
        np.testing.assert_allclose(fixed.data.geom_xmat, full.data.geom_xmat, atol=1e-11)
        for name in fixed.model_fixed_free_bodies:
            body = m.body(name).id
            assert m.body_jntnum[body] == 0 and m.body_geomnum[body] == old.body_geomnum[body]
        for row in catalog():
            if 'factory' in row['scenes']:
                task = spec('factory', row['id'])
                assert not set(task['objects']) & set(task['fixed_free_bodies'])
        qpos = fixed.data.qpos.copy()
        packet = encode_state(fixed, 'profile-test', 'running', 3)
        fixed.data.qpos[:] = 0
        decode_state(packet, fixed)
        np.testing.assert_array_equal(fixed.data.qpos, qpos)
        fixed.reset()
        adapters[1].initialize()
        np.testing.assert_array_equal(fixed.data.qpos, qpos)
        report = {'visual_geometry_and_initial_pose_preserved': True,
                  'collision_masks_and_task_mass_inertia_preserved': True,
                  'all_factory_task_targets_movable': True, 'state_codec_reset': True,
                  'fixed_background_count': 234, 'full_nv': old.nv, 'fixed_nv': m.nv,
                  'physics': {}}
        snapshot = np.load(args.failure_snapshot)
        full.data.qpos[:] = snapshot['qpos']
        full.data.qvel[:] = snapshot['qvel']
        full.data.ctrl[:] = snapshot['ctrl']
        full.data.time = float(snapshot['time'])
        mujoco.mj_forward(old, full.data)
        transfer_state(full, fixed)
        # Compare the nearby task and robot over the same actual failure state.
        errors = []
        for _ in range(20):
            full.step()
            fixed.step()
            for name in ('F13', 'F12', 'g1_pelvis'):
                b = m.body(name).id
                errors.append(float(np.max(abs(fixed.data.xpos[b]-full.data.xpos[b]))))
        report['max_task_robot_position_difference_m'] = max(errors)
        assert max(errors) < 1e-5, max(errors)
        for label, env in (('full', full), ('fixed', fixed)):
            times = []
            for _ in range(100):
                started = time.perf_counter()
                env.step()
                times.append(time.perf_counter()-started)
            report['physics'][label] = {'mean_step_ms': float(np.mean(times)*1000),
                                        'p95_step_ms': float(np.percentile(times, 95)*1000),
                                        'contacts': env.data.ncon, 'constraints': env.data.nefc}
        assert report['physics']['fixed']['mean_step_ms'] < .75*report['physics']['full']['mean_step_ms']
        assert report['physics']['fixed']['mean_step_ms'] < 2.
        # The opt-out must restore the original DOFs and visuals.
        configure(fixed, factory_background_physics='full')
        attach_camera_mounts(fixed)
        assert fixed.model.nq == old.nq and fixed.model.nv == old.nv
        assert not fixed.model_fixed_free_bodies
        report['full_profile_restores_dynamics'] = True
        return report


def check_main_loop(args, profile):
    import g1_humanoidbench_teleop as runner
    from g1_tactile import SimTactile

    class Process:
        returncode = None
        def poll(self):
            return self.returncode
        def wait(self, timeout=None):
            self.returncode = 0
            return 0

    class Renderer:
        def __init__(self, *a, **kw):
            self.ready = True
            self.returned_images = SimpleNamespace(groups=1)
            self.process = Process()
            self.dropped = 0
            self.diagnostics = {}
        def poll(self, status='running'):
            pass
        def send(self, env, epoch, status, sequence):
            self.diagnostics = {'sequence': sequence, 'pose_error_m': 0., 'image_groups': sequence+1}
            if status in ('stopped', 'failed'):
                self.process.returncode = 0
        def close(self):
            pass

    class Publisher:
        def __init__(self, env, unused):
            self.env = env
            self.tactile = SimTactile(env.model, env.data, collision_mesh_prefix='g1_')
            self.camera_sock = SimpleNamespace(fileno=lambda: -1, close=lambda: None)
            self.dropped = 0
        def sample(self, *a):
            json.dumps(self.tactile.sample())
        def close(self):
            pass

    class Viewer:
        def __init__(self, *a):
            self.draws = 0
        def sync(self, epoch, status, *a, **kw):
            if status == 'running':
                time.sleep(.006)  # Explicit UI cost fixture, no OpenGL timing claim.
                self.draws += 1
        def close(self):
            pass

    class Sonic:
        def __init__(self, root, directory, **kw):
            directory.mkdir(parents=True, exist_ok=True)
            self.wall_anchor = self.sim_anchor = None
            self.teleop = True
            self.tracking_waits, self.pose_pauses = [], []
        def activate(self, adapter, **kw):
            self.adapter = adapter
            adapter.transport = self
            self.target = adapter.data.qpos[adapter.qa].copy()
            self.wall_anchor, self.sim_anchor = time.monotonic(), adapter.data.time
        def exchange(self, state):
            delay = self.wall_anchor+state[0]-self.sim_anchor-time.monotonic()
            if delay > 0:
                time.sleep(min(delay, .02))
            command = np.zeros(225)
            motors = command[:215].reshape(43, 5)
            motors[:, 0] = self.target
            motors[:29, 2:4] = [100., 5.]
            motors[:29, 4] = self.adapter.data.qfrc_bias[self.adapter.va[:29]]
            return command
        def close(self):
            pass

    output = args.output_dir/('main-loop-'+profile)
    error = None
    with patch.object(runner, 'RenderProcess', Renderer), patch.object(runner, 'DataPublisher', Publisher), \
            patch.object(runner, 'SonicProcess', Sonic), patch('g1_humanoidbench_viewer.MuJoCoTeleopViewer', Viewer), \
            patch.object(runner.shutil, 'which', return_value='/synthetic/nvidia-smi'), \
            patch.object(runner.subprocess, 'run', return_value=SimpleNamespace(returncode=0)):
        try:
            runner.main(['--humanoidbench-root', str(args.humanoidbench_root), '--sonic-root', str(args.sonic_root),
                         '--humanoidbench-scene', 'factory', '--task', 'I01', '--publish-data',
                         '--teleop-source', 'external', '--duration', '1', '--isaac-python', sys.executable,
                         '--inprocess-viewer', '--sonic-backend', 'tensorrt',
                         '--factory-background-physics', profile, '--output-dir', str(output)])
        except RuntimeError as exc:
            error = str(exc)
    report = json.loads((output/'teleop_report.json').read_text())
    if profile == 'full':
        assert error and '250 ms behind SONIC' in error, (error, report['status'])
    else:
        assert error is None and report['status'] == 'duration_complete', (error, report['status'])
        assert report['sessions'][0]['max_physics_lag_s'] < .25
        assert report['sessions'][0]['stage_timing']['physics_and_motor_pd']['calls'] >= 50
    return {'fixture': 'synthetic paced SONIC/transport and 6 ms UI, actual main loop/physics/tactile',
            'status': report['status'], 'error': error, 'sim_time_s': report['sim_time_s'],
            'max_lag_s': report['sessions'][0]['max_physics_lag_s'],
            'stage_timing': report['sessions'][0]['stage_timing']}


def check_render_mirror(args):
    from humanoidbench.dual_engine import DualEngine
    from g1_humanoidbench_tasks import apply_usd_model_overrides
    from g1_humanoidbench_camera_mounts import attach_usd_camera_mounts
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(args.humanoidbench_root/'isaac_assets/factory/dual_render.usdc'))
    stage.SetEditTarget(stage.GetSessionLayer())
    engine = DualEngine('factory', stage, robot=True, task='I01')
    try:
        initial = engine.env.data.xpos.copy()
        configure(engine.env)
        attach_camera_mounts(engine.env)
        apply_usd_model_overrides(engine)
        attach_usd_camera_mounts(stage, engine.env.model)
        model, data = engine.env.model, engine.env.data
        assert model.nv == 478
        for name in engine.env.model_fixed_free_bodies:
            body = model.body(name).id
            np.testing.assert_allclose(data.xpos[body], initial[body], atol=1e-11)
            prim = stage.GetPrimAtPath('/World/Bodies/'+name)
            assert UsdGeom.Imageable(prim).ComputeVisibility() == 'inherited'
        source_data = mujoco.MjData(model)
        source_data.qpos[:] = data.qpos
        jid = model.joint('F13_free').id
        source_data.qpos[model.jnt_qposadr[jid]] += .01
        source_data.time = .04
        source = SimpleNamespace(model=model, data=source_data,
                                 whiteboard=SimpleNamespace(erased=engine.env.whiteboard.erased.copy()))
        raw = encode_state(source, 'fixed-factory', 'running', 8)
        data.qpos[:] = 0
        decode_state(raw, engine.env)
        engine.sync()
        errors = engine.pose_error()
        assert errors['position_m'] < 1e-5 and errors['rotation_rad'] < 1e-5
        return {'background_still_visible': True, 'new_dimensions_state_codec': True,
                'target_motion_and_body_poses_synchronized': True, 'pose_errors': errors,
                'actual_rtx_render_tested': False}
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    parser.add_argument('--sonic-root', type=Path, default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    parser.add_argument('--failure-snapshot', type=Path, default=Path(__file__).parent/'g1-humanoidbench-teleop/factory_I01_20261028_193239_1cccca/failure_physics.npz')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.humanoidbench_root))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {'status': 'passed', 'actual_sonic_dds_pico_tested': False, 'actual_gpu_render_tested': False,
              'physics': check_physics(args)}
    report['main_loop_full'] = check_main_loop(args, 'full')
    report['main_loop_fixed'] = check_main_loop(args, 'fixed')
    report['render_mirror'] = check_render_mirror(args)
    (args.output_dir/'validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
