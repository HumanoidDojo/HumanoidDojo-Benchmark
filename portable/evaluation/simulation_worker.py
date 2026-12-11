"""Task-independent capture using the reference physics and outcome observer."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import types

sys.path.insert(0, str(Path(__file__).parent))
from core import read, write
from policy_api import PolicyClient


class DenseRecorder:
    """Retain the entire 50 Hz trajectory and all policy requests for replay."""
    def __init__(self, env, path, **kwargs):
        import mujoco as mj
        from trajectory_archive import HOT_MODEL_FIELDS
        self.env, self.path = env, Path(path)
        self.path.mkdir()
        self.states, self.times, self.inferences = [], [], []
        self.spec = mj.mjtState.mjSTATE_INTEGRATION
        self.fields = HOT_MODEL_FIELDS
        self.manifest = dict(identity=kwargs['identity'], case=kwargs['case'], task_spec=kwargs['task_spec'],
                             schema='local-50hz-mujoco-integration-v1', sample_rate_hz=50,
                             records_every_physics_step=False)
        mj.mj_saveModel(env.model, str(self.path/'scene.mjb'))
        self.initial_digest = self.model_digest()

    def model_digest(self):
        h = hashlib.sha256()
        for name in self.fields:
            if hasattr(self.env.model, name):
                h.update(name.encode())
                h.update(getattr(self.env.model, name).tobytes())
        return h.hexdigest()

    def capture(self, kind, phase, global_step, scored_step):
        import mujoco as mj
        import numpy as np
        if kind == 'inference_state' or kind == 'physics' and global_step % 10:
            return
        at = float(self.env.data.time)
        if self.times and abs(at-self.times[-1]) < 1e-9:
            return
        state = np.empty(mj.mj_stateSize(self.env.model, self.spec))
        mj.mj_getState(self.env.model, self.env.data, state, self.spec)
        if not np.isfinite(state).all():
            raise ValueError('Nonfinite trajectory state')
        self.states.append(state)
        self.times.append(at)

    def control(self, index, command, **kwargs):
        pass

    def inference(self, index, **kwargs):
        import numpy as np
        from PIL import Image
        self.inferences.append({key: kwargs[key] for key in ('state', 'actions', 'seed', 'global_step', 'scored_step', 'latency_s')})
        images = self.path.parent/'observations'
        images.mkdir(exist_ok=True)
        Image.fromarray(kwargs['rgb']).save(images/f'{index:06d}.png')
        if index == 0:
            Image.fromarray(kwargs['rgb']).save(self.path.parent/'first-isaac-observation.png')
            np.savez_compressed(self.path/'first-policy-input-output.npz',
                                rgb=kwargs['rgb'], state=kwargs['state'], actions=kwargs['actions'], seed=kwargs['seed'])
        Image.fromarray(kwargs['rgb']).save(self.path.parent/'latest-isaac-observation.png')
        if index % 25 == 0:
            print(json.dumps(dict(policy_calls=index+1, scored_s=kwargs['scored_step']*.002)), flush=True)

    def close(self, finish_reason, error):
        import numpy as np
        self.capture('terminal', 'scored', 0, 0)
        unchanged = self.model_digest() == self.initial_digest
        np.savez_compressed(self.path/'states.npz', states=np.stack(self.states),
                            timestamps=np.asarray(self.times), state_spec=int(self.spec))
        if self.inferences:
            np.savez_compressed(self.path/'policy-requests.npz',
                **{key: np.asarray([r[key] for r in self.inferences]) for key in self.inferences[0]})
        self.manifest.update(complete=error is None and unchanged, frames=len(self.times),
                             end_time=self.times[-1], finish_reason=finish_reason, error=error)
        write(self.path/'manifest.json', self.manifest)
        write(self.path/'recording.json', dict(sample_rate_hz=50, state_count=len(self.times),
              start_time=self.times[0], end_time=self.times[-1], includes_stance_seconds=2,
              model_static_fields_unchanged=unchanged, policy_calls=len(self.inferences),
              finish_reason=finish_reason, error=error))
        if not unchanged:
            raise ValueError('Mutable model changes require extended recording; replay marked incomplete')


def preflight(request, config):
    import mujoco as mj
    import numpy as np
    from native_worker import paths, load_environment, restore, settle
    from sonic_policy_backend import SonicPolicyBackend, SonicMotionEncoder
    from g1_humanoidbench_bridge import SonicAdapter
    from camera_profile import apply_camera
    paths(config)
    asset = read(config['assets_manifest'])['tasks'][request['internal_task']]
    case = asset['cases'][request['trial']]
    with load_environment(asset) as env:
        adapter = SonicAdapter(env, Path(config['sonic_root']))
        restore(env, adapter, case)
        if request['internal_task'] in config.get('camera_overrides', {}):
            apply_camera(env, config['camera_overrides'][request['internal_task']])
        controller = SonicPolicyBackend(env.model, env.data, adapter, sonic_root=Path(config['sonic_root']))
        encoder = SonicMotionEncoder(sonic_root=Path(config['sonic_root']))
        settle(env, adapter, encoder, controller)
        assert np.isfinite(env.data.qpos).all() and np.isfinite(env.data.qvel).all()
        report = dict(status='passed', public_task=request['public_task'], internal_task=request['internal_task'],
                      random_seed=request['random_seed'], physics_dt=float(env.model.opt.timestep),
                      stance_s=float(env.data.time), model_sha256=asset['model_sha256'],
                      initial_sha256=case['sha256'], grasp_assist=adapter.grasp_assist.enabled,
                      scope='Fresh validated spatial reset, SONIC settling and finite state; no policy or renderer launched')
        write(Path(request['run_dir'])/'preflight.json', report)
        print(json.dumps(report), flush=True)
        controller.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--request', required=True)
    p.add_argument('--preflight', action='store_true')
    args = p.parse_args()
    request = read(args.request)
    config = read(request['capture_config'])
    sys.path[:0] = [request['service_dir'], config['batch_dir'], config['scoring_dir'],
                    config['humanoidbench_dir'], config['controller_dir']]
    if args.preflight:
        from random_start import generate
        generate(request, config)
        preflight(request, config)
        return
    sys.modules['transport'] = types.SimpleNamespace(SocketPolicy=PolicyClient)
    sys.modules['compact_recorder'] = types.SimpleNamespace(CompactRecorder=DenseRecorder)
    from collect_trial import collect
    output = Path(request['run_dir'])/'simulation'
    restore_stage = None
    stage_error = None
    try:
        import outcome_monitor
        from stage_observer import install_outcome_tap
        restore_stage = install_outcome_tap(outcome_monitor, config['scoring_dir'])
    except Exception as error:
        # Stage evidence is auxiliary. A missing package or failed source check
        # never changes the original terminal protocol or prevents collection.
        stage_error = type(error).__name__+': '+str(error)
    try:
        collect(types.SimpleNamespace(config=request['capture_config'], checkpoint=request['checkpoint_descriptor'],
                task=request['internal_task'], trial=request['trial'], output=str(output),
                policy_socket=request.get('policy_socket', '/exchange/policy.sock'), progress=str(Path(request['run_dir'])/'progress.json'),
                max_control_steps=request['max_control_steps'], smoke=False, barrier=None))
    finally:
        if restore_stage is not None:
            try:
                restore_stage()
            except Exception as error:
                stage_error = type(error).__name__+': '+str(error)
        if stage_error is not None:
            write(output/'stage-score.json', dict(schema='humanoiddojo-auxiliary-stage-score-v1',
                  protocol='installed-main-phase-completion-outcome-tap-v1', status='unavailable',
                  error=stage_error, terminal_outcome_is_separate=True, formal_baseline=False))
        # This recorder samples at 50 Hz; do not retain the reference recorder's
        # claims of a lossless 500 Hz trace or its separate 12 fps sample rate.
        for name in ('episode_manifest.json', 'collection.json', 'outcome.json'):
            path = output/name
            if path.is_file():
                row = read(path)
                row.update(local_run=True, formal_baseline=False)
                if name == 'episode_manifest.json':
                    row.update(trajectory_fps=50, formal_denominator=0)
                elif name == 'collection.json':
                    row['recording'] = '50 Hz MuJoCo integration samples and policy requests; no video'
                    row['identity'].update(formal_denominator=0)
                else:
                    row.update(formal_denominator=0)
                write(path, row)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()
