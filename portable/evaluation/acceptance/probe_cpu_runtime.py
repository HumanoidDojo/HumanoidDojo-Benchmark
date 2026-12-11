"""Check a CPU runtime against an existing immutable reset, without rendering."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from core import read, write, sha
from execution import identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    request = read(args.request); config = read(request['capture_config'])
    sys.path[:0] = [request['service_dir'], config['batch_dir'], config['scoring_dir'],
                    config['humanoidbench_dir'], config['controller_dir']]
    import numpy as np
    import onnxruntime
    from native_worker import load_environment, restore, settle
    from g1_humanoidbench_bridge import SonicAdapter
    from sonic_policy_backend import SonicMotionEncoder, SonicPolicyBackend
    task = read(config['assets_manifest'])['tasks'][request['internal_task']]
    case = task['cases'][request['trial']]
    initial_hash = sha(Path(case['path']))
    env = load_environment(task)
    controller = None
    try:
        adapter = SonicAdapter(env, Path(config['sonic_root']))
        restore(env, adapter, case)
        if request['internal_task'] in config.get('camera_overrides', {}):
            from camera_profile import apply_camera
            apply_camera(env, config['camera_overrides'][request['internal_task']])
        encoder = SonicMotionEncoder(sonic_root=Path(config['sonic_root']))
        controller = SonicPolicyBackend(env.model, env.data, adapter, sonic_root=Path(config['sonic_root']))
        settle(env, adapter, encoder, controller)
        arrays = dict(qpos=env.data.qpos.copy(), qvel=env.data.qvel.copy(),
                      ctrl=env.data.ctrl.copy(), time=np.asarray(env.data.time),
                      decoder_last_action=controller.last_action.copy())
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError('Non-finite original controller state')
        np.savez_compressed(args.output/'state.npz', **arrays)
        if sha(Path(case['path'])) != initial_hash:
            raise ValueError('Original reset evidence was modified')
        write(args.output/'probe.json', dict(status='passed', environment=identity(sys.executable),
            onnxruntime_version=onnxruntime.__version__, onnxruntime_build=onnxruntime.get_build_info(),
            initial_state_sha256=initial_hash, controller_preparation_physics_steps=1000,
            scope='Runtime provisioning/control compatibility only; no renderer, VLA or task acceptance'))
    finally:
        if controller is not None:
            controller.close()
        env.close()


if __name__ == '__main__':
    main()
