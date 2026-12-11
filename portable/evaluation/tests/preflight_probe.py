"""Run original preflight with a read-only recorder immediately after settling."""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--toolkit', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.toolkit))
    from core import read
    request = read(args.request); config = read(request['capture_config'])
    sys.path[:0] = [request['service_dir'], config['batch_dir'], config['scoring_dir'],
                    config['humanoidbench_dir'], config['controller_dir']]
    import numpy as np
    import native_worker
    original = native_worker.settle
    def record_after_settle(env, adapter, encoder, controller):
        original(env, adapter, encoder, controller)
        np.savez_compressed(Path(request['run_dir'])/'settled-state.npz',
                            qpos=env.data.qpos.copy(), qvel=env.data.qvel.copy(),
                            ctrl=env.data.ctrl.copy(), time=np.asarray(env.data.time))
    native_worker.settle = record_after_settle
    from random_start import generate
    from simulation_worker import preflight
    generate(request, config)
    preflight(request, config)


if __name__ == '__main__':
    main()
