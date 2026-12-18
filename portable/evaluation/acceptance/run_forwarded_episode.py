"""Run the unchanged Main episode with an explicit external SSH policy socket.

The relay forwards original API bytes. Simulation limits, camera profile,
controller timing and outcome rules are retained. This is an acceptance
topology, not a paper SR/performance baseline.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from core import read, write, sha, validate_model
from formal_scoring import compact
from execution import identity, environment, stop_processes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request', type=Path, required=True)
    p.add_argument('--policy-receipt', type=Path, required=True)
    p.add_argument('--policy-socket', type=Path, required=True)
    p.add_argument('--isaac-python', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--wall-timeout', type=float, default=7200)
    args = p.parse_args()
    for name in ('request', 'policy_receipt', 'policy_socket', 'isaac_python', 'output'):
        setattr(args, name, getattr(args, name).expanduser().absolute())
    if not args.policy_socket.is_socket():
        raise ValueError('Explicit forwarded policy socket is not listening')
    request = read(args.request)
    source = read(args.policy_receipt)
    model = validate_model(source['model'])
    config = read(request['capture_config'])
    args.output.mkdir(parents=True, exist_ok=False)
    short = Path(tempfile.mkdtemp(prefix='dojo-loop-'))
    request.update(run_dir=str(args.output), capture_config=str(args.output/'capture-config.json'),
        checkpoint_descriptor=str(args.output/'checkpoint.json'), policy_socket=str(args.policy_socket),
        render_socket=str(short/'figure.sock'), renderer_output=str(args.output/'renderer'))
    write(args.output/'capture-config.json', config)
    write(args.output/'request.json', request)
    write(args.output/'model.json', model)
    write(args.output/'checkpoint.json', dict(id=model['name'], backend='external_adapter_v1',
        checkpoint_sha256=source['checkpoint_sha256'],
        spec=dict(native_rate_hz=model['action_rate_hz'], action_horizon=model['action_horizon'],
                  raw_state_dim=model['state_dim'], input_joint_names=model['state_joint_names']),
        joint_names=model['state_joint_names']))
    renderer_cmd = [str(args.isaac_python), '-I', '-B', str(HERE/'renderer_worker.py'),
                    '--request', str(args.output/'request.json')]
    simulation_cmd = [sys.executable, '-I', '-B', str(HERE/'simulation_worker.py'),
                      '--request', str(args.output/'request.json')]
    processes, logs = [], []
    report = dict(schema='humanoiddojo-forwarded-policy-episode-v1', status='starting',
        public_task=request['public_task'], internal_task=request['internal_task'],
        model=model['name'], source_version=source['version'], policy_receipt=str(args.policy_receipt),
        checkpoint_sha256=source['checkpoint_sha256'], max_control_steps=request['max_control_steps'],
        max_sim_seconds=request['max_control_steps']/50, control_hz=50, physics_hz=500,
        outer_wall_timeout_s=args.wall_timeout, source_preflight_request=str(args.request),
        policy_environment=source['policy_environment'], simulation_environment=identity(sys.executable),
        isaac_environment=identity(str(args.isaac_python)),
        transport='OpenSSH StreamLocal forwarding of original policy_api bytes',
        formal_baseline=False, performance_comparable_to_local_baseline=False,
        comparison_scope='Policy worker/adapter source version; same frozen Main physics/renderer and actual after-training checkpoint',
        renderer_worker_sha256=sha(HERE/'renderer_worker.py'),
        simulation_worker_sha256=sha(HERE/'simulation_worker.py'),
        source_config_sha256=sha(Path(read(args.request)['capture_config'])))
    write(args.output/'result.json', report)
    write(args.output/'commands.json', dict(renderer=renderer_cmd, simulation=simulation_cmd))
    started = time.monotonic()
    try:
        env = dict(os.environ, OMNI_KIT_ACCEPT_EULA='YES', MUJOCO_GL='disable',
                   PYTHONUNBUFFERED='1', XDG_CACHE_HOME=str(args.output/'cache'))
        for key in ('PYTHONPATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'PYOPENGL_PLATFORM'):
            env.pop(key, None)
        log = (args.output/'renderer.log').open('w'); logs.append(log)
        renderer = subprocess.Popen(renderer_cmd, env=env, start_new_session=True,
                                    stdout=log, stderr=subprocess.STDOUT); processes.append(renderer)
        deadline = time.monotonic()+1200
        while not Path(request['render_socket']).is_socket():
            if renderer.poll() is not None:
                raise RuntimeError('Original renderer failed; inspect renderer.log')
            if time.monotonic()>deadline:
                raise TimeoutError('Renderer outer startup wall timeout')
            time.sleep(.5)
        sim_env = environment(paths=dict(scratch=str(args.output/'simulation-scratch')), python=sys.executable)
        sim_env.update(MUJOCO_GL='disable', GUOBENCH_RENDER_SOCKET=request['render_socket'])
        log = (args.output/'simulation.log').open('w'); logs.append(log)
        simulation = subprocess.Popen(simulation_cmd, env=sim_env, start_new_session=True,
            stdout=log, stderr=subprocess.STDOUT); processes.append(simulation)
        write(args.output/'processes.json', dict(renderer=renderer.pid, simulation=simulation.pid))
        report['status'] = 'running'; write(args.output/'result.json', report)
        deadline = time.monotonic()+args.wall_timeout
        while simulation.poll() is None:
            if renderer.poll() is not None:
                raise RuntimeError('Renderer exited during simulation')
            if time.monotonic()>deadline:
                raise TimeoutError('Explicit outer wall timeout; simulated limit was unchanged')
            time.sleep(.5)
        if simulation.returncode:
            raise RuntimeError('Original simulation failed; inspect simulation.log')
        outcome = read(args.output/'simulation/outcome.json')
        score = compact(read(args.output/'simulation/stage-score.json'))
        status = outcome['status']
        report.update(status='completed', benchmark_outcome=outcome, online_status=status,
                      benchmark_status=score['status'] if status in ('SUCCESS', 'FAILURE', 'REVIEW') else status,
                      scoring_protocol=score['protocol'], stage_score=score, simulated_limit_changed=False)
    except BaseException as error:
        report.update(status='error', error=type(error).__name__+': '+str(error))
        raise
    finally:
        report['local_workers_stopped'] = stop_processes(list(reversed(processes)))
        for log in logs:
            log.close()
        import shutil
        shutil.rmtree(short)
        report['wall_seconds'] = time.monotonic()-started
        write(args.output/'result.json', report)
    print({k:report.get(k) for k in ('status', 'benchmark_status', 'max_sim_seconds', 'wall_seconds')})


if __name__ == '__main__':
    main()
