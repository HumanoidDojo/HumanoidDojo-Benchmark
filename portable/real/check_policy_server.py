"""Load an original Psi0 Real checkpoint and check loopback HTTP; never control hardware."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request


def check(source, run_dir, python, qwen, output, gpu, step=40000, port=28750, timeout=600):
    source, run_dir, qwen = (Path(p).expanduser().resolve(strict=True) for p in (source, run_dir, qwen))
    output = Path(output).expanduser().resolve()
    if output.exists() or any(output == p or output.is_relative_to(p) or p.is_relative_to(output)
                              for p in (source, run_dir, qwen)):
        raise ValueError('Output must be new and separate from software, weights and resources')
    if not gpu.isdigit() or not 0 < port < 65536 or timeout <= 0:
        raise ValueError('Select one GPU index, a valid loopback port and a positive timeout')
    for p in (source/'src/psi/deploy/serve_psi0_sonic.py', qwen/'config.json',
              run_dir/'argv.txt', run_dir/'run_config.json',
              run_dir/f'checkpoints/ckpt_{step}/model.safetensors'):
        if not p.is_file():
            raise ValueError('Required original resource is missing: '+str(p))
    # Avoid accepting an unrelated process's /health response.
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', port))
    output.mkdir(parents=True)
    private = output/'run'
    private.mkdir()
    for name in ('argv.txt', 'run_config.json', 'dataset_statistics.json'):
        if (run_dir/name).is_file():
            shutil.copyfile(run_dir/name, private/name)
    for name in ('checkpoints', 'clip_pooled_cache.pt'):
        if (run_dir/name).exists():
            (private/name).symlink_to(run_dir/name, target_is_directory=(run_dir/name).is_dir())
    arguments = ['serve_psi0_sonic', '--host', '127.0.0.1', '--port', str(port),
                 '--action-exec-horizon', '30', '--policy', 'psi', '--rtc',
                 '--run-dir', str(private), '--ckpt-step', str(step)]
    # This is the same explicit local resource binding as the native Psi0
    # adapter. Neither model source nor checkpoint tensors are rewritten.
    bootstrap = ('import runpy,sys;sys.path[:0]='+repr([str(source/'src'), str(source)])+
                 ';import psi.models.psi0 as native;native.QWEN3VL_VARIANT='+repr(str(qwen))+
                 ';sys.argv='+repr(arguments)+';runpy.run_module("psi.deploy.serve_psi0_sonic",run_name="__main__")')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONNOUSERSITE='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    for key in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'LD_PRELOAD'):
        env.pop(key, None)
    report = dict(schema='humanoiddojo-real-policy-software-check-v1', passed=False,
                  source=str(source), source_sha256=hashlib.sha256((source/'src/psi/deploy/serve_psi0_sonic.py').read_bytes()).hexdigest(),
                  run_dir=str(run_dir), private_run=str(private), qwen_resource=str(qwen),
                  qwen_config_sha256=hashlib.sha256((qwen/'config.json').read_bytes()).hexdigest(),
                  checkpoint_step=step, gpu=gpu, host='127.0.0.1', port=port,
                  hardware_connected=False, original_source_modified=False, original_run_modified=False,
                  scope='Original policy/model/weights load and /health + /info only; no websocket observation, '
                        'camera, DDS initialization, predicted action or robot command.')
    with (output/'server.log').open('w') as log:
        child = subprocess.Popen([str(Path(python).expanduser().absolute()), '-I', '-B', '-u', '-c', bootstrap],
                                 cwd=private, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic()+timeout
        try:
            while child.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as response:
                        health = json.load(response)
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/info', timeout=2) as response:
                        info = json.load(response)
                    if health == {'status': 'ok'} and info.get('run_dir') == str(private):
                        report.update(passed=True, health=health, info=info)
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(1)
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGINT)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)
            report['shutdown_exit_code'] = child.returncode
    (output/'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'run-dir', 'python', 'qwen', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--gpu', required=True, help='One otherwise free physical GPU index')
    parser.add_argument('--step', type=int, default=40000)
    parser.add_argument('--port', type=int, default=28750)
    parser.add_argument('--timeout', type=float, default=600)
    args = parser.parse_args()
    try:
        report = check(args.source, args.run_dir, args.python, args.qwen, args.output,
                       args.gpu, args.step, args.port, args.timeout)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(2, str(error)+'\n')
    print(json.dumps(dict(passed=report['passed'], hardware_connected=False)))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
