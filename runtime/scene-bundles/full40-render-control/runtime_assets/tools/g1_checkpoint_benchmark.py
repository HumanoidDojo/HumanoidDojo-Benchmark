#!/usr/bin/env python3
"""Verified checkpoint transfer and model-plugin Benchmark evaluation.

fetch: SSH/rsync inference files with remote/local SHA256 verification.
run: reuse g1-policy-v1, SONIC execution and the independent native scorer.
report: publish measured results; missing/invalid scores remain unavailable.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time

from g1_scoring_runtime import resolve_scoring_timeout, resolve_execution_limits

HERE = Path(__file__).resolve().parent


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


REMOTE_INVENTORY = r'''
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve(strict=True)
step = int(json.loads((root/'trainer_state.json').read_text())['global_step'])
if step != int(sys.argv[2]):
    raise ValueError('Checkpoint global_step mismatch: '+str(step))
index = root/'model.safetensors.index.json'
weights = sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.exists() else ['model.safetensors']
required = ['config.json', 'processor_config.json', 'statistics.json', 'embodiment_id.json', 'trainer_state.json']+weights
files = set(required)
# Keep small root metadata and experiment configuration; omit optimizer states.
files.update(p.name for p in root.iterdir() if p.is_file())
if (root/'experiment_cfg').exists():
    files.update(str(p.relative_to(root)) for p in (root/'experiment_cfg').rglob('*') if p.is_file())
rows = []
for name in sorted(files):
    path = (root/name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or '\n' in name:
        raise ValueError('Invalid checkpoint file: '+name)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    rows.append(dict(path=name, bytes=path.stat().st_size, sha256=digest.hexdigest()))
print(json.dumps(dict(remote_checkpoint=str(root), global_step=step, files=rows)))
'''


def verify_files(root, manifest):
    root = Path(root).resolve()
    if not manifest.get('files'):
        raise ValueError('Empty checkpoint manifest')
    for row in manifest['files']:
        path = (root / row['path']).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Checkpoint path escapes root: ' + row['path'])
        if path.stat().st_size != row['bytes'] or file_sha256(path) != row['sha256']:
            raise ValueError('Checkpoint checksum mismatch: ' + row['path'])
    state = json.loads((root / 'trainer_state.json').read_text())
    if state['global_step'] != manifest['global_step']:
        raise ValueError('Local checkpoint global_step mismatch')


def fetch(args):
    if args.server.startswith('-') or ':' in args.server:
        raise ValueError('--server must be an SSH host/alias, not a path or option')
    root = args.local_checkpoint.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    print('Computing server SHA256 manifest...', flush=True)
    command = shlex.join(['python3', '-', args.remote_checkpoint, str(args.expected_step)])
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                             args.server, command], input=REMOTE_INVENTORY, text=True,
                            stdout=subprocess.PIPE, check=True)
    manifest = json.loads(result.stdout)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.files') as listing:
        listing.write(''.join(row['path'] + '\n' for row in manifest['files']))
        listing.flush()
        subprocess.run(['rsync', '-a', '--checksum', '--partial', '--protect-args',
                        '--info=progress2', '--files-from=' + listing.name,
                        '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30',
                        args.server + ':' + manifest['remote_checkpoint'] + '/', str(root) + '/'], check=True)
    record_verified(root, manifest, args.server)


def record_verified(root, manifest, server):
    print('Verifying local SHA256...', flush=True)
    verify_files(root, manifest)
    manifest = dict(manifest, schema_version='g1-checkpoint-transfer-v1', server=server,
                    local_checkpoint=str(Path(root).resolve()), verified=True,
                    verified_at=datetime.now(timezone.utc).isoformat(),
                    scope='inference weights, processor, statistics and training metadata; optimizer state excluded')
    save_json(Path(root) / 'transfer_verified.json', manifest)
    print(json.dumps(dict(checkpoint=str(root), global_step=manifest['global_step'],
                          verified=True, bytes=sum(r['bytes'] for r in manifest['files'])), indent=2))


def build_eval_command(args, config, evaluation):
    runtime = config['runtime']
    limits = resolve_execution_limits(getattr(args, 'max_control_steps', None), args.max_sim_seconds)
    budget_args = (['--max-control-steps', str(limits['max_control_steps'])] if limits['max_control_steps'] is not None
                   else ['--max-sim-seconds', str(limits['max_sim_seconds']), '--scoring-timeout', str(limits['scoring_timeout'])])
    return [str(Path(runtime['humanoidbench_root']) / '.venv/bin/python'), '-u',
            str(HERE / 'g1_humanoidbench_eval.py'), '--policy-runner', 'g1_sonic_policy_runner:run',
            '--policy-config', str(args.policy_config.resolve()), '--scene', args.scene,
            '--task', args.task, '--episodes', str(args.episodes),
            '--randomization-seed', str(args.seed), '--quality-reference-policy', 'dataset_trajectories',
            '--quality-reference', str(args.quality_reference.resolve()),
            *budget_args,
            '--appearance-profile', args.appearance_profile, '--output-dir', str(evaluation),
            '--spatial-randomization' if args.spatial_randomization else '--no-spatial-randomization']


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


WARMUP = r'''
import json, sys, time
import numpy as np
from g1_policy_api import Episode, load_policy, observation_from_state
config = json.load(open(sys.argv[1]))
episode = Episode('warmup-only', sys.argv[2], sys.argv[3], config['task_prompts'][sys.argv[3]], 0)
policy = load_policy(config['policy'])
try:
    provenance = policy.reset(episode)
    state = dict(body_q=np.zeros(29), left_hand_q=np.zeros(7), right_hand_q=np.zeros(7), base_quat=[1,0,0,0])
    obs = observation_from_state(np.zeros((480,640,3),np.uint8), state, episode, time.time(), time.monotonic())
    start = time.monotonic()
    chunk = policy.predict(obs).validated()
    result = dict(scope='synthetic inference warmup only; no task execution', provenance=provenance,
                  seconds=time.monotonic()-start, horizon=len(chunk.motion_token))
    json.dump(result, open(sys.argv[4],'w'), ensure_ascii=False, indent=2)
finally:
    policy.close()
'''


def run(args):
    resolve_execution_limits(args.max_control_steps, args.max_sim_seconds)
    config = json.loads(args.policy_config.read_text())
    from g1_policy_api import API_VERSION
    if config.get('api_version') != API_VERSION or args.task not in config.get('task_prompts', {}):
        raise ValueError('Policy API or explicit task prompt missing from config')
    runtime = config['runtime']
    if args.episodes < 1 or args.seed < 0:
        raise ValueError('Episodes/deadline must be positive; seed must be nonnegative')
    # Preserve existing collection; SonicProcess acquires its own lock later.
    subprocess.run(['flock', '-n', str(HERE / '.g1_sonic.lock'), '-c', 'true'], check=True)
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    evaluation = root / 'evaluation'
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               NO_ALBUMENTATIONS_UPDATE='1', TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               PYTHONPATH=os.pathsep.join([str(HERE), *runtime.get('python_paths', []),
                                          os.environ.get('PYTHONPATH', '')]))
    local = HERE.parent / 'groot-sonic-local'
    env['HF_HUB_CACHE'] = str(local / 'models/hub')
    server = evaluator = None
    try:
        if args.serve_gr00t:
            if config['policy']['factory'] != 'policy_adapters.groot_sonic:create':
                raise ValueError('--serve-gr00t requires the GR00T adapter; other plugins own their server')
            from g1_policy_checkpoint_identity import checkpoint_identity
            parameters = config['policy']['parameters']
            if parameters.get('require_model_info') is not True:
                raise ValueError('--serve-gr00t requires require_model_info=true')
            identity = checkpoint_identity(parameters['checkpoint'])
            if identity['global_step'] != parameters.get('expected_global_step'):
                raise ValueError('Selected checkpoint does not match expected_global_step')
            host, port = parameters.get('host', '127.0.0.1'), int(parameters['port'])
            with socket.socket() as probe:
                probe.bind((host, port))  # Never replace someone else's running server.
            command = [runtime['policy_python'], '-u', str(local / 'scripts/serve_benchmark_policy.py'),
                       '--checkpoint', identity['checkpoint'], '--host', host, '--port', str(port)]
            rtc = parameters.get('rtc', {})
            if rtc.get('enabled'):
                command += ['--rtc', '--rtc-ramp-rate', str(rtc.get('ramp_rate', 2.0))]
            save_json(root / 'checkpoint_identity.json', identity)
            with (root / 'server.log').open('w') as log:
                server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 300
            print('Loading selected model; server log: ' + str(root/'server.log'), flush=True)
            while True:
                if server.poll() is not None:
                    raise RuntimeError('Model server exited; inspect server.log')
                try:
                    with socket.create_connection((host, port), timeout=1):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Model server startup exceeded 300 seconds')
                    time.sleep(1)
            with (root / 'warmup.log').open('w') as log:
                subprocess.run([runtime['policy_python'], '-c', WARMUP, str(args.policy_config.resolve()),
                                args.scene, args.task, str(root / 'warmup.json')], env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
        command = build_eval_command(args, config, evaluation)
        save_json(root / 'invocation.json', dict(command=command, policy_config=config,
                    policy_config_sha256=file_sha256(args.policy_config),
                    launcher_sha256=file_sha256(__file__)))
        print('Starting Benchmark: ' + shlex.join(command), flush=True)
        with (root / 'evaluation.log').open('w') as log:
            evaluator = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            code = evaluator.wait()
        if (evaluation / 'results.json').exists():
            report(evaluation, root)
        return code
    except KeyboardInterrupt:
        if evaluator is not None and evaluator.poll() is None:
            evaluator.send_signal(signal.SIGINT)
            try:
                evaluator.wait(timeout=30)
            except subprocess.TimeoutExpired:
                stop(evaluator)
        return 130
    finally:
        stop(evaluator)
        stop(server)


def report(evaluation, destination=None):
    evaluation = Path(evaluation).resolve()
    destination = Path(destination or evaluation)
    raw = json.loads((evaluation / 'results.json').read_text())
    summary, rows = raw['summary'], raw['results']
    reasons = Counter(e.get('code', 'unknown') for r in rows
                      for e in r.get('scoring', {}).get('fatal_events', []))
    verified = sum(r.get('policy_diagnostics', {}).get('model', {}).get('checkpoint_verified') is True for r in rows)
    payload = dict(schema_version='g1-checkpoint-benchmark-report-v1', evaluation=str(evaluation),
                   summary=summary, fatal_event_counts=dict(reasons), verified_model_attempts=verified,
                   results_sha256=file_sha256(evaluation/'results.json'),
                   scope='Selected task/model only; missing scores retained as null. No 40-task score inferred.')
    save_json(destination / 'benchmark_report.json', payload)
    def value(v):
        return '未提供' if v is None else html.escape(str(v))
    cells = []
    for i, row in enumerate(rows):
        score = row.get('scoring', {})
        failures = ', '.join(e.get('message', e.get('code', '')) for e in score.get('fatal_events', []))
        phases = ', '.join(p['id'] for p in score.get('phases', []) if p.get('complete'))
        cells.append('<tr>' + ''.join('<td>'+value(v)+'</td>' for v in
                     (i+1, row.get('task_id'), row['status'], score.get('official_score'),
                      row.get('sim_seconds'), phases, failures or row.get('error', ''))) + '</tr>')
    content = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>模型 Benchmark 评估</title>
<style>body{font:16px sans-serif;max-width:1200px;margin:32px auto;padding:16px;color:#182a3b}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd6df;padding:8px;text-align:left}pre{white-space:pre-wrap}a{color:#1465aa}</style>
<h1>模型 Benchmark 评估</h1><p>沿用独立物理判定器与原生评分；模型不提供成功标签。空缺分数显示为“未提供”。</p>'''
    content += '<p>完整运行：'+value(summary.get('run_complete'))+'；成功：'+value(summary.get('successes'))+'/'+value(summary.get('attempts'))+'；有效回合平均分：'+value(summary.get('mean_official_score_all_valid'))+'。</p>'
    content += '<table><tr><th>回合</th><th>任务</th><th>结果</th><th>官方分数</th><th>仿真秒数</th><th>完成阶段</th><th>失败原因</th></tr>'+''.join(cells)+'</table>'
    content += '<h2>完整汇总</h2><pre>'+html.escape(json.dumps(payload, ensure_ascii=False, indent=2))+'</pre></html>'
    (destination/'benchmark_report.html').write_text(content)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('fetch', help='Download inference checkpoint and verify remote/local SHA256')
    p.add_argument('--server', required=True)
    p.add_argument('--remote-checkpoint', required=True)
    p.add_argument('--local-checkpoint', required=True, type=Path)
    p.add_argument('--expected-step', required=True, type=int)
    p = sub.add_parser('verify', help='Verify an existing download against a saved server manifest')
    p.add_argument('--local-checkpoint', required=True, type=Path)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--expected-step', required=True, type=int)
    p.add_argument('--server', required=True)
    p = sub.add_parser('run', help='Run any g1-policy-v1 plugin using the native scorer')
    p.add_argument('--policy-config', required=True, type=Path)
    p.add_argument('--task', required=True)
    p.add_argument('--scene', required=True, choices=('reference_apartment','office','retail','factory'))
    p.add_argument('--quality-reference', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--episodes', default=20, type=int)
    p.add_argument('--seed', default=20261109, type=int)
    p.add_argument('--max-control-steps', type=int, help='Default: 9000 completed control intervals')
    p.add_argument('--max-sim-seconds', type=float,
                   help='Legacy explicit time limit; omitted means 9000 control steps')
    p.add_argument('--appearance-profile', default='original')
    p.add_argument('--spatial-randomization', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--serve-gr00t', action='store_true', help='Own, verify, warm up and stop a local GR00T server')
    p = sub.add_parser('report', help='Summarize an existing run without changing scores')
    p.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'fetch':
        fetch(args)
    elif args.command == 'verify':
        manifest = json.loads(args.manifest.read_text())
        if manifest['global_step'] != args.expected_step:
            raise ValueError('Server manifest global_step mismatch')
        record_verified(args.local_checkpoint, manifest, args.server)
    elif args.command == 'run':
        return run(args)
    else:
        report(args.run_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
