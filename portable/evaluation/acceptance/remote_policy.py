"""Explicit SSH acceptance worker; model code and API packets are unchanged."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from core import read, write, sha
import execution


def ticks(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except FileNotFoundError:
        return None


def prepare(args):
    from evaluate import snapshot_checkpoint
    sys.path.insert(0, str(HERE/'tests'))
    from compare_inference import relocate
    job = args.job.absolute()
    job.mkdir(parents=True, exist_ok=False)
    model = read(args.export/'model.json')
    checkpoint = (args.export/'checkpoint').resolve(strict=True)
    rows, checkpoint_hash = snapshot_checkpoint(checkpoint, model)
    python = execution.executable(model['policy_python'], 'remote policy Python')
    template = args.repository/'portable/xr1_h01/runtime-template/runtime'
    reference = job/'reference'; deployment = reference/'deployment'
    deployment.mkdir(parents=True)
    for name in ('policy_server.py', 'office_xr_builder.py'):
        shutil.copyfile(template/'xr1-741/deployment'/name, deployment/name)
    xr = job/'xr'; xr.mkdir()
    shutil.copytree(template/'xr1-assets/source', xr/'source',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (xr/'h01_data.py').symlink_to(template/'xr1-assets/h01_data.py')
    tokenizer = model.get('resources', {}).get('tokenizer')
    if tokenizer:
        (xr/'pretrained').mkdir()
        (xr/'pretrained/paligemma-3b-pt-224').symlink_to(Path(tokenizer), target_is_directory=True)
    resources = job/'resources'; resources.mkdir()
    for name, value in model.get('resources', {}).items():
        (resources/name).symlink_to(Path(value), target_is_directory=Path(value).is_dir())
    exchange = args.socket.parent
    exchange.mkdir(parents=True, exist_ok=False)
    context = dict(checkpoint=str(checkpoint), reference=str(reference), xr=str(xr),
                   source=str(args.repository/model['source']) if model.get('source') else '',
                   resources=model.get('resources', {}), scratch=str(job/'scratch'),
                   exchange=str(exchange), tokenizer=tokenizer or '')
    command = execution.command(python, 'policy', '--spec', job/'model.json', '--socket', args.socket)
    changes = []
    if args.version == 'before':
        legacy = job/'legacy'; (legacy/'adapters').mkdir(parents=True)
        mapping = {'/checkpoint': checkpoint, '/reference': reference, '/xr': xr,
                   '/resources': resources, '/exchange': exchange,
                   '/run-config/model.json': job/'model.json', '/plugin': legacy/'plugin',
                   '/tmp': job/'legacy-tmp'}
        if context['source']:
            mapping['/model-source'] = context['source']
        if tokenizer:
            mapping['/xr/pretrained/paligemma-3b-pt-224'] = Path(tokenizer)
        (job/'legacy-tmp').mkdir()
        toolkit = args.repository/'portable/evaluation'
        for name in ('core.py', 'policy_api.py', 'policy_worker.py'):
            changes.append(relocate(toolkit/name, legacy/name, mapping))
        # This pure relative-path helper needs no container relocation. Keep
        # its original bytes, rather than depending on another toolkit import.
        shutil.copyfile(toolkit/'checkpoint_layout.py', legacy/'checkpoint_layout.py')
        changes.append(dict(source=str(toolkit/'checkpoint_layout.py'),
            source_sha256=sha(toolkit/'checkpoint_layout.py'),
            relocated=str(legacy/'checkpoint_layout.py'),
            relocated_sha256=sha(legacy/'checkpoint_layout.py'),
            modification='byte-identical original dependency copy'))
        for source in (toolkit/'adapters').glob('*.py'):
            changes.append(relocate(source, legacy/'adapters'/source.name, mapping))
        changes.append(relocate(template/'xr1-741/deployment/policy_server.py',
                                deployment/'policy_server.py', mapping))
        command = [python, '-I', '-B', str(legacy/'policy_worker.py')]
    write(job/'model.json', dict(model, runtime_paths=context))
    receipt = dict(schema='humanoiddojo-remote-acceptance-policy-v1', version=args.version,
                   model=model, checkpoint=str(checkpoint), checkpoint_files=rows,
                   checkpoint_sha256=checkpoint_hash, policy_environment=execution.identity(python),
                   gpu=args.gpu, socket=str(args.socket), command=command,
                   runtime_paths=context, relocations=changes,
                   original_source_worker_sha256=sha(args.repository/'portable/evaluation/policy_worker.py'),
                   selected_worker_sha256=sha(Path(command[3])),
                   selected_adapter_sha256=sha(Path(command[3]).parent/'adapters'/(model['factory'].split(':')[0]+'.py')),
                   protocol='Unmodified policy_api packet bytes forwarded by OpenSSH StreamLocal',
                   formal_baseline=False)
    write(job/'launch.json', receipt)
    return receipt


def run(job):
    spec = read(job/'launch.json')
    # The root coordinator reserves this physical GPU. Refuse an accidental
    # overlap rather than terminating another training/evaluation process.
    uuid = subprocess.check_output(['nvidia-smi', '-i', str(spec['gpu']),
        '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader'], text=True).splitlines()
    if any(line.split(',')[0].strip() == uuid for line in active):
        raise RuntimeError('Reserved remote GPU is occupied; coordinate a new window')
    env = execution.environment(spec['model'], spec['runtime_paths'], spec['gpu'],
                                spec['policy_environment']['python'])
    with (job/'policy.log').open('w') as log:
        child = subprocess.Popen(spec['command'], env=env, start_new_session=True,
                                 stdout=log, stderr=subprocess.STDOUT)
        write(job/'process.json', dict(pid=child.pid, process_group=child.pid,
                                      proc_start_ticks=ticks(child.pid)))
        code = child.wait()
        write(job/'exit.json', dict(returncode=code, gpu_process_exited=True))
    return code


def stop(job):
    info = read(job/'process.json')
    pid = info['pid']
    if ticks(pid) is not None and ticks(pid) != info['proc_start_ticks']:
        raise RuntimeError('PID identity changed; refusing to signal a different process')
    if ticks(pid) is not None:
        os.killpg(info['process_group'], signal.SIGTERM)
        deadline = time.monotonic()+30
        while ticks(pid) is not None and time.monotonic()<deadline:
            time.sleep(.25)
        if ticks(pid) is not None:
            os.killpg(info['process_group'], signal.SIGKILL)
    write(job/'stop.json', dict(pid=pid, same_process_identity=True,
                               gpu_process_stopped=ticks(pid) is None))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'run', 'stop'))
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--export', type=Path)
    p.add_argument('--repository', type=Path)
    p.add_argument('--version', choices=('before', 'after'), default='after')
    p.add_argument('--socket', type=Path)
    p.add_argument('--gpu', type=int, default=0)
    args = p.parse_args()
    if args.action == 'prepare':
        if not all((args.export, args.repository, args.socket)):
            p.error('prepare requires --export, --repository and --socket')
        print(json.dumps(prepare(args), indent=2))
    elif args.action == 'run':
        raise SystemExit(run(args.job))
    else:
        stop(args.job)
