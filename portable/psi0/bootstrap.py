"""Container-only entry; no package installation into the host or the repository."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path('/repo')
HERE = ROOT/'portable/psi0'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['convert','plan','validate-config','validate-data','train','test'])
    parser.add_argument('--steps', type=int, choices=[50,40000], default=40000)
    parser.add_argument('--export-smoke', action='store_true')
    parser.add_argument('--task-id')
    parser.add_argument('--numbering-version')
    parser.add_argument('--episodes', type=int, nargs='+')
    args = parser.parse_args()
    if args.export_smoke and (args.mode != 'train' or args.steps != 50):
        raise ValueError('Smoke export requires train --steps 50')
    if not sys.flags.isolated or not sys.flags.no_user_site:
        raise RuntimeError('Python isolated mode required')
    if any(Path(p).exists() for p in ['/gaozt-test1','/mnt/pfs','/home/wbc']):
        raise RuntimeError('An original machine root is visible')
    mount_flags = {line.split()[4]:line.split()[5].split(',') for line in Path('/proc/self/mountinfo').read_text().splitlines()}
    for mount in ['/repo', *(['/data'] if args.mode != 'test' else []), *(['/weights','/clip'] if args.mode in {'plan','validate-config','validate-data','train'} else [])]:
        if 'ro' not in mount_flags.get(mount, []):
            raise RuntimeError('Input mount is not read-only: '+mount)
    cluster = None
    if os.environ.get('DOJO_CLUSTER_ROOT') == '/runtime-rootfs':
        sys.path.insert(0, str(HERE))
        from cluster_isolation import validate
        cluster = validate()
    elif 'ro' not in mount_flags.get('/', []) or 'rw' not in mount_flags.get('/output', []):
        raise RuntimeError('Container root/output mount policy differs')
    interfaces = cluster['network_interfaces'] if cluster else sorted(p.name for p in Path('/sys/class/net').iterdir())
    if interfaces != ['lo']:
        raise RuntimeError('Runtime requires a network-isolated container: '+str(interfaces))
    audited = ['run.py','bootstrap.py','common.py','train_entry.py','train.sh','worker.sh','convert.py',
               'contract.json','source-lock.json','gpu/audit.py','smoke_export.py','cluster_isolation.py','driver_bundle.py']
    execution = dict(mode=args.mode,started_at_utc=datetime.now(timezone.utc).isoformat(),
                     image=os.environ.get('DOJO_IMAGE'),python=sys.version,python_isolated=True,
                     network_interfaces=interfaces,mounts={k:v for k,v in mount_flags.items() if k in ['/','/repo','/data','/weights','/clip','/output']},
                     implementation_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in audited})
    if cluster:
        execution['cluster_isolation'] = cluster
    if os.environ.get('DOJO_DRIVER_BUNDLE'):
        if 'ro' not in mount_flags.get('/dojo-driver', []):
            raise RuntimeError('Driver bundle must be read-only')
        execution['driver_bundle'] = json.loads(Path('/dojo-driver/manifest.json').read_text())
    (Path('/output')/'execution.json').write_text(json.dumps(execution,indent=2)+'\n')
    for row in json.loads((HERE/'source-lock.json').read_text()):
        path = ROOT/row['path']
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise RuntimeError('External source import is forbidden')
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise RuntimeError('Archived Psi0 source changed: '+row['path'])
    sys.path.insert(0, str(HERE))
    if args.export_smoke:
        from weights.manage import manifest, check_group
        frozen, identity = manifest()
        checked = [check_group('/weights' if g['id'] == 'foundation' else '/clip', g)
                   for g in frozen['groups']]
        (Path('/output')/'weight-verification.json').write_text(json.dumps(
            dict(manifest_sha256=identity, groups=checked), indent=2)+'\n')
    if args.mode in {'convert','test'}:
        subprocess.run([sys.executable,'-I','-m','pip','install','--disable-pip-version-check','--no-index',
                        '--no-compile','--require-hashes','--find-links',str(ROOT/'benchmark/runtime/wheels'),
                        '--find-links',str(HERE/'wheels'),'--target','/tmp/packages','-r',str(HERE/'requirements.lock')],
                       check=True, stdout=subprocess.DEVNULL)
        sys.path.insert(0, '/tmp/packages')
        import numpy, pyarrow, av
        for mod in (numpy, pyarrow, av):
            if not Path(mod.__file__).resolve().is_relative_to('/tmp/packages'):
                raise RuntimeError('Dependency came from outside offline wheels')
        if args.mode == 'test':
            runpy.run_path(str(HERE/'tests/test_contract.py'), run_name='__main__')
            return
        from convert import convert, write
        result = convert('/data', '/output/view', args.task_id, args.numbering_version, args.episodes)
        result['environment'] = dict(python=sys.version, python_isolated=bool(sys.flags.isolated),
                                     mounts={k:mount_flags[k] for k in ['/','/repo','/data','/output']},
                                     dependencies={m.__name__:dict(version=m.__version__,file=m.__file__) for m in (numpy,pyarrow,av)})
        write('/output/conversion.json', result)
        print(json.dumps({k: result[k] for k in ['status','task_id','episodes','frames','source_unchanged']}))
    else:
        # Environment originates from this explicit container command, never the host shell.
        env = dict(os.environ, PSI_STEPS=str(args.steps), PSI_MODE=args.mode,
                   DOJO_EXPORT_SMOKE='1' if args.export_smoke else '0',
                   WANDB_MODE='offline', WANDB_RESUME='never', TRAIN_STEPS=str(args.steps),
                   BENCHMARK_ONLY='yes' if args.steps == 50 else 'no', GLOBAL_BATCH_SIZE='128')
        for key in ['PYTHONPATH','PYTHONHOME','CONDA_PREFIX','RESUME_CKPT','TS','WANDB_RUN_ID','WANDB_NAME']:
            env.pop(key, None)
        subprocess.run(['bash',str(HERE/'train.sh')],check=True,env=env)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv)>1 else 'unknown'
    status = Path('/output')/'run-status.json'
    status.write_text(json.dumps(dict(status='running',mode=mode))+'\n')
    artifact = {'convert':'conversion.json','test':'tests.json','plan':'training-plan.json',
                'validate-config':'parsed-config.json','validate-data':'data-validation.json'}.get(mode)
    if artifact:
        (Path('/output')/artifact).unlink(missing_ok=True)
    if mode in {'validate-config','validate-data'}:
        for name in ['parsed-config.json','environment.json']:
            (Path('/output')/name).unlink(missing_ok=True)
    try:
        main()
    except BaseException as exc:
        status.write_text(json.dumps(dict(status='failed',mode=mode,error=str(exc)))+'\n')
        raise
    else:
        status.write_text(json.dumps(dict(status='passed',mode=mode))+'\n')
