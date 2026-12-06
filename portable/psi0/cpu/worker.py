"""Container worker; imports only the standalone conversion algorithm and fixed wheels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path('/repo/portable/psi0/cpu')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--numbering-version', required=True)
    parser.add_argument('--episodes', type=int, nargs='+', required=True)
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise ValueError('Python -I -B is required')
    mounts = {r.split()[4]:r.split()[5].split(',') for r in Path('/proc/self/mountinfo').read_text().splitlines()}
    for name in ['/', '/repo', '/data', '/deps']:
        if 'ro' not in mounts.get(name, []):
            raise ValueError('Required read-only mount missing: '+name)
    if 'rw' not in mounts.get('/output', []):
        raise ValueError('Explicit writable output mount required')
    interfaces = sorted(p.name for p in Path('/sys/class/net').iterdir())
    if interfaces != ['lo']:
        raise ValueError('Conversion runtime must be network isolated')
    runner = runpy.run_path(str(HERE/'run.py'))
    runner['implementation']()
    dependencies = runpy.run_path(str(HERE/'dependencies.py'))
    frozen = dependencies['verify'](Path('/deps'))
    subprocess.run([sys.executable, '-I', '-B', '-m', 'pip', '--isolated', 'install',
                    '--no-index', '--no-deps', '--no-cache-dir', '--no-compile', '--require-hashes',
                    '--find-links=/deps', '--target=/tmp/packages',
                    '-r', '/repo/portable/psi0/requirements.lock'], check=True)
    sys.path.insert(0, '/tmp/packages')
    import numpy, pyarrow, av
    for m in [numpy, pyarrow, av]:
        if not Path(m.__file__).resolve().is_relative_to('/tmp/packages'):
            raise ValueError('Dependency came from outside the explicit temporary install')
    converter = runpy.run_path('/repo/portable/psi0/convert.py')
    report = converter['convert']('/data', '/output/view', args.task_id, args.numbering_version, args.episodes)
    report['environment'] = {'image':os.environ['DOJO_IMAGE'], 'python':sys.version,
        'network_interfaces':interfaces, 'read_only_inputs':True, 'gpu_used':False,
        'training_sources_imported':False, 'dependencies_manifest_sha256':dependencies['digest'](HERE/'dependencies.json'),
        'dependencies':{m.__name__:{'version':m.__version__,'file':m.__file__} for m in [numpy,pyarrow,av]},
        'implementation_lock_sha256':dependencies['digest'](HERE/'implementation.json')}
    Path('/output/conversion.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['status','episodes','frames','source_unchanged']}))


if __name__ == '__main__':
    main()
