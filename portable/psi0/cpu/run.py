"""Run the standalone Psi0 converter with explicit inputs in an offline CPU container."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def paths(source, dependencies, output):
    values = [Path(source), Path(dependencies), Path(output)]
    if not all(p.is_absolute() for p in values):
        raise ValueError('Source, dependencies and output must all be absolute')
    for p in values[:2]:
        if any(q.is_symlink() for q in [p, *p.parents]):
            raise ValueError('Symlink input paths are not accepted')
    source, dependencies = (p.resolve(strict=True) for p in values[:2])
    output = values[2].resolve()
    if not source.is_dir() or not dependencies.is_dir() or output.exists():
        raise ValueError('Existing input directories and a fresh output directory are required')
    for p in [REPO, source, dependencies]:
        if output.is_relative_to(p) or p.is_relative_to(output):
            raise ValueError('Output must not overlap an input or the repository')
    if any(p.name.startswith('Dataset.v') for p in [output, *output.parents]):
        raise ValueError('Output cannot be inside an original Dataset.v* tree')
    if any(',' in str(p) for p in [REPO, source, dependencies, output]):
        raise ValueError('Commas in Docker mount paths are unsupported')
    return source, dependencies, output


def implementation():
    lock = json.loads((HERE / 'implementation.json').read_text())
    for row in lock['files']:
        p = REPO / row['path']
        if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(REPO):
            raise ValueError('Missing or unsafe converter implementation')
        if hashlib.sha256(p.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Converter implementation hash differs: ' + row['path'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['psi0'], required=True)
    parser.add_argument('--source', type=Path, required=True, help='Explicit downloaded task directory containing meta/, data/, videos/')
    parser.add_argument('--dependencies', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--numbering-version', required=True)
    parser.add_argument('--episodes', type=int, nargs='+', required=True)
    args = parser.parse_args()
    source, deps, output = paths(args.source, args.dependencies, args.output)
    implementation()
    helper = runpy.run_path(str(HERE / 'dependencies.py'))
    frozen = helper['verify'](deps)
    cmd = ['/usr/bin/docker', '--context', 'default', 'run', '--rm', '--pull=never',
           '--network=none', '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges',
           '--pids-limit=512', '--memory=4g', '--user', f'{os.getuid()}:{os.getgid()}',
           '--tmpfs', '/tmp:rw,exec,nosuid,size=1g,mode=1777', '--workdir', '/tmp']
    for p, target in [(REPO, '/repo'), (source, '/data'), (deps, '/deps')]:
        cmd += ['--mount', f'type=bind,src={p},dst={target},readonly']
    cmd += ['--mount', f'type=bind,src={output},dst=/output']
    for key, value in {'HOME':'/tmp/home', 'XDG_CACHE_HOME':'/tmp/cache', 'PIP_NO_INDEX':'1',
                       'PYTHONDONTWRITEBYTECODE':'1', 'DOJO_IMAGE':frozen['image']}.items():
        cmd += ['--env', key+'='+value]
    cmd += [frozen['image'], 'python', '-I', '-B', '/repo/portable/psi0/cpu/worker.py',
            '--task-id', args.task_id, '--numbering-version', args.numbering_version,
            '--episodes', *map(str, args.episodes)]
    output.mkdir(parents=True, exist_ok=False)
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit('ERROR: ' + str(exc))
