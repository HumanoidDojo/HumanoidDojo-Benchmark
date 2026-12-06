"""Explicit methods-checkout CLI; unavailable backends never access host resources."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from . import __version__

ENABLED = ('doctor', 'tasks', 'models', 'dependencies', 'check', 'data', 'conversion-deps', 'convert', 'training-source', 'training-deps', 'training-wheelhouse', 'training-preflight', 'train', 'infer', 'scenes')
DISABLED = ('eval', 'score', 'score-suite',
            'scene-verify', 'scene-prepare', 'scene-dependencies', 'accept-cpu')


def inside(root, relative):
    path = root / relative
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError('Missing or unsafe candidate file: ' + relative)
    return path


def read(root, relative):
    return json.loads(inside(root, relative).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', action='version', version=__version__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('command', choices=ENABLED + DISABLED)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        if not args.repo.is_absolute():
            raise ValueError('--repo must be an explicit absolute path')
        root = args.repo.resolve(strict=True)
        candidate = read(root, 'release/CANDIDATE.json')
        if candidate.get('version') != __version__ or candidate.get('type') != 'methods_and_interfaces_subset':
            raise ValueError('CLI and candidate identity disagree')
        status = read(root, 'resources/command-status.json')
        if args.command in DISABLED:
            group = next(g for g in status['disabled_groups'].values() if args.command in g['commands'])
            print(json.dumps({'status': 'unavailable_in_methods_candidate', 'command': args.command,
                              'reason': group['reason'], 'required': group['required'],
                              'missing': group['missing_in_subset'], 'next_step': group['acquisition'],
                              'host_fallback_used': False, 'backend_launched': False}, ensure_ascii=False), file=sys.stderr)
            return 2
        if args.command not in ('data', 'convert', 'conversion-deps', 'training-source', 'training-deps', 'training-wheelhouse', 'training-preflight', 'train', 'infer', 'scenes') and args.arguments:
            raise ValueError('Unexpected arguments for ' + args.command)
        if args.command == 'doctor':
            for relative in ('tools/dataset_v4.py', 'tools/check_candidate.py',
                             'benchmark/public/tasks.json', 'datasets/v4/files.json',
                             'datasets/v4/manifest.json', 'resources/model-status.json',
                             'portable/psi0/cpu/run.py', 'portable/psi0/cpu/worker.py',
                             'portable/psi0/cpu/dependencies.py', 'portable/psi0/cpu/dependencies.json',
                             'portable/psi0/cpu/implementation.json',
                             'portable/psi0/source-reconstruction/source.py',
                             'portable/psi0/dependency-build/dependencies.py',
                             'portable/psi0/dependency-build/prepare_wheelhouse.py',
                             'portable/psi0/preparation/training_preflight.py'):
                inside(root, relative)
            print(json.dumps({'status': 'passed', 'version': __version__,
                              'scope': 'methods checkout entry availability only',
                              'enabled_commands': list(ENABLED), 'disabled_commands': list(DISABLED),
                              'psi0_cpu_conversion_available': True,
                              'training_runtime_available': True, 'scoring_runtime_available': False,
                              'psi0_training_preparation_available': True,
                              'psi0_gpu_runtime_accepted': True,
                              'all_model_environments_freshly_installed': False,
                              'anonymous_resource_download_verified': False,
                              'published': False}, ensure_ascii=False, indent=2))
        elif args.command == 'tasks':
            tasks = read(root, 'benchmark/public/tasks.json')
            print(json.dumps({'tasks': tasks['tasks'], 'scene_payloads_included': False}, ensure_ascii=False, indent=2))
        elif args.command == 'models':
            print(json.dumps(read(root, 'resources/model-status.json'), ensure_ascii=False, indent=2))
        elif args.command == 'dependencies':
            print(json.dumps(status, ensure_ascii=False, indent=2))
        else:
            script = inside(root, {'data': 'tools/dataset_v4.py',
                                   'conversion-deps': 'portable/psi0/cpu/dependencies.py',
                                   'convert': 'portable/psi0/cpu/run.py',
                                   'training-source': 'portable/psi0/source-reconstruction/source.py',
                                   'training-deps': 'portable/psi0/dependency-build/dependencies.py',
                                   'training-wheelhouse': 'portable/psi0/dependency-build/prepare_wheelhouse.py',
                                   'training-preflight': 'portable/psi0/preparation/training_preflight.py',
                                   'train': 'tools/model_runtime.py', 'infer': 'tools/model_runtime.py', 'scenes': 'tools/scenes.py', 'check': 'tools/check_candidate.py'}[args.command])
            forwarded = args.arguments
            if forwarded and forwarded[0] == '--':
                forwarded = forwarded[1:]
            if args.command in ('train', 'infer'):
                forwarded = [args.command, *forwarded]
            if args.command == 'training-preflight':
                if any(a == '--repo' or a.startswith('--repo=') for a in forwarded):
                    raise ValueError('training-preflight uses the explicitly selected candidate --repo')
                forwarded = ['--repo', str(root), *forwarded]
            return subprocess.run([sys.executable, '-I', '-B', str(script), *forwarded], cwd=root).returncode
        return 0
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        print('ERROR: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
