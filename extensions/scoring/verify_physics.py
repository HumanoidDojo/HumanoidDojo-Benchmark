"""Check native state replay and original fivefinger observers on pinned scenes.

This executes two control ticks of synthetic physics, not a model-policy rollout.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', required=True, type=Path, help='Installed fivefinger-cpu bundle root')
    parser.add_argument('--native-library', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='New validation output directory')
    parser.add_argument('--task', choices=['S01', 'S02', 'S03', 'S04'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    scenes = args.scenes.expanduser().resolve(strict=True)
    output = args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        parser.error('--output must be a new directory')
    for protected in (PACKAGE, scenes):
        if output.resolve().is_relative_to(protected) or protected.is_relative_to(output.resolve()):
            parser.error('Validation output must be separate from scoring sources and scenes')
    output.mkdir(parents=True)
    if not args.task:
        checks = {}
        for task in ('S01', 'S02', 'S03', 'S04'):
            command = [sys.executable, '-I', '-B', str(Path(__file__).absolute()),
                       '--scenes', str(scenes), '--native-library', str(args.native_library.absolute()),
                       '--output', str(output / task), '--task', task]
            with (output / (task + '.log')).open('w') as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(task + ' synthetic physics check failed; see ' + str(output / (task + '.log')))
            checks[task] = json.loads((output / task / 'verification.json').read_text())
        summary = dict(status='passed', checks=checks, formal_policy_rollout=False,
                       scope='Pinned-scene two-control-tick observer and native replay checks only; '
                             'not six-model acceptance or task success evaluation')
        (output / 'verification.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary, indent=2))
        return
    # Import only hash-verified scene code in each separate worker.
    manifest = json.loads((REPO / 'resources/scene-bundles/fivefinger-cpu.json').read_text())
    for row in manifest['code_files']:
        relative = row['path'].removeprefix('bundle/')
        if not relative.startswith('python/'):
            continue
        path = scenes / relative
        if not path.is_file() or path.stat().st_size != row['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Installed scene Python source identity mismatch: ' + relative)
    os.environ['HUMANOIDDOJO_SCORING_NATIVE'] = str(args.native_library.expanduser().absolute())
    sys.path.insert(0, str(PACKAGE / 'python'))
    import verify_scoring
    verify_scoring.B, verify_scoring.O, verify_scoring.SCENES = PACKAGE, output, scenes
    with tempfile.TemporaryDirectory(prefix='dojo-scoring-physics-') as scratch:
        verify_scoring.SCRATCH = Path(scratch)
        result = verify_scoring.physical(args.task)
    result.update(status='passed', formal_policy_rollout=False)
    (output / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
