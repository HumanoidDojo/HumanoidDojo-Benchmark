#!/usr/bin/env python3
"""Score frozen evidence in an explicitly selected Python, without Docker."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', required=True,
                        choices=['main', 'full40', 'fivefinger', 'dex', 'tac', 'real', 'verify'])
    parser.add_argument('--input', type=Path, help='Existing, unchanged evidence directory')
    parser.add_argument('--output', type=Path, help='New results directory')
    parser.add_argument('--python', type=Path, default=Path(sys.executable),
                        help='Python in the selected Conda environment; Main needs only the standard library')
    parser.add_argument('--check', action='store_true', help='Verify scoring source identities without scoring a rollout')
    parser.add_argument('--scenes', type=Path, help='Legacy argument; scene data stays external')
    parser.add_argument('--task')
    parser.add_argument('--variant', choices=['fivefinger', 'gripper'], help='Explicit Dex/Tac hand variant; Tac requires it')
    parser.add_argument('--trial', type=int)
    parser.add_argument('--checkpoint')
    parser.add_argument('--native-library', type=Path, help='Explicitly built snapshot library for lossless fivefinger replay')
    args = parser.parse_args(argv)
    sys.path.insert(0, str(PACKAGE / 'python'))
    from sources import availability
    suite = args.suite
    if suite == 'verify':
        parser.error('Legacy container verification is not native runtime acceptance. Use --suite main --check '
                     'for source identities and tests/test_scoring_portability.py for baseline scoring comparisons.')
    status = availability(suite, args.variant)
    if args.check:
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return 0 if status['available'] else 2
    if not status['available']:
        parser.error(status['reason'])
    if args.input is None or args.output is None:
        parser.error('--input and --output are required unless --check is selected')
    source = args.input.expanduser().resolve(strict=True)
    output = args.output.expanduser().absolute()
    python = args.python.expanduser().absolute()  # Preserve a Conda/venv symlink.
    if not source.is_dir():
        parser.error('Input must be a directory')
    if not python.is_file() or not os.access(python, os.X_OK):
        parser.error('--python must name an existing executable')
    if (suite in ('fivefinger', 'dex') or (suite=='tac' and args.variant=='fivefinger')) and (args.task not in ('S01', 'S02', 'S03', 'S04') or args.trial not in range(20) or not args.checkpoint):
        parser.error('fivefinger requires --task --trial 0..19 --checkpoint')
    if output.exists() or output.is_symlink():
        parser.error('Output must be a new directory')
    output = output.resolve()
    protected = [PACKAGE, source] + ([args.scenes.resolve(strict=True)] if args.scenes else [])
    for path in protected:
        if output.is_relative_to(path) or path.is_relative_to(output):
            parser.error('Output must be separate from input, scenes and scoring code')
    if any(path.name.startswith('Dataset.v') for path in [output, *output.parents]):
        parser.error('Output cannot be inside the original dataset')
    output.mkdir(parents=True)
    request = dict(suite=suite, variant=args.variant, task=args.task, trial=args.trial, checkpoint=args.checkpoint,
                   input=str(source), output=str(output))
    (output / 'request.json').write_text(json.dumps(request, indent=2) + '\n')
    command = [str(python), '-I', '-B', str(PACKAGE / 'bootstrap.py'),
               '--request', str(output / 'request.json')]
    (output / 'launch.json').write_text(json.dumps(dict(
        backend='conda', python=str(python), command=command, docker_used=False,
        python_isolated=True, input_write_operations=False, sources=status), indent=2) + '\n')
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
                       MUJOCO_GL='disable', OPENBLAS_NUM_THREADS='1')
    for key in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'LD_PRELOAD'):
        environment.pop(key, None)
    if args.native_library:
        environment['HUMANOIDDOJO_SCORING_NATIVE'] = str(args.native_library.expanduser().absolute())
    with (output / 'scoring.log').open('w') as log:
        result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    (output / 'exit.json').write_text(json.dumps(dict(exit_code=result.returncode)) + '\n')
    print(json.dumps(dict(exit_code=result.returncode, output=str(output)), ensure_ascii=False))
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
