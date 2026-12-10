#!/usr/bin/env python3
"""Build evaluation-only images from repository Dockerfiles, in dependency order."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
RUNTIME = Path(__file__).resolve().parent
MODELS = ('XR1', 'pi05', 'Psi0', 'GR00T', 'XiaomiXR1', 'FastWAM')


def commands(model):
    selected = set(MODELS if model == 'all' else [model])
    base = ROOT/'portable/xr1_h01'
    jobs = [(base/'Dockerfile.sim', 'humanoiddojo-xr1-h01-sim:741-v1', base),
            (base/'Dockerfile.policy', 'humanoiddojo-xr1-h01-policy:741-v1', base)]
    if 'pi05' in selected:
        jobs.append((RUNTIME/'Dockerfile.pi05', 'humanoiddojo-pi05-inference:eval-v1', RUNTIME))
    if selected.intersection({'GR00T', 'Psi0', 'XiaomiXR1'}):
        jobs.append((RUNTIME/'Dockerfile.groot', 'humanoiddojo-gr00t-inference:eval-v1', RUNTIME))
    for key, tag in [('Psi0', 'psi0'), ('XiaomiXR1', 'xiaomi')]:
        if key in selected:
            jobs.append((RUNTIME/'Dockerfile.native', f'humanoiddojo-{tag}-inference:eval-v1', RUNTIME))
    if 'FastWAM' in selected:
        jobs.append((RUNTIME/'Dockerfile.fastwam', 'humanoiddojo-fastwam-inference:eval-v1', RUNTIME))
    return [['docker', 'build', '-f', str(file), '-t', image, str(context)]
            for file, image, context in jobs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=(*MODELS, 'all'), default='XR1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    for command in commands(args.model):
        print(json.dumps(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
