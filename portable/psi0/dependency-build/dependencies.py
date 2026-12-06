"""Fetch fixed inputs, verify identities, or build three dependencies offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

HERE = Path(__file__).resolve().parent


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def explicit(value, exists=True):
    p = Path(value)
    if not p.is_absolute() or any(x.is_symlink() for x in [p, *p.parents]):
        raise ValueError('Use an absolute path without symlinks')
    return p.resolve(strict=exists)


def new_output(value, protected):
    p = explicit(value, False)
    if p.exists() or not p.parent.is_dir():
        raise ValueError('Output must be new, under an existing directory')
    if any(x.name.startswith('Dataset.v') for x in [p, *p.parents]):
        raise ValueError('Output cannot be inside the original dataset')
    if any(p.is_relative_to(x) or x.is_relative_to(p) for x in protected):
        raise ValueError('Output overlaps an input or recipe')
    return p


def verify(inputs, recipe):
    for row in recipe['inputs']:
        rel = Path(row['path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe input manifest path')
        p = explicit(str(inputs / rel))
        if not p.is_relative_to(inputs) or not p.is_file() or p.stat().st_size != row['bytes'] or sha(p) != row['sha256']:
            raise ValueError('Input identity differs: ' + row['path'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['fetch', 'verify', 'build'])
    parser.add_argument('--inputs')
    parser.add_argument('--output')
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError('Run with python3 -I -B')
    recipe = json.loads((HERE / 'build-inputs.json').read_text())
    if args.mode == 'fetch':
        if not args.output or args.inputs:
            parser.error('fetch requires --output and no --inputs')
        output = new_output(args.output, [HERE])
        if shutil.disk_usage(output.parent).free < 2 * sum(r['bytes'] for r in recipe['inputs']):
            raise ValueError('Insufficient input download space')
        for row in recipe['inputs']:
            rel = Path(row['path'])
            if rel.is_absolute() or '..' in rel.parts or not row['url'].startswith('https://'):
                raise ValueError('Unsafe input source')
        output.mkdir()
        for row in recipe['inputs']:
            p = output / row['path']; p.parent.mkdir(parents=True, exist_ok=True)
            part = p.with_name(p.name + '.part')
            size = 0
            with urllib.request.urlopen(row['url'], timeout=45) as response, part.open('xb') as f:
                while True:
                    data = response.read(1048576)
                    if not data:
                        break
                    size += len(data)
                    if size > row['bytes']:
                        raise ValueError('Download exceeds declared size')
                    f.write(data)
            if size != row['bytes'] or sha(part) != row['sha256']:
                raise ValueError('Download identity differs: ' + row['path'])
            part.rename(p)
        verify(output, recipe)
        (output / 'download-receipt.json').write_text(json.dumps({'status': 'verified', 'authenticated': False,
            'inputs': recipe['inputs'], 'manifest_sha256': sha(HERE / 'build-inputs.json')}, indent=2) + '\n')
        print('8 inputs downloaded and verified; nothing installed')
        return
    if not args.inputs:
        parser.error('verify/build require --inputs')
    inputs = explicit(args.inputs)
    verify(inputs, recipe)
    if args.mode == 'verify':
        print('8 input identities verified')
        return
    if not args.output:
        parser.error('build requires --output')
    output = new_output(args.output, [HERE, inputs])
    if shutil.disk_usage(output.parent).free < 32 * 1024**2:
        raise ValueError('Build output needs at least 32 MiB free')
    image = recipe['builder_image']
    metadata = json.loads(subprocess.check_output(['docker', '--context', 'default', 'image', 'inspect', image]))[0]
    if metadata['Architecture'] != 'amd64' or metadata['Os'] != 'linux' or image not in metadata.get('RepoDigests', []):
        raise ValueError('Pinned compiler image identity/platform differs')
    if any(',' in str(p) or '\n' in str(p) for p in [HERE, inputs, output]):
        raise ValueError('Docker mount paths cannot contain comma or newline')
    output.mkdir(); (output / 'wheels').mkdir()
    argv = ['docker', '--context', 'default', 'run', '--rm', '--pull=never', '--platform=linux/amd64',
            '--network=none', '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges',
            '--user', f'{os.getuid()}:{os.getgid()}', '--memory=2g', '--cpus=2', '--pids-limit=128',
            '--tmpfs', '/tmp:rw,exec,nosuid,size=1g,mode=1777', '--workdir', '/tmp',
            '--mount', f'type=bind,src={HERE},dst=/recipe,readonly',
            '--mount', f'type=bind,src={inputs},dst=/inputs,readonly',
            '--mount', f'type=bind,src={output},dst=/output', image,
            '/usr/local/bin/python', '-I', '-B', '/recipe/worker.py']
    with (output / 'build.log').open('x') as log:
        result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT)
    (output / 'container-receipt.json').write_text(json.dumps({'argv': argv, 'image_id': metadata['Id'],
        'image_bytes': metadata['Size'], 'exit_code': result.returncode,
        'manifest_sha256': sha(HERE / 'build-inputs.json'), 'worker_sha256': sha(HERE / 'worker.py')}, indent=2) + '\n')
    if result.returncode:
        raise RuntimeError('Offline build failed; see the explicit output build.log')
    for row in json.loads((HERE / 'derived-wheels.json').read_text()):
        p = output / 'wheels' / row['file']
        if p.stat().st_size != row['bytes'] or sha(p) != row['sha256']:
            raise ValueError('Build differs from the derived lock: ' + row['file'])
    print('Three wheels built offline; GPU/runtime acceptance not implied')


if __name__ == '__main__':
    main()
