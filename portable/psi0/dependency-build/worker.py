"""Offline builder executed only inside the pinned Python compiler image."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(argv):
    subprocess.run(argv, check=True)


def main():
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise RuntimeError('Use Python -I -B')
    recipe = json.loads(Path('/recipe/build-inputs.json').read_text())
    for row in recipe['inputs']:
        p = Path('/inputs') / row['path']
        if p.stat().st_size != row['bytes'] or sha(p) != row['sha256']:
            raise ValueError('Changed input: ' + row['path'])
    os.environ.update(SOURCE_DATE_EPOCH=recipe['source_date_epoch'], PYTHONHASHSEED='0',
                      PYTHONDONTWRITEBYTECODE='1', PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
                      PIP_CONFIG_FILE='/dev/null', HOME='/tmp/home', TZ='UTC', LC_ALL='C.UTF-8',
                      CFLAGS='-g0 -ffile-prefix-map=/tmp=/build')
    Path('/tmp/home').mkdir()
    run([sys.executable, '-I', '-B', '-m', 'venv', '/tmp/build-env'])
    python = '/tmp/build-env/bin/python'
    records = []
    for package in recipe['packages']:
        # Exact build tools, offline; no dependency resolution for target packages.
        lock = Path('/tmp/build-tools.lock')
        rows = [r for r in recipe['inputs'] if r['path'].startswith('build-tools/') and
                (not Path(r['path']).name.startswith('setuptools-') or
                 Path(r['path']).name.startswith('setuptools-' + package['setuptools'] + '-'))]
        lock.write_text(''.join('/inputs/' + r['path'] + ' --hash=sha256:' + r['sha256'] + '\n' for r in rows))
        run([python, '-I', '-B', '-m', 'pip', 'install', '--no-index', '--no-deps', '--no-compile',
             '--require-hashes', '-r', str(lock)])
        destination = Path('/tmp/source')
        if destination.exists():
            shutil.rmtree(destination)  # This container's temporary source copy only.
        destination.mkdir()
        with tarfile.open(Path('/inputs/sources') / package['archive']) as archive:
            archive.extractall(destination, filter='data')
        children = list(destination.iterdir())
        if len(children) != 1 or not children[0].is_dir():
            raise ValueError('Expected a single source root')
        run([python, '-I', '-B', '-m', 'pip', 'wheel', '--no-index', '--no-deps',
             '--no-build-isolation', '--no-cache-dir', '--wheel-dir', '/output/wheels', str(children[0])])
        wheel = Path('/output/wheels') / package['expected_filename']
        with zipfile.ZipFile(wheel) as z:
            contents = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if not n.endswith('/')}
            license_files = [n for n in contents if Path(n).name.upper().startswith(('LICENSE', 'NOTICE', 'COPYING'))]
        records.append({'name': package['name'], 'version': package['version'], 'file': wheel.name,
                        'bytes': wheel.stat().st_size, 'sha256': sha(wheel),
                        'historical_sha256': package['historical_sha256'],
                        'matches_historical_wheel': sha(wheel) == package['historical_sha256'],
                        'member_sha256': contents, 'embedded_license_files': license_files})
    licenses = Path('/output/licenses'); licenses.mkdir()
    shutil.copyfile('/inputs/sources/ANTLR4-LICENSE.txt', licenses / 'ANTLR4-LICENSE.txt')
    for record in records:
        with zipfile.ZipFile(Path('/output/wheels') / record['file']) as z:
            for name in record['embedded_license_files']:
                (licenses / (record['name'] + '-' + Path(name).name)).write_bytes(z.read(name))
    report = {'scope': 'offline derived wheel build; not GPU runtime acceptance',
              'builder_image': recipe['builder_image'], 'source_date_epoch': recipe['source_date_epoch'],
              'python': sys.version, 'compiler': subprocess.check_output(['gcc', '--version'], text=True).splitlines()[0],
              'platform': sys.platform, 'wheels': records}
    Path('/output/build-receipt.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
