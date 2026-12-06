"""Reconstruct the frozen public Psi0 source subset without executing downloaded code."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def absolute(value, exists=True):
    p = Path(value)
    if not p.is_absolute() or any(x.is_symlink() for x in [p, *p.parents]):
        raise ValueError('Use an explicit absolute path without symlinks')
    return p.resolve(strict=exists)


def safe_relative(name):
    p = Path(name)
    if p.is_absolute() or '..' in p.parts or str(p) != name or not p.parts:
        raise ValueError('Unsafe manifest path: ' + name)
    return p


def validate_manifest(manifest):
    seen = set()
    for row in manifest['files']:
        safe_relative(row['path'])
        if row['path'] in seen or row['origin'] not in {'overlay', 'upstream'}:
            raise ValueError('Duplicate path or unknown source origin')
        seen.add(row['path'])
        if row['origin'] == 'upstream':
            safe_relative(row['upstream_path'])
        else:
            p = absolute(str(HERE / 'overlay' / row['path']))
            if p.stat().st_size != row['bytes'] or sha(p) != row['sha256']:
                raise ValueError('Overlay identity differs: ' + row['path'])


def verify_files(output, manifest):
    expected = {row['path'] for row in manifest['files']}
    for row in manifest['files']:
        p = absolute(str(output / row['path']))
        if not p.is_file() or p.stat().st_size != row['bytes'] or sha(p) != row['sha256']:
            raise ValueError('Source identity differs: ' + row['path'])
    actual = set()
    for p in output.rglob('*'):
        if p.is_symlink():
            raise ValueError('Unexpected source symlink')
        if p.is_file():
            actual.add(str(p.relative_to(output)))
    if actual != expected | {'SOURCE-RECEIPT.json'}:
        raise ValueError('Source file set differs from declared subset')


class BoundedStream:
    def __init__(self, response, maximum):
        self.response, self.maximum = response, maximum
        self.size = 0
        self.digest = hashlib.sha256()
        self.next_report = 32 * 1024**2

    def read(self, size=-1):
        data = self.response.read(size)
        self.size += len(data)
        if self.size > self.maximum:
            raise ValueError('Upstream archive exceeds bounded transfer size')
        self.digest.update(data)
        if self.size >= self.next_report:
            print('source transfer: %d MiB, streamed without retaining full archive' % (self.size // 1024**2), file=sys.stderr, flush=True)
            self.next_report += 32 * 1024**2
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['fetch', 'verify'])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError('Run with python3 -I -B')
    manifest = json.loads((HERE / 'source-manifest.json').read_text())
    validate_manifest(manifest)
    output = absolute(args.output, exists=args.mode == 'verify')
    if args.mode == 'verify':
        verify_files(output, manifest)
        receipt = json.loads((output / 'SOURCE-RECEIPT.json').read_text())
        if receipt.get('status') != 'passed' or receipt.get('source_manifest_sha256') != sha(HERE / 'source-manifest.json'):
            raise ValueError('Incomplete or mismatched source receipt')
        print(json.dumps({'status': 'passed', 'files': len(manifest['files']), 'runtime_accepted': False}))
        return
    if output.exists() or not output.parent.is_dir():
        raise ValueError('Use a new output under an existing parent')
    if output.is_relative_to(REPO) or REPO.is_relative_to(output) or any(p.name.startswith('Dataset.v') for p in [output, *output.parents]):
        raise ValueError('Output must not overlap repository or original dataset')
    if shutil.disk_usage(output.parent).free < sum(r['bytes'] for r in manifest['files']) * 2:
        raise ValueError('Insufficient source output space')
    prefix = 'Psi0-' + manifest['commit'] + '/'
    wanted = {prefix + r['upstream_path']: r for r in manifest['files'] if r['origin'] == 'upstream'}
    output.mkdir()
    receipt_path = output / 'SOURCE-RECEIPT.json'
    receipt = {'status': 'in_progress', 'source_manifest_sha256': sha(HERE / 'source-manifest.json'),
               'commit': manifest['commit'], 'archive_url': manifest['archive_url'],
               'runtime_accepted': False, 'published': False}
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    try:
        found = set()
        with urllib.request.urlopen(manifest['archive_url'], timeout=45) as response:
            stream = BoundedStream(response, manifest['maximum_archive_bytes'])
            with tarfile.open(fileobj=stream, mode='r|gz') as archive:
                for member in archive:
                    row = wanted.get(member.name)
                    if row is None:
                        continue
                    if member.name in found or not member.isfile() or member.size != row['bytes']:
                        raise ValueError('Unexpected upstream archive member')
                    p = output / row['path']; p.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as source, p.open('xb') as target:
                        shutil.copyfileobj(source, target, 1048576)
                    if sha(p) != row['sha256']:
                        raise ValueError('Upstream source SHA256 differs: ' + row['path'])
                    found.add(member.name)
            while stream.read(1048576):
                pass
            receipt.update(archive_bytes=stream.size, archive_sha256=stream.digest.hexdigest(), authenticated=False)
        if found != set(wanted):
            raise ValueError('Missing declared upstream source files')
        for row in manifest['files']:
            if row['origin'] == 'overlay':
                p = output / row['path']; p.parent.mkdir(parents=True, exist_ok=True)
                with (HERE / 'overlay' / row['path']).open('rb') as source, p.open('xb') as target:
                    shutil.copyfileobj(source, target)
        verify_files(output, manifest)
        receipt.update(status='passed', files=len(manifest['files']), upstream_files=len(found),
                       overlay_files=len(manifest['files']) - len(found))
    except BaseException as error:
        receipt.update(status='failed', error=str(error))
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
        raise
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
