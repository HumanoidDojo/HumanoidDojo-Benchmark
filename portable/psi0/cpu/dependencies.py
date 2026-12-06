"""Acquire only three fixed PyPI wheels into a new explicit directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def manifest():
    value = json.loads((HERE / 'dependencies.json').read_text())
    filenames = set()
    for row in value['files']:
        if Path(row['filename']).name != row['filename'] or row['filename'] in filenames:
            raise ValueError('Unsafe or duplicate wheel filename')
        filenames.add(row['filename'])
        url = urllib.parse.urlsplit(row['url'])
        if url.scheme != 'https' or url.hostname != 'files.pythonhosted.org' or url.username or url.password:
            raise ValueError('Only fixed HTTPS PyPI wheel origins are permitted')
    return value


def verify(directory):
    directory = Path(directory)
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError('Explicit real dependency directory required')
    frozen = manifest()
    expected = {r['filename'] for r in frozen['files']} | {'download-receipt.json'}
    if {p.name for p in directory.iterdir()} != expected:
        raise ValueError('Dependency directory file set differs from fixed manifest')
    for row in frozen['files']:
        p = directory / row['filename']
        if not p.is_file() or p.is_symlink() or p.stat().st_size != row['bytes'] or digest(p) != row['sha256']:
            raise ValueError('Dependency integrity mismatch: ' + row['filename'])
    receipt_path = directory / 'download-receipt.json'
    if receipt_path.is_symlink():
        raise ValueError('Symlink receipt is not accepted')
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('manifest_sha256') != digest(HERE / 'dependencies.json'):
        raise ValueError('Dependency receipt identifies another manifest')
    return frozen


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError('Pinned wheel URL unexpectedly redirected')


def download(output):
    output = Path(output)
    if not output.is_absolute():
        raise ValueError('Output must be absolute')
    output = output.resolve()
    if output.exists() or output.is_relative_to(REPO) or REPO.is_relative_to(output):
        raise ValueError('Choose a new dependency directory outside the repository')
    if any(p.name.startswith('Dataset.v') for p in [output, *output.parents]):
        raise ValueError('Dependency output cannot be inside an original Dataset.v* tree')
    frozen = manifest()
    parent = output.parent
    while not parent.exists():
        parent = parent.parent
    if shutil.disk_usage(parent).free < sum(r['bytes'] for r in frozen['files']) + 128 * 1024**2:
        raise ValueError('Insufficient free space')
    output.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with tempfile.TemporaryDirectory(prefix='.dojo-cpu-fetch-', dir=output.parent) as temporary:
        stage = Path(temporary)
        for row in frozen['files']:
            target = stage / row['filename']
            request = urllib.request.Request(row['url'], headers={'Accept-Encoding': 'identity'})
            with opener.open(request, timeout=60) as source, target.open('xb') as dest:
                size = 0
                for block in iter(lambda: source.read(1048576), b''):
                    size += len(block)
                    if size > row['bytes']:
                        raise ValueError('Wheel exceeds fixed size')
                    dest.write(block)
            if size != row['bytes'] or digest(target) != row['sha256']:
                raise ValueError('Wheel does not match fixed identity')
        (stage / 'download-receipt.json').write_text(json.dumps({
            'status': 'passed', 'manifest_sha256': digest(HERE / 'dependencies.json'),
            'files': frozen['files'], 'local_cache_used': False,
            'credentials_used': False}, indent=2) + '\n')
        verify(stage)
        output.mkdir(exist_ok=False)
        for p in stage.iterdir():
            shutil.move(str(p), str(output / p.name))
    return {'status': 'passed', 'files': len(frozen['files']), 'local_cache_used': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['download', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.output.is_absolute():
        parser.error('--output must be absolute')
    result = download(args.output) if args.mode == 'download' else {'status': 'passed', 'files': len(verify(args.output)['files'])}
    print(json.dumps(result))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit('ERROR: ' + str(exc))
