"""Fetch pinned third-party runtime inputs into a new private directory.

This is an optional user acquisition command, not a redistribution bundle.
No credential, host cache, original dataset or Python environment is read.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


class HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != 'https':
            raise ValueError('Non-HTTPS redirect rejected')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(row, target):
    if urllib.parse.urlsplit(row['url']).scheme != 'https':
        raise ValueError('HTTPS source required')
    part = target.with_suffix('.part')
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}), HTTPSRedirect())
    for attempt in range(3):
        try:
            size = 0
            with op.open(row['url'], timeout=60) as src, part.open('xb') as dst:
                for block in iter(lambda: src.read(1 << 20), b''):
                    size += len(block)
                    if size > row['bytes']:
                        raise ValueError('Downloaded bytes exceed frozen size')
                    dst.write(block)
            if size != row['bytes'] or sha(part) != row['sha256']:
                raise ValueError('Downloaded file identity differs')
            part.rename(target)
            return
        except Exception:
            # The caller owns this new output and this exact temporary filename.
            if part.exists():
                part.unlink()
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def main():
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise ValueError('Run with system Python -I -B')
    repo = Path(__file__).resolve().parents[1]
    manifest_path = repo / 'resources/controller-acquisition.json'
    spec = json.loads(manifest_path.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, choices=sorted(spec['bundles']))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if not args.output.is_absolute() or out.exists():
        raise ValueError('Choose a new absolute output directory')
    if out.is_relative_to(repo) or repo.is_relative_to(out):
        raise ValueError('Output must be outside the repository')
    if any(x.name.lower().startswith('dataset') for x in [out, *out.parents]):
        raise ValueError('Output cannot be inside a dataset')
    rows = spec['bundles'][args.bundle]
    for row in rows:
        rel = PurePosixPath(row['path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe destination path')
    out.mkdir(parents=True)
    cache = out / '.downloads'
    cache.mkdir()
    verified = []
    for row in rows:
        source = row['source']
        raw = cache / source['sha256']
        if not raw.exists():
            fetch(source, raw)
        target = out / row['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        if source['format'] == 'raw':
            shutil.copyfile(raw, target)
        elif source['format'] == 'deb':
            proc = subprocess.Popen(['dpkg-deb', '--fsys-tarfile', str(raw)], stdout=subprocess.PIPE)
            matches = 0
            with tarfile.open(fileobj=proc.stdout, mode='r|') as archive:
                for member in archive:
                    if member.name != source['member']:
                        continue
                    if not member.isfile() or member.size != row['bytes']:
                        raise ValueError('Unexpected dependency archive member')
                    matches += 1
                    with archive.extractfile(member) as stream, target.open('xb') as dst:
                        shutil.copyfileobj(stream, dst)
            proc.stdout.close()
            if proc.wait() or matches != 1:
                raise ValueError('Dependency extraction failed')
        else:
            raise ValueError('Unknown source format')
        if target.stat().st_size != row['bytes'] or sha(target) != row['sha256']:
            raise ValueError('Dependency identity differs: ' + row['path'])
        verified.append({k: row[k] for k in ['path', 'bytes', 'sha256']})
        print('Verified ' + row['path'], flush=True)
    receipt = {'status': 'passed', 'bundle': args.bundle,
               'source_manifest_sha256': sha(manifest_path), 'files': verified,
               'scope': 'private user-acquired dependencies; do not publish',
               'host_cache_used': False}
    (out / 'acquisition.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
