#!/usr/bin/env python3
"""Verify this standalone review candidate without Docker, network or third-party packages."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise ValueError('Use /usr/bin/python3 -I -B tools/check_candidate.py')
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'release/FILES.json').read_text())
    rows = manifest['files']
    expected = set()
    for row in rows:
        rel = row['path']
        p = PurePosixPath(rel)
        if p.is_absolute() or '..' in p.parts or str(p) != rel or rel in expected:
            raise ValueError('Unsafe or duplicate manifest path')
        expected.add(rel)
        target = root / rel
        if not target.resolve().is_relative_to(root) or target.is_symlink() or not target.is_file():
            raise ValueError('Missing or unsafe file: ' + rel)
        if target.stat().st_size != row['bytes'] or digest(target) != row['sha256']:
            raise ValueError('Integrity mismatch: ' + rel)
    actual = set()
    for target in root.rglob('*'):
        rel = target.relative_to(root)
        if rel.parts[0] in {'.git', 'envs', 'data', 'models', 'runs', 'videos', 'downloads', 'reports'} or '__pycache__' in rel.parts or target.suffix == '.pyc':
            continue
        if target.is_symlink():
            raise ValueError('Unexpected symlink: ' + str(rel))
        if target.is_file():
            actual.add(rel.as_posix())
    if actual != expected | {'release/FILES.json'}:
        raise ValueError('File set differs from sealed candidate; keep generated files in the documented data/models/envs/runs/reports/videos/downloads directories')
    print(json.dumps({'status': 'passed', 'files': len(rows),
                      'bytes': sum(row['bytes'] for row in rows),
                      'manifest_sha256': digest(root / 'release/FILES.json'),
                      'scope': 'file integrity only; not training, licensing or publication acceptance'}))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        print('ERROR:', exc, file=sys.stderr)
        sys.exit(1)
