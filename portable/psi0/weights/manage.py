#!/usr/bin/env python3
"""Fetch frozen Psi0 weights into a new directory or verify explicit snapshots; stdlib only."""
import argparse
from datetime import datetime, timezone
import hashlib
import http.client
import json
from pathlib import Path
import re
import shutil
import sys
import ssl
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def manifest():
    path = HERE / 'manifest.json'
    data = json.loads(path.read_text())
    seen = set()
    for group in data['groups']:
        if group['id'] not in {'foundation', 'clip'} or group['id'] in seen:
            raise ValueError('Invalid or duplicate weight group')
        seen.add(group['id'])
        if not re.fullmatch('[0-9a-f]{40}', group['revision']):
            raise ValueError('An immutable commit is required')
        names = set()
        for row in group['files']:
            name = row['path']
            if Path(name).name != name or name in {'', '.', '..'} or name in names:
                raise ValueError('Invalid or duplicate checkpoint filename')
            names.add(name)
            expected = f"https://huggingface.co/{group['repository']}/resolve/{group['revision']}/{row['source_path']}"
            if row['url'] != expected or not re.fullmatch('[0-9a-f]{64}', row['sha256']) or row['bytes'] <= 0:
                raise ValueError('Invalid frozen artifact')
    if seen != {'foundation', 'clip'}:
        raise ValueError('Both weight groups are required')
    return data, digest(path)


def new_output(path, inputs=()):
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError('Output must be new: ' + str(path))
    resolved = path.resolve()
    for candidate in [path, resolved]:
        for ancestor in [candidate, *candidate.parents]:
            if ancestor.name.startswith('Dataset.v'):
                raise ValueError('Do not write inside an original Dataset.v* tree')
            if (ancestor/'config.json').is_file() and (ancestor/'model.safetensors').is_file():
                raise ValueError('Do not write inside an existing model snapshot')
    for source in [REPO, *map(lambda p: Path(p).resolve(), inputs)]:
        if source == REPO and resolved.is_relative_to(REPO / 'models'):
            continue
        if resolved.is_relative_to(source) or source.is_relative_to(resolved):
            raise ValueError('Output overlaps a repository or read-only input')
    return resolved


def check_group(root, group):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('Provide a physical snapshot directory: ' + str(root))
    root = root.resolve(strict=True)
    entries = list(root.rglob('*'))
    if any(p.is_symlink() for p in entries):
        raise ValueError('Snapshot symlinks are not accepted')
    expected = {r['path'] for r in group['files']}
    actual = {str(p.relative_to(root)) for p in entries if p.is_file()}
    if actual != expected:
        raise ValueError(f"Snapshot file list differs: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")
    checked = []
    for row in group['files']:
        path = root/row['path']
        before = path.stat()
        if before.st_size != row['bytes']:
            raise ValueError('Size mismatch: ' + row['path'])
        sha = digest(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('File changed during verification: ' + row['path'])
        if sha != row['sha256']:
            raise ValueError('SHA256 mismatch: ' + row['path'])
        checked.append(dict(path=row['path'], bytes=before.st_size, sha256=sha))
    return dict(id=group['id'], repository=group['repository'], revision=group['revision'], files=checked)


def fetch_one(row, directory):
    target = directory/row['path']
    part = directory/(row['path']+'.part')
    if target.exists() or part.exists():
        raise FileExistsError(target)
    # No Hugging Face client, token store, model cache, or host Python packages.
    request = urllib.request.Request(row['url'], headers={'User-Agent': 'HumanoidDojo-Psi0-weights/1'})
    for attempt in range(3):
        h = hashlib.sha256()
        count = 0
        created = False
        try:
            with urllib.request.urlopen(request, timeout=120) as response, part.open('xb') as output:
                created = True
                for block in iter(lambda: response.read(8 * 1024**2), b''):
                    count += len(block)
                    if count > row['bytes']:
                        raise ValueError('Download exceeds frozen file size: ' + row['path'])
                    h.update(block)
                    output.write(block)
            if count != row['bytes'] or h.hexdigest() != row['sha256']:
                raise ValueError('Downloaded content differs: ' + row['path'])
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError, ssl.SSLError, http.client.IncompleteRead) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in {429, 500, 502, 503, 504}:
                raise
            if attempt == 2:
                raise
            if created:
                part.unlink()
            time.sleep(2**attempt)
    if target.exists():
        raise FileExistsError(target)
    part.rename(target)
    print('Verified ' + row['path'], flush=True)


def main():
    if not sys.flags.isolated:
        raise RuntimeError('Run with system Python -I -B')
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='mode', required=True)
    download = subs.add_parser('download')
    download.add_argument('--output', type=Path, required=True)
    verify = subs.add_parser('verify')
    verify.add_argument('--foundation', type=Path, required=True)
    verify.add_argument('--clip', type=Path, required=True)
    verify.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    data, manifest_sha = manifest()
    if args.mode == 'download':
        output = new_output(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(output.parent).free < data['total_bytes'] + 256*1024**2:
            raise RuntimeError('Insufficient disk space for the complete frozen snapshot')
        output.mkdir()
        receipt = output/'download-status.json'
        roots = {g['id']: output/g['id'] for g in data['groups']}
        for root in roots.values():
            root.mkdir()
    else:
        roots = dict(foundation=args.foundation, clip=args.clip)
        receipt = new_output(args.receipt, roots.values())
        receipt.parent.mkdir(parents=True, exist_ok=True)
    report = dict(status='running', mode=args.mode, manifest_sha256=manifest_sha,
                  started_at_utc=datetime.now(timezone.utc).isoformat())
    receipt.write_text(json.dumps(report, indent=2)+'\n')
    try:
        if args.mode == 'download':
            for group in data['groups']:
                for row in group['files']:
                    fetch_one(row, roots[group['id']])
        report['groups'] = [check_group(roots[g['id']], g) for g in data['groups']]
        report.update(status='passed', total_files=data['total_files'], total_bytes=data['total_bytes'])
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        receipt.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(status=report['status'], files=data['total_files'], bytes=data['total_bytes'])))


if __name__ == '__main__':
    main()
