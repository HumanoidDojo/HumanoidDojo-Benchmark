#!/usr/bin/env python3
"""Audit immutable HF archives without extracting or modifying their payloads.

Requires requests and huggingface_hub for authenticated remote access.
The output inventories archive members, including embedded (possibly stale)
manifests. It does not silently treat embedded manifests as ground truth.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import time


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


class HashReader:
    def __init__(self, raw, label):
        self.raw, self.label = raw, label
        self.digest, self.size, self.last = hashlib.sha256(), 0, time.monotonic()

    def read(self, size=-1):
        data = self.raw.read(size)
        self.digest.update(data)
        self.size += len(data)
        if time.monotonic() - self.last > 30:
            print(f'{self.label}: {self.size / 1e6:.1f} MB read', flush=True)
            self.last = time.monotonic()
        return data


def inspect_stream(raw, expected, output):
    reader = HashReader(raw, expected['id'])
    rows, embedded, seen = [], {}, set()
    with tarfile.open(fileobj=reader, mode='r|gz') as archive:
        for member in archive:
            name = member.name.removeprefix('./')
            if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:
                raise ValueError(f'Unsafe archive path: {name}')
            if name in seen:
                raise ValueError(f'Duplicate archive path: {name}')
            seen.add(name)
            if member.isdir():
                continue
            if member.isfile():
                digest = hashlib.sha256()
                capture = (name == 'DELIVERY.json' or name.endswith('/files.json')
                           or name.endswith('/assets-manifest.json'))
                captured = bytearray()
                size = 0
                with archive.extractfile(member) as source:
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        size += len(chunk)
                        if capture:
                            captured.extend(chunk)
                if size != member.size:
                    raise ValueError(f'Truncated member: {name}')
                rows.append(dict(path=name, bytes=size, sha256=digest.hexdigest()))
                if capture:
                    try:
                        embedded[name] = json.loads(captured)
                    except (ValueError, UnicodeError):
                        pass
            elif member.issym() or member.islnk():
                rows.append(dict(path=name, type='symlink' if member.issym() else 'hardlink', target=member.linkname))
            else:
                raise ValueError(f'Unsupported member type: {name}')
    # Include trailing compressed bytes in the archive checksum.
    while reader.read(1024 * 1024):
        pass
    actual = dict(bytes=reader.size, sha256=reader.digest.hexdigest())
    for key in ('bytes', 'sha256'):
        if actual[key] != expected[key]:
            raise ValueError(f"{expected['id']} archive {key} mismatch: {actual[key]}")
    result = dict(schema='humanoiddojo-archive-audit-v1', archive=expected,
                  archive_verified=True, members=sorted(rows, key=lambda r:r['path']),
                  embedded_manifests=embedded)
    write_json(output, result)
    print(f"Verified {expected['id']}: {len(rows)} members, {actual['sha256']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resource', required=True)
    parser.add_argument('--local', type=Path)
    args = parser.parse_args()
    downloads = json.loads((args.repo / 'resources/scene-downloads.json').read_text())
    expected = next(r for r in downloads['resources'] if r['id'] == args.resource)
    if args.local:
        with args.local.open('rb') as source:
            inspect_stream(source, expected, args.output)
    else:
        import requests
        from huggingface_hub import get_token
        token = get_token()
        headers = {'Authorization': f'Bearer {token}'} if token else {}
        with requests.get(expected['url'], headers=headers, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            inspect_stream(response.raw, expected, args.output)


if __name__ == '__main__':
    main()
