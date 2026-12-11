#!/usr/bin/env python3
"""Verify selected Main task files against the repository's frozen SHA256 inventory."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True, help='PROJECT/data/dataset, not H01 root')
    p.add_argument('--tasks', nargs='+', default=['H01'])
    p.add_argument('--data', type=Path, help='Explicit single-task/fps root, including an existing unencoded dataset path')
    p.add_argument('--hz', choices=['30hz', '50hz'], default='50hz')
    a = p.parse_args()
    if a.data is not None and len(a.tasks) != 1:
        p.error('--data selects exactly one task')
    meta = a.repo / 'datasets/v1.0'
    manifest = json.loads((meta / 'manifest.json').read_text())
    inventory_file = meta / 'files.json'
    if sha256(inventory_file) != manifest['files_manifest_sha256']:
        raise ValueError('Repository file inventory SHA256 mismatch')
    inventory = json.loads(inventory_file.read_text())
    if inventory['snapshot_id'] != manifest['snapshot_id']:
        raise ValueError('Repository snapshot identity mismatch')
    for task in dict.fromkeys(a.tasks):
        if not re.fullmatch(r'[HORI](0[1-9]|10)', task):
            raise ValueError('Supported tasks: Main H01-H10, O01-O10, R01-R10 and I01-I10')
        scene = {'H': 'Apartment', 'O': 'Office', 'R': 'Retail', 'I': 'Industry'}[task[0]]
        prefix = f'Humanoid-Main /{scene}/{task}/{a.hz}/'
        selected = {k: v for k, v in inventory['files'].items() if k.startswith(prefix)}
        if not selected:
            raise ValueError('No files found in frozen inventory: ' + prefix)
        total = 0
        for rel, row in selected.items():
            parts = PurePosixPath(rel).parts
            if PurePosixPath(rel).is_absolute() or '..' in parts:
                raise ValueError('Invalid inventory path')
            storage = '/'.join(quote(x, safe='-_.') for x in parts)
            f = a.data / PurePosixPath(rel).relative_to(PurePosixPath(prefix)) if a.data else a.dataset / storage
            if not f.is_file() or f.stat().st_size != row['bytes'] or sha256(f) != row['sha256']:
                raise ValueError('Missing or mismatched file: ' + str(f))
            total += row['bytes']
        task_root = a.data or a.dataset / 'Humanoid-Main%20' / scene / task / a.hz
        info = json.loads((task_root / 'meta/info.json').read_text())
        print(f'{task}/{a.hz}: SHA256 passed, {len(selected)} files, {total} bytes, '
              f'{info["total_episodes"]} episodes, {info["total_frames"]} frames')
    print('Selected manifest files verified. Extra files and model data loading were not validated.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit('ERROR: ' + str(exc))
