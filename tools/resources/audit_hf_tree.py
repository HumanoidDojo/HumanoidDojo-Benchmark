#!/usr/bin/env python3
"""Record a revision-pinned HF repository tree (metadata, not downloaded content)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from huggingface_hub import get_token
from audit_hf_archives import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=6, backoff_factor=1, status_forcelist=[429,500,502,503,504])))
    token = get_token()
    if token:
        session.headers['Authorization'] = f'Bearer {token}'
    base = f'https://huggingface.co/api/datasets/{a.repository}'
    r = session.get(base, timeout=90)
    r.raise_for_status()
    revision = r.json()['sha']
    url = f'{base}/tree/{revision}?recursive=true&expand=false&limit=1000'
    rows, page = [], 0
    while url:
        response = session.get(url, timeout=120)
        response.raise_for_status()
        rows.extend(response.json())
        url = response.links.get('next', {}).get('url')
        page += 1
        print(f'{a.repository}: page {page}, {len(rows)} entries', flush=True)
    paths = [r['path'] for r in rows]
    assert len(set(paths)) == len(paths), 'Duplicate tree entries'
    files = [r for r in rows if r['type']=='file']
    write_json(a.output, dict(schema='humanoiddojo-hf-tree-audit-v1', repository=a.repository,
        revision=revision, verification='Complete paginated tree; file bytes not downloaded or independently hashed',
        files=len(files), bytes=sum(r['size'] for r in files),
        extensions=dict(Counter(Path(r['path']).suffix.lower() for r in files)),
        entries=sorted(rows,key=lambda r:r['path'])))
    print(f'Complete: {len(files)} files @ {revision}', flush=True)


if __name__=='__main__':
    main()
