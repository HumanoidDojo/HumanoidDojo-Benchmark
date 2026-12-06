"""Verify exact installation artifact sets before executing an installer."""
import argparse
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--manifest',type=Path,required=True)
p.add_argument('--root',type=Path,required=True)
a=p.parse_args()
rows=json.loads(a.manifest.read_text())['files']
expected={r['filename'] for r in rows}
if {x.name for x in a.root.iterdir()}!=expected:
    raise ValueError('Installation artifact file set differs')
for row in rows:
    if Path(row['filename']).name!=row['filename']:
        raise ValueError('Invalid artifact filename')
    path=a.root/row['filename']
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=row['bytes']:
        raise ValueError('Artifact file type/size differs')
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    if h.hexdigest()!=row['sha256']:
        raise ValueError('Artifact SHA256 differs: '+row['filename'])
print('Installation artifacts verified:',len(rows))
