"""Freeze a completed wheelhouse for network-free installation (standard library only)."""
import email.parser
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

root = Path(sys.argv[1]).resolve(strict=True)
records = []
seen = set()
for path in sorted((root/'wheels').glob('*.whl')):
    with zipfile.ZipFile(path) as wheel:
        names = [n for n in wheel.namelist() if n.count('/') == 1 and n.endswith('.dist-info/METADATA')]
        if len(names) != 1:
            raise ValueError('Ambiguous wheel metadata: '+path.name)
        meta = email.parser.Parser().parsestr(wheel.read(names[0]).decode())
    name = re.sub(r'[-_.]+', '-', meta['Name']).lower()
    if name in seen:
        raise ValueError('Duplicate dependency: '+name)
    seen.add(name)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20), b''):
            h.update(block)
    records.append(dict(name=name,version=meta['Version'],file=path.name,
                        bytes=path.stat().st_size,sha256=h.hexdigest()))
if not {'torch','torchvision','transformers','lerobot','flash-attn'} <= seen:
    raise ValueError('Incomplete Psi0 wheelhouse')
(root/'requirements.lock').write_text(''.join(
    f"{r['name']}=={r['version']} --hash=sha256:{r['sha256']}\n" for r in records))
(root/'wheels-manifest.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps(dict(wheels=len(records),bytes=sum(r['bytes'] for r in records))))
