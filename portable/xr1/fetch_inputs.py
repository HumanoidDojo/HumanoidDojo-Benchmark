"""Download fixed upstream XR-1 resources; never bundled with public source."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True, type=Path)
    p.add_argument('--bundle', required=True, choices=['stage2','tokenizer'])
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--receipt', required=True, type=Path)
    a = p.parse_args()
    a.repo = a.repo.resolve(strict=True)
    a.output = a.output.resolve()
    a.receipt = a.receipt.resolve()
    if a.output.exists() or a.receipt.exists():
        p.error('Fresh output and receipt paths are required')
    if ((a.output.is_relative_to(a.repo) and not a.output.is_relative_to(a.repo / 'models'))
        or a.repo.is_relative_to(a.output)
        or (a.receipt.is_relative_to(a.repo) and not a.receipt.is_relative_to(a.repo / 'models'))):
        p.error('Downloaded resources and receipts must be under models/ or outside the checkout')
    if a.receipt.is_relative_to(a.output):
        p.error('Receipt must be outside the payload file set')
    if a.bundle == 'stage2':
        d = json.loads((a.repo/'resources/xr1-files.json').read_text())['groups'][1]
    else:
        d = json.loads((a.repo/'portable/xr1/tokenizer-files.json').read_text())
    a.output.mkdir(parents=True)
    rows = []
    for row in d['files']:
        rel = Path(row['path'])
        if rel.is_absolute() or '..' in rel.parts or not row['url'].startswith('https://modelscope.cn/'):
            raise ValueError('Invalid fixed resource path/URL')
        target = a.output / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name+'.partial')
        for attempt in range(3):
            h = hashlib.sha256()
            size = 0
            try:
                with urlopen(Request(row['url'],headers={'User-Agent':'HumanoidDojo-acquisition/1'}),timeout=120) as source, temporary.open('wb') as out:
                    while block := source.read(8<<20):
                        size += len(block)
                        if size > row['bytes']:
                            raise ValueError('Remote content exceeds frozen byte count')
                        h.update(block); out.write(block)
                if size != row['bytes'] or h.hexdigest() != row['sha256']:
                    raise ValueError('Frozen resource identity differs: '+str(rel))
                temporary.replace(target)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        rows.append({k:row[k] for k in ['path','bytes','sha256']})
        print(json.dumps(dict(file=row['path'],bytes=size,sha256=h.hexdigest(),status='verified')),flush=True)
    a.receipt.parent.mkdir(parents=True,exist_ok=True)
    a.receipt.write_text(json.dumps(dict(repository=d['repository'],acquisition='fresh_fixed_revision_download',
                              files=sorted(rows,key=lambda x:x['path'])),indent=2)+'\n')


if __name__ == '__main__':
    main()
