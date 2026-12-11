"""Fetch generation-pinned GCS inputs to a new, explicit workspace."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import parse_qs,urlsplit
from urllib.request import Request,urlopen

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def validate_output_paths(repo,out,receipt):
    if out.exists() or receipt.exists() or repo.is_relative_to(out) or receipt.is_relative_to(out):
        raise ValueError('New disjoint payload and receipt paths required')
    for path in (out,receipt):
        if path.is_relative_to(repo) and not path.is_relative_to(repo/'models'):
            raise ValueError('Model inputs and receipts must be under models/ or outside the checkout')

def fetch(row,root):
    rel=Path(row['path']);u=urlsplit(row['url'])
    if rel.is_absolute() or '..' in rel.parts or u.scheme!='https' or u.hostname!='storage.googleapis.com' or parse_qs(u.query).get('generation')!=[row['gcs_generation']]:
        raise ValueError('Invalid resource path or immutable GCS URL')
    target=root/rel;target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_name(target.name+'.partial')
    with temporary.open('xb') as out:
        for start in range(0,max(row['bytes'],1),32<<20):
            count=min(32<<20,row['bytes']-start)
            for attempt in range(3):
                try:
                    headers={'User-Agent':'HumanoidDojo-resource/1'}
                    if row['bytes']>32<<20:headers['Range']=f'bytes={start}-{start+count-1}'
                    with urlopen(Request(row['url'],headers=headers),timeout=60) as source:
                        if row['bytes']>32<<20 and (source.status!=206 or source.headers.get('Content-Range')!=f'bytes {start}-{start+count-1}/{row["bytes"]}'):
                            raise ValueError('Incorrect byte range response')
                        out.seek(start);left=count
                        while left:
                            block=source.read(min(1<<20,left))
                            if not block:raise IOError('Truncated object')
                            out.write(block);left-=len(block)
                        if source.read(1):raise ValueError('Unexpected object bytes')
                    break
                except Exception:
                    if attempt==2:raise
                    time.sleep(2**attempt)
    if temporary.stat().st_size!=row['bytes'] or sha(temporary)!=row['sha256']:
        raise ValueError('Fixed input SHA256 differs: '+str(rel))
    temporary.replace(target)
    print(json.dumps(dict(file=row['path'],bytes=row['bytes'],status='verified')),flush=True)
    return {k:row[k] for k in ['path','bytes','sha256']}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--bundle',choices=['weights','tokenizer'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True)
    a=p.parse_args();repo=a.repo.resolve(strict=True);out=a.output.resolve();receipt=a.receipt.resolve()
    try:validate_output_paths(repo,out,receipt)
    except ValueError as error:p.error(str(error))
    m=repo/'portable/pi05'/f'{a.bundle}-files.json';d=json.loads(m.read_text())
    out.mkdir(parents=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(lambda row:fetch(row,out),d['files']))
    receipt.parent.mkdir(parents=True,exist_ok=True)
    receipt.write_text(json.dumps(dict(resource_id=d['resource_id'],manifest_sha256=sha(m),acquisition='fresh_generation_pinned_download',files=sorted(rows,key=lambda r:r['path'])),indent=2)+'\n')

if __name__=='__main__':main()
