"""Fetch pinned installation artifacts to a separate workspace; verify PyPI SHA256."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request
from urllib.parse import urlsplit


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def fetch(row,output,mirror):
    name=row['filename']
    if Path(name).name!=name or name in {'.','..'}:
        raise ValueError('Invalid package filename')
    target=output/name
    if target.exists():
        if target.is_symlink() or target.stat().st_size!=row['bytes'] or sha(target)!=row['sha256']:
            raise ValueError('Existing artifact differs; refusing overwrite: '+name)
        return dict(filename=name,status='verified_existing_explicit_artifact')
    parsed=urlsplit(row['url'])
    if parsed.scheme!='https' or parsed.hostname not in {'files.pythonhosted.org','deb.debian.org'}:
        raise ValueError('Unexpected origin')
    url='https://mirrors.aliyun.com/pypi'+parsed.path if mirror and parsed.hostname=='files.pythonhosted.org' else row['url']
    temporary=target.with_name(name+'.partial')
    if temporary.is_symlink():raise ValueError('Symlink partial file')
    # Bounded range requests prevent a stalled large-file stream from discarding all progress.
    with temporary.open('wb') as out:
        for start in range(0,row['bytes'],32<<20):
            end=min(start+(32<<20),row['bytes'])-1
            for attempt in range(3):
                try:
                    headers={'User-Agent':'HumanoidDojo-build/1'}
                    if row['bytes']>32<<20:headers['Range']=f'bytes={start}-{end}'
                    req=urllib.request.Request(url,headers=headers)
                    with urllib.request.urlopen(req,timeout=60) as source:
                        expected=f'bytes {start}-{end}/{row["bytes"]}'
                        if row['bytes']>32<<20 and (source.status!=206 or source.headers.get('Content-Range')!=expected):
                            raise ValueError('Server did not honor the exact byte range')
                        out.seek(start);remaining=end-start+1
                        while remaining:
                            block=source.read(min(1<<20,remaining))
                            if not block:raise IOError('Truncated package range')
                            out.write(block);remaining-=len(block)
                        if source.read(1):raise ValueError('Unexpected extra package bytes')
                    break
                except Exception:
                    if attempt==2:raise
                    time.sleep(2**attempt)
    if temporary.stat().st_size!=row['bytes'] or sha(temporary)!=row['sha256']:
        raise ValueError('Package identity mismatch: '+name)
    temporary.replace(target)
    print(json.dumps(dict(filename=name,status='verified',bytes=row['bytes'])),flush=True)
    return dict(filename=name,status='fresh_download_verified')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mirror',action='store_true',help='Use Aliyun transport, retaining original PyPI file hashes')
    a=p.parse_args();rows=json.loads(a.manifest.read_text())['files']
    output=a.output.resolve()
    repo=Path(__file__).resolve().parents[2]
    if output.is_relative_to(repo) or repo.is_relative_to(output):
        p.error('Installation artifacts must be outside the source checkout')
    output.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(output).free<sum(r['bytes'] for r in rows if not (output/r['filename']).exists()):
        raise RuntimeError('Insufficient free space for installation artifacts')
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        receipts=list(pool.map(lambda row:fetch(row,output,a.mirror),rows))
    (output/'receipt.json').write_text(json.dumps(dict(status='passed',files=receipts),indent=2)+'\n')


if __name__=='__main__':main()
