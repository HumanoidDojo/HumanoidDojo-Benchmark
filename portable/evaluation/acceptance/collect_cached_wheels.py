"""Collect unchanged local pip cache wheels for offline verification; no upload.

HTTP cache bodies retain the exact downloaded ZIP bytes. Filenames select one
of the wheel's own Python-3-compatible original tags; the archive is never
rewritten. Locally built pip-cache wheels are identified separately.
"""
import argparse
from email.parser import Parser
import hashlib
import json
import os
from pathlib import Path
import re
import zipfile


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1024*1024):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    candidates=list((args.cache/'http-v2').rglob('*.body'))+list((args.cache/'wheels').rglob('*.whl'))
    for source in candidates:
        if not zipfile.is_zipfile(source):continue
        with zipfile.ZipFile(source) as z:
            metadata=[n for n in z.namelist() if n.count('/') == 1 and n.endswith('.dist-info/METADATA')]
            if len(metadata)!=1:continue
            info=metadata[0].rsplit('/',1)[0]
            if info+'/WHEEL' not in z.namelist():continue
            meta=Parser().parsestr(z.read(metadata[0]).decode())
            wheel=Parser().parsestr(z.read(info+'/WHEEL').decode())
            tags=wheel.get_all('Tag') or []
            tag=next((v for v in tags if v.startswith('py3-')),tags[0] if tags else None)
            if tag is None:raise ValueError('No original wheel tags: '+str(source))
            name=re.sub(r'[-_.]+','_',meta['Name']).lower()
            filename=f"{name}-{meta['Version']}-{tag}.whl"
        sha=digest(source);target=args.output/filename
        if target.exists():
            if digest(target)!=sha:raise ValueError('Conflicting cache containers: '+filename)
            continue
        os.link(source,target)
        rows.append(dict(name=meta['Name'],version=meta['Version'],filename=filename,
            source_kind='pip-built-cache' if 'wheels' in source.relative_to(args.cache).parts else 'unchanged-pip-http-cache-container',
            original_wheel_tags=tags,sha256=sha,bytes=source.stat().st_size,archive_bytes_changed=False))
        print(filename,source.stat().st_size,flush=True)
    report=dict(schema='humanoiddojo-local-pip-cache-wheelhouse-v1',packages=rows,
                archive_bytes_changed=False,distribution_upload=False,
                scope='Local offline installer verification only; no claim of redistribution rights or newly built SDK wheels')
    (args.output/'cache-inventory.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(packages=len(rows),total_bytes=sum(r['bytes'] for r in rows)),indent=2))


if __name__=='__main__':main()
