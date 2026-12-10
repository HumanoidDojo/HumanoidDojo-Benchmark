#!/usr/bin/env python3
"""Download/verify frozen HumanoidDojo dataset (v1.0) resources; stdlib only, no implicit credentials/cache."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]

def storage_path(relative):
    # Dataset.v4's top-level Main directory ends with a space, which exFAT rejects.
    # Escape components reversibly; source URLs and all downloaded bytes stay unchanged.
    return '/'.join(urllib.parse.quote(part,safe='-_.') for part in PurePosixPath(relative).parts)

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def selection(bundle):
    source=ROOT/'datasets/v1.0'
    manifest=json.loads((source/'manifest.json').read_text())
    if digest(source/'files.json') != manifest['files_manifest_sha256']:
        raise ValueError('Dataset file manifest hash mismatch')
    inventory=json.loads((source/'files.json').read_text())
    if inventory['snapshot_id'] != manifest['snapshot_id']: raise ValueError('Snapshot identity mismatch')
    files=inventory['files']
    if len(files)!=manifest['full_file_count'] or sum(r['bytes'] for r in files.values())!=manifest['full_bytes']:
        raise ValueError('Dataset inventory counts disagree')
    if manifest['repository']!='HumanoidLab/HumanoidDojo' or not re.fullmatch(r'[0-9a-f]{40}',manifest['revision']):
        raise ValueError('Unexpected repository or mutable revision')
    paths=sorted(files) if bundle=='full' else manifest['bundles'][bundle]['paths']
    if len(paths)!=len(set(paths)): raise ValueError('Duplicate manifest paths')
    selected={}
    for rel in paths:
        path=PurePosixPath(rel);row=files[rel]
        if path.is_absolute() or '..' in path.parts or str(path)!=rel or '\\' in rel:
            raise ValueError('Unsafe manifest path')
        if type(row['bytes']) is not int or row['bytes']<0 or not re.fullmatch(r'[0-9a-f]{64}',row['sha256']):
            raise ValueError('Invalid file identity')
        selected[rel]=row
    return manifest,selected

class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target=urllib.parse.urlparse(newurl)
        if target.scheme!='https': raise ValueError('Refusing non-HTTPS redirect')
        redirected=super().redirect_request(req,fp,code,msg,headers,newurl)
        if redirected is not None and target.hostname!='huggingface.co':
            redirected.remove_header('Authorization')
        return redirected

def verify_dataset(dataset, files):
    if dataset.is_symlink() or not dataset.is_dir(): raise ValueError('Dataset must be a real directory')
    actual=set()
    for p in dataset.rglob('*'):
        if p.is_symlink(): raise ValueError('Symlinks are not accepted')
        if p.is_file(): actual.add(p.relative_to(dataset).as_posix())
    expected={storage_path(rel) for rel in files}
    if len(expected)!=len(files) or actual!=expected: raise ValueError('Dataset file set differs from the selected bundle')
    for rel,row in files.items():
        p=dataset/storage_path(rel)
        if p.stat().st_size!=row['bytes'] or digest(p)!=row['sha256']:
            raise ValueError('File integrity mismatch: '+rel)

class TransferIntegrityError(ValueError):
    """A completed transfer did not match its immutable file identity."""


def download_file(opener,url,dest,row,token):
    headers={'User-Agent':'HumanoidDojo-dataset-verifier/1','Accept-Encoding':'identity'}
    if token: headers['Authorization']='Bearer '+token
    h=hashlib.sha256();size=0
    # The entire destination lives in a newly-created private staging directory.
    dest.parent.mkdir(parents=True,exist_ok=True)
    with opener.open(urllib.request.Request(url,headers=headers),timeout=60) as response, dest.open('xb') as out:
        while True:
            block=response.read(1024*1024)
            if not block: break
            size+=len(block)
            if size>row['bytes']: raise TransferIntegrityError('Remote file exceeds frozen size')
            h.update(block);out.write(block)
    if size!=row['bytes'] or h.hexdigest()!=row['sha256']:
        raise TransferIntegrityError('Downloaded bytes do not match the frozen file identity')


def download_with_retry(opener,url,dest,row,token,attempts=3):
    """Retry only our private staging file; never accept a hash mismatch."""
    import http.client
    import time
    if dest.exists() or dest.is_symlink():
        raise FileExistsError('Destination already exists')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.transfer-',dir=dest.parent) as temporary:
        stage=Path(temporary)/'payload'
        for attempt in range(attempts):
            try:
                download_file(opener,url,stage,row,token)
                # The caller owns the entire new dataset staging directory.
                if dest.exists(): raise FileExistsError('Destination appeared during transfer')
                os.rename(stage,dest)
                return
            except (urllib.error.URLError,TimeoutError,ConnectionError,
                    http.client.IncompleteRead,TransferIntegrityError) as exc:
                retryable=not isinstance(exc,urllib.error.HTTPError) or exc.code in {429,500,502,503,504}
                if not retryable or attempt+1==attempts: raise
                if stage.exists(): stage.unlink()
                time.sleep(2**attempt)

def download(bundle, output, token_file=None):
    manifest,files=selection(bundle)
    if output.exists(): raise ValueError('Output already exists; choose a new directory')
    if (output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / 'data')) or ROOT.is_relative_to(output):
        raise ValueError('Output must be under data/ or outside the checkout')
    if any(p.name.lower().startswith('dataset.v') for p in output.parents):
        raise ValueError('Output cannot be inside an existing Dataset.v* tree')
    if token_file and (token_file.is_relative_to(output) or output.is_relative_to(token_file)):
        raise ValueError('Credential and download locations must not overlap')
    token=token_file.read_text().strip() if token_file else None
    if token is not None and (not token or any(c.isspace() for c in token)):
        raise ValueError('Invalid token file')
    total=sum(r['bytes'] for r in files.values())
    ancestor=output.parent
    while not ancestor.exists(): ancestor=ancestor.parent
    if shutil.disk_usage(ancestor).free<total+256*1024**2: raise ValueError('Insufficient free space')
    output.parent.mkdir(parents=True,exist_ok=True)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),SafeRedirect())
    with tempfile.TemporaryDirectory(prefix='.dojo-download-',dir=output.parent) as temporary:
        stage=Path(temporary);dataset=stage/'dataset';dataset.mkdir()
        for index,(rel,row) in enumerate(files.items(),1):
            print(f'Downloading {index}/{len(files)}: {rel}',flush=True)
            url='https://huggingface.co/datasets/'+manifest['repository']+'/resolve/'+manifest['revision']+'/'+urllib.parse.quote(rel,safe='/')
            try: download_with_retry(opener,url,dataset/storage_path(rel),row,token)
            except urllib.error.HTTPError as exc:
                raise RuntimeError(f'Download rejected (HTTP {exc.code}). Check access to the pinned dataset; use --token-file only for an authorized account.') from None
            except urllib.error.URLError:
                raise RuntimeError('Download network failure; no local cache fallback was used') from None
        verify_dataset(dataset,files)
        receipt=dict(status='passed',bundle=bundle,repository=manifest['repository'],revision=manifest['revision'],
                     snapshot_id=manifest['snapshot_id'],files_manifest_sha256=manifest['files_manifest_sha256'],
                     download_manifest_sha256=digest(ROOT/'datasets/v1.0/manifest.json'),files=len(files),bytes=total,
                     access_mode='explicit_token' if token else 'anonymous',local_cache_used=False,
                     storage_layout='percent-escaped-components-v1',
                     source_task_path=storage_path(manifest['bundles'][bundle]['source_task_path']) if bundle!='full' else None,
                     timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        (stage/'download-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        # Reserve the destination exclusively; never merge with an existing resource tree.
        output.mkdir(exist_ok=False)
        try:
            os.rename(dataset,output/'dataset')
            os.rename(stage/'download-receipt.json',output/'download-receipt.json')
        except BaseException:
            # Only remove the directory reserved by this invocation.
            shutil.rmtree(output)
            raise
    print('Download and SHA256 verification passed')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['download','verify'])
    parser.add_argument('--bundle',choices=['h01-episode0','full'],default='h01-episode0')
    parser.add_argument('--output',type=Path,required=True,help='new bundle directory for download; existing bundle for verify')
    parser.add_argument('--token-file',type=Path,help='explicit credential file, read only for download; never stored or passed to the converter')
    args=parser.parse_args()
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        parser.error('Use /usr/bin/python3 -I -B tools/dataset.py ...')
    if not args.output.is_absolute(): parser.error('--output must be absolute')
    if args.mode=='verify':
        if args.token_file: parser.error('verify is offline and does not accept credentials')
        _,files=selection(args.bundle);verify_dataset(args.output/'dataset',files)
        print('Offline SHA256 verification passed:',len(files),'files')
    else:
        download(args.bundle,args.output.resolve(),args.token_file.resolve(strict=True) if args.token_file else None)

if __name__=='__main__':
    try: main()
    except (OSError,ValueError,RuntimeError) as exc:
        print('ERROR:',exc,file=sys.stderr);sys.exit(1)
