#!/usr/bin/env python3
"""Inspect a zstd tar nested in an already verified, revision-pinned gzip tar.

Requires requests, huggingface_hub and the zstd executable. No members are
extracted to the filesystem. Only the explicitly named nested archive is saved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import requests
from urllib3.exceptions import HTTPError as Urllib3HTTPError
from huggingface_hub import get_token
from audit_hf_archives import HashReader, write_json


class ResumableReader:
    """Resume compressed bytes without restarting decompression after a timeout."""
    def __init__(self, url, headers):
        self.url, self.headers = url, headers
        self.offset, self.retries, self.response = 0, 0, None

    def read(self, size):
        while True:
            try:
                if self.response is None:
                    headers = dict(self.headers)
                    if self.offset:
                        headers['Range'] = f'bytes={self.offset}-'
                    self.response = requests.get(self.url, headers=headers, stream=True, timeout=(30, 45))
                    self.response.raise_for_status()
                    if self.offset and (self.response.status_code != 206 or not self.response.headers.get('Content-Range','').startswith(f'bytes {self.offset}-')):
                        raise ValueError('Server did not honor compressed-byte resume range')
                data = self.response.raw.read(size)
                self.offset += len(data)
                return data
            except (requests.RequestException, Urllib3HTTPError, OSError) as error:
                self.retries += 1
                if self.response is not None:
                    self.response.close()
                self.response = None
                if self.retries > 6:
                    raise
                print(f'Resuming at {self.offset} bytes after {type(error).__name__}', flush=True)

    def close(self):
        if self.response is not None:
            self.response.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent-audit',type=Path,required=True)
    p.add_argument('--member',required=True)
    p.add_argument('--temporary-file',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); parent=json.loads(a.parent_audit.read_text())
    if not parent['archive_verified']:
        raise ValueError('Parent archive must be verified first')
    wanted=next(r for r in parent['members'] if r['path']==a.member)
    if a.temporary_file.exists():
        raise ValueError('Use a new temporary archive path')
    token=get_token(); headers={'Authorization':f'Bearer {token}'} if token else {}
    from contextlib import closing
    with closing(ResumableReader(parent['archive']['url'], headers)) as response:
        with tarfile.open(fileobj=HashReader(response,'parent stream'),mode='r|gz') as archive:
            for member in archive:
                if member.name.removeprefix('./')!=a.member:
                    continue
                if not member.isfile():
                    raise ValueError('Nested archive must be a regular file')
                h=hashlib.sha256(); size=0
                with archive.extractfile(member) as source,a.temporary_file.open('xb') as output:
                    while chunk:=source.read(1024*1024):
                        h.update(chunk); output.write(chunk); size+=len(chunk)
                if size!=wanted['bytes'] or h.hexdigest()!=wanted['sha256']:
                    raise ValueError('Nested archive checksum mismatch')
                break
            else:
                raise ValueError('Nested archive not found')
    rows=[]; names=set()
    with subprocess.Popen(['zstd','--long=30','-dc',str(a.temporary_file)],stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode='r|') as archive:
            for member in archive:
                name=member.name.removeprefix('./')
                if name in names:
                    raise ValueError(f'Duplicate nested path: {name}')
                names.add(name)
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f'Non-regular nested member needs review: {name}')
                with archive.extractfile(member) as source:
                    digest=hashlib.sha256()
                    while chunk:=source.read(1024*1024):
                        digest.update(chunk)
                rows.append(dict(path=name,bytes=member.size,sha256=digest.hexdigest()))
        while proc.stdout.read(1024*1024):
            pass
        if proc.wait()!=0:
            raise ValueError('zstd decompression failed')
    write_json(a.output,dict(parent_archive_sha256=parent['archive']['sha256'],archive=wanted,
                            archive_verified=True,members=rows))
    print(f'Verified {len(rows)} nested files')


if __name__=='__main__':main()
