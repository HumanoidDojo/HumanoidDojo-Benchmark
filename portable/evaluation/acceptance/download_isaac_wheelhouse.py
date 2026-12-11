"""Cache original Isaac/CUDA wheels from official indexes, without installation.

Existing wheels remain unchanged. Exact versions, compatible cp311/Linux tags,
index SHA256 (when advertised), and complete ZIP CRCs are checked. A partial
receipt and resumable .part files survive network failures. Nothing is uploaded.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import platform
import shutil
import threading
import time
from urllib.parse import parse_qs, unquote, urljoin, urlsplit, urlunsplit
import zipfile

import requests
from packaging.tags import compatible_tags, cpython_tags, sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


PRINT_LOCK = threading.Lock()


def log(*values):
    with PRINT_LOCK:
        print(*values, flush=True)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def check_wheel(path, expected=None):
    actual = sha(path)
    if expected and actual != expected:
        raise ValueError('Wheel SHA256 differs from official index: '+path.name)
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError('Wheel ZIP CRC failed: '+path.name+'/'+bad)
    return dict(filename=path.name, bytes=path.stat().st_size, sha256=actual,
                index_sha256=expected, zip_crc_verified=True, original_wheel_bytes=True)


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'a' and 'href' in attrs:
            self.links.append(attrs)


def request_index(url, retries):
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=(25, 90))
            response.raise_for_status()
            return response
        except (requests.RequestException, OSError):
            if attempt+1 == retries:
                raise
            time.sleep(min(2**attempt, 15))


def compatible_rank():
    platforms = list(dict.fromkeys(t.platform for t in sys_tags() if t.platform != 'any'))
    tags = list(cpython_tags((3, 11), abis=['cp311'], platforms=platforms))
    tags += list(compatible_tags((3, 11), interpreter='cp311', platforms=platforms))
    return {tag:index for index, tag in reversed(list(enumerate(tags)))}


def candidates(name, version, rank, retries):
    normalized = canonicalize_name(name)
    index = 'https://pypi.nvidia.com/'+normalized+'/'
    parser = Links()
    try:
        parser.feed(request_index(index, retries).text)
    except requests.RequestException:
        if not normalized.startswith('nvidia-'):
            raise
        # A missing/unavailable NVIDIA project index may still have the exact
        # original CUDA distribution on the official PyPI JSON endpoint.
    found = []
    for attrs in parser.links:
        url = urljoin(index, attrs['href'])
        parts = urlsplit(url)
        filename = unquote(parts.path.rsplit('/', 1)[-1])
        try:
            wheel_name, wheel_version, _, tags = parse_wheel_filename(filename)
        except Exception:
            continue
        ranks = [rank[tag] for tag in tags if tag in rank]
        if canonicalize_name(wheel_name) != normalized or wheel_version != Version(version) or not ranks:
            continue
        expected = parse_qs(parts.fragment).get('sha256', [None])[0]
        found.append(dict(filename=filename, url=urlunsplit(parts._replace(fragment='')),
                          source_index=index, expected_sha256=expected, rank=min(ranks)))
    if not found and normalized.startswith('nvidia-'):
        # CUDA distributions also publish the same official wheels on PyPI.
        index = 'https://pypi.org/pypi/'+normalized+'/'+version+'/json'
        payload = request_index(index, retries).json()
        for row in payload.get('urls', []):
            filename = row['filename']
            try:
                wheel_name, wheel_version, _, tags = parse_wheel_filename(filename)
            except Exception:
                continue
            ranks = [rank[tag] for tag in tags if tag in rank]
            if canonicalize_name(wheel_name) == normalized and wheel_version == Version(version) and ranks:
                found.append(dict(filename=filename,url=row['url'],source_index=index,
                                  expected_sha256=row['digests']['sha256'],rank=min(ranks)))
    if not found:
        raise ValueError('No official cp311/Linux-compatible wheel for '+name+'=='+version)
    return sorted(found, key=lambda row:(row['rank'],row['filename']))


def download(candidate, output, retries):
    target = output/candidate['filename']; part = target.with_name(target.name+'.part')
    expected = candidate['expected_sha256']
    if target.exists():
        return dict(check_wheel(target, expected), source_url=candidate['url'],
                    source_index=candidate['source_index'], reused_existing=True)
    errors = []
    for attempt in range(retries):
        offset = part.stat().st_size if part.exists() else 0
        headers = {'Accept-Encoding':'identity'}
        if offset:
            headers['Range'] = 'bytes='+str(offset)+'-'
        try:
            with requests.get(candidate['url'], headers=headers, stream=True, timeout=(30, 90)) as response:
                if response.status_code == 416 and offset:
                    row = check_wheel(part, expected)
                else:
                    response.raise_for_status()
                    if response.status_code == 206:
                        content_range = response.headers.get('Content-Range', '')
                        if not content_range.startswith('bytes '+str(offset)+'-'):
                            raise ValueError('Server returned a different byte range')
                        mode = 'ab'
                    else:
                        mode = 'wb'  # Server ignored Range: restart instead of appending.
                    with part.open(mode) as stream:
                        for block in response.iter_content(4*1024*1024):
                            if block:
                                stream.write(block)
                    row = check_wheel(part, expected)
            part.rename(target)
            row['filename'] = target.name
            return dict(row, source_url=candidate['url'],source_index=candidate['source_index'],
                        reused_existing=False, attempts=attempt+1, earlier_errors=errors)
        except (requests.RequestException, OSError, ValueError, zipfile.BadZipFile) as error:
            errors.append(type(error).__name__+': '+str(error))
            # A completed invalid file cannot be repaired by requesting its tail.
            if isinstance(error, (ValueError, zipfile.BadZipFile)) and part.exists():
                part.unlink()
            log('retry',target.name,attempt+1,'retained_bytes',part.stat().st_size if part.exists() else 0,type(error).__name__)
            if attempt+1 < retries:
                time.sleep(min(2**attempt, 20))
    raise RuntimeError(candidate['filename']+' failed: '+errors[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--retries',type=int,default=8)
    args = parser.parse_args()
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise ValueError('This acceptance target requires a Linux x86_64 host')
    if args.workers < 1 or args.retries < 1:
        raise ValueError('workers and retries must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    rank = compatible_rank()
    inventory = json.loads(args.inventory.read_text())
    expected = {canonicalize_name(name):version for name,version in inventory if canonicalize_name(name) != 'pip'}
    expected['wheel'] = '0.45.1'  # Explicit compatible frontend, SDK packaging remains 23.0.
    rows, failures = [], []
    covered = set()
    for cached in sorted(args.cache.glob('*.whl')):
        name,version,_,tags = parse_wheel_filename(cached.name); name=canonicalize_name(name)
        if name not in expected or str(version) != expected[name] or not any(tag in rank for tag in tags):
            raise ValueError('Unexpected cache wheel version/platform: '+cached.name)
        target = args.output/cached.name
        if not target.exists():
            try:
                os.link(cached,target)
            except OSError:
                shutil.copyfile(cached,target)
        if sha(cached) != sha(target):
            raise ValueError('Cache original bytes differ: '+cached.name)
        rows.append(dict(check_wheel(target), source='existing original wheel cache',
                         source_cache=str(cached), hard_linked=os.stat(cached).st_ino==os.stat(target).st_ino))
        covered.add(name)
    missing = [(name,version) for name,version in expected.items() if name not in covered]
    log('Original cache wheels verified:',len(rows),'missing exact packages:',len(missing))
    def fetch(item):
        name,version=item
        if not (name.startswith('isaacsim') or name.startswith('nvidia-')):
            raise ValueError('Missing non-NVIDIA package in supplied cache: '+name+'=='+version)
        options = candidates(name,version,rank,args.retries)
        selected=options[0]
        log('Downloading',name,version,selected['filename'])
        result=download(selected,args.output,args.retries)
        return dict(result,name=name,version=version)
    def receipt():
        report=dict(schema='humanoiddojo-original-isaac-wheelhouse-v1',
            sdk_version='5.1.0.0',python_abi='cp311',target='Linux x86_64 / current glibc compatibility tags',
            inventory_sha256=sha(args.inventory),original_wheel_bytes=True,repacked=False,uploaded=False,
            explicit_inventory_changes={'pip':'provided by Conda; not a runtime wheel requirement','wheel':'0.48.0 -> 0.45.1 for SDK packaging==23.0'},
            expected_packages=len(expected),verified_wheels=len(rows),complete=not failures and len(rows)==len(expected),
            wheels=sorted(rows,key=lambda row:row['filename']),failures=failures)
        temporary=args.output/'download-receipt.json.tmp'
        temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(args.output/'download-receipt.json')
        return report
    receipt()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(fetch,item):item for item in missing}
        for future in as_completed(pending):
            item=pending[future]
            try:
                row=future.result();rows.append(row);log('Verified',row['filename'],row['bytes'])
            except Exception as error:
                failures.append(dict(name=item[0],version=item[1],error=type(error).__name__+': '+str(error)));log('FAILED',item[0],type(error).__name__,str(error))
            receipt()
    report=receipt();log(json.dumps({key:report[key] for key in ['complete','verified_wheels','expected_packages','failures']},indent=2))
    return 0 if report['complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
