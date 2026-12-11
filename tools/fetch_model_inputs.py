"""Download or verify frozen model foundation/config inputs without model imports."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parents[1]
MANIFESTS={'gr00t':'resources/groot-files.json',
           'cosmos':'resources/model-inputs/cosmos-files.json',
           'qwen':'resources/model-inputs/qwen-files.json',
           'wan':'resources/model-inputs/wan-files.json',
           'xiaomi-base':'resources/xiaomi-files.json'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def checked_row(row,manifest):
    relative=Path(row['path']);url=urlsplit(row['url'])
    expected='/'+manifest['repository']+'/resolve/'+manifest['revision']+'/'
    if (relative.is_absolute() or '..' in relative.parts or not relative.parts
        or url.scheme!='https' or url.hostname!='huggingface.co' or url.username or url.password
        or url.query or url.fragment or not re.fullmatch('[0-9a-f]{40}',manifest['revision'])
        or unquote(url.path)!=expected+relative.as_posix()
        or not re.fullmatch('[0-9a-f]{64}',row['sha256']) or type(row['bytes']) is not int or row['bytes']<0):
        raise ValueError('Invalid frozen model file path, revision, URL or digest')
    return relative


def input_request(url,token=None):
    request=Request(url,headers={'User-Agent':'HumanoidDojo-fixed-model-inputs/1'})
    if token:
        # Only the initial fixed HF origin receives the token. urllib does
        # not copy unredirected_headers to signed CDN redirect requests.
        request.add_unredirected_header('Authorization','Bearer '+token)
    return request


def transfer(row,root,manifest,token,verify_only):
    relative=checked_row(row,manifest);target=root/relative
    if target.is_file() and target.stat().st_size==row['bytes'] and sha(target)==row['sha256']:
        return {k:row[k] for k in ('path','bytes','sha256')}
    if verify_only or target.exists() or target.is_symlink():
        raise ValueError('Missing or different frozen file: '+relative.as_posix())
    if not target.parent.resolve().is_relative_to(root.resolve()):
        raise ValueError('Download path leaves the selected output')
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_name(target.name+'.partial')
    if temporary.is_symlink():raise ValueError('Partial output must not be a symlink')
    with urlopen(input_request(row['url'],token),timeout=120) as source,temporary.open('wb') as stream:
        total=0;digest=hashlib.sha256()
        while block:=source.read(8<<20):
            total+=len(block)
            if total>row['bytes']:raise ValueError('Remote file exceeds its frozen size: '+relative.as_posix())
            digest.update(block);stream.write(block)
    if total!=row['bytes'] or digest.hexdigest()!=row['sha256']:
        raise ValueError('Downloaded frozen file identity differs: '+relative.as_posix())
    temporary.replace(target)
    print(json.dumps(dict(file=relative.as_posix(),status='verified',bytes=total)),flush=True)
    return {k:row[k] for k in ('path','bytes','sha256')}


def bind_hub_cache(cache,payload,manifest):
    """Expose the exact snapshot through the original HF offline cache layout."""
    model=cache/('models--'+manifest['repository'].replace('/','--'))
    revision=manifest['revision'];ref=model/'refs/main';snapshot=model/'snapshots'/revision
    if ref.exists() and (ref.is_symlink() or ref.read_text().strip()!=revision):
        raise ValueError('HF cache main points at another revision; select a separate --hub-cache')
    for row in manifest['files']:
        relative=checked_row(row,manifest);target=snapshot/relative;source=payload/relative
        if target.exists() or target.is_symlink():
            if not target.is_file() or sha(target)!=row['sha256']:
                raise ValueError('HF cache snapshot differs: '+relative.as_posix())
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            target.symlink_to(source.absolute())
    ref.parent.mkdir(parents=True,exist_ok=True)
    if not ref.exists():ref.write_text(revision)
    return dict(cache=str(cache),repository=manifest['repository'],revision=revision,
                snapshot=str(snapshot),payload_links=True,original_weights_modified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['download','verify'])
    p.add_argument('bundle',choices=list(MANIFESTS))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--token-file',type=Path)
    p.add_argument('--hub-cache',type=Path,help='Optional explicit original HF offline-cache layout; no model code executes')
    a=p.parse_args();out=a.output.expanduser().resolve();receipt=a.receipt.expanduser().resolve()
    if (ROOT.is_relative_to(out) or receipt.exists() or receipt.is_relative_to(out)
        or any(path.is_relative_to(ROOT) and not path.is_relative_to(ROOT/'models') for path in (out,receipt))):
        p.error('Inputs/receipts must be under models/ or outside the checkout, with a new receipt outside the payload')
    token=None
    if a.token_file:
        token_path=a.token_file.expanduser().resolve(strict=True)
        if token_path.is_relative_to(ROOT) or token_path.is_relative_to(out):p.error('Keep the token file outside the repository and downloaded payload')
        token=token_path.read_text().strip()
        if not token:p.error('Token file is empty')
    manifest_path=ROOT/MANIFESTS[a.bundle];manifest=json.loads(manifest_path.read_text())
    for row in manifest['files']:checked_row(row,manifest)
    if a.mode=='verify' and not out.is_dir():p.error('An existing payload directory is required for verify')
    if a.mode=='download':out.mkdir(parents=True,exist_ok=True)
    try:
        rows=[transfer(row,out,manifest,token,a.mode=='verify') for row in manifest['files']]
        cache=None
        if a.hub_cache:
            path=a.hub_cache.expanduser().resolve()
            if path.is_relative_to(out) or out.is_relative_to(path) or (path.is_relative_to(ROOT) and not path.is_relative_to(ROOT/'models')):
                p.error('Use a separate HF cache under models/ or outside the checkout')
            cache=bind_hub_cache(path,out,manifest)
        result=dict(passed=True,bundle=a.bundle,mode=a.mode,repository=manifest['repository'],revision=manifest['revision'],manifest_sha256=sha(manifest_path),files=rows,
                    total_bytes=sum(row['bytes'] for row in rows),hf_cache=cache,model_imported=False,gpu_used=False,
                    only_manifest_files_verified=True,checkpoint_adaptation_performed=False,anonymous_access_verified=False)
        receipt.parent.mkdir(parents=True,exist_ok=True);receipt.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(passed=True,bundle=a.bundle,files=len(rows),receipt=str(receipt))),flush=True)
    except HTTPError as error:
        # Signed CDN redirects and authentication are deliberately absent
        # from the user-facing error text and persisted receipt.
        p.exit(1,'HTTP '+str(error.code)+' while fetching a fixed model input; check approved model access and retry the same command.\n')


if __name__=='__main__':main()
