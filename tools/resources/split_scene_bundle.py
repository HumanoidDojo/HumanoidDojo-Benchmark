#!/usr/bin/env python3
"""Split one verified legacy scene archive into Git code and an HF asset archive.

This tool preserves payload bytes and runtime paths. It does not publish files.
All members must be covered by the reviewed destination inventory.
"""
import argparse
import copy
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
from audit_hf_archives import write_json


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(8<<20):h.update(block)
    return h.hexdigest()


def encoded(value):
    return (json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode()


def split(repo,ident,source,output):
    plan=json.loads((repo/'resources/file-destinations.json').read_text())
    group=next(r for r in plan['resources'] if r['resource']==ident)
    expected={r['path']:r for r in group['files']}
    legacy_catalog=repo/'resources/legacy/scene-downloads-v1.json'
    downloads=json.loads((legacy_catalog if legacy_catalog.exists() else repo/'resources/scene-downloads.json').read_text())
    legacy=next(r for r in downloads['resources'] if r['id']==ident)
    if source.stat().st_size!=legacy['bytes'] or digest(source)!=group['archive_sha256']:
        raise ValueError('Legacy archive identity mismatch')
    if output.exists():raise ValueError('Use a new asset archive path')
    # Byte-identical code/configuration files share one Git source. Assembly
    # materializes each runtime path explicitly; no runtime symlinks are needed.
    known={}
    record_dir=repo/'resources/scene-bundles';record_dir.mkdir(parents=True,exist_ok=True)
    for other in sorted(record_dir.glob('*.json')):
        previous=json.loads(other.read_text())
        for row in previous.get('code_files',[]):known.setdefault((row['sha256'],row.get('mode',0)&0o111),row['source'])
    assets=[]; code=[]; seen=set(); modes={}; superseded=[]
    # These are legacy mixed-payload inventories. Git retains them as provenance;
    # the assembler regenerates accurate runtime inventories after overlaying code.
    generated={'DELIVERY.json','PAYLOAD.json','bundle/files.json','bundle/manifests/files.json'}
    with tarfile.open(source,'r|gz') as original,tarfile.open(output,'w:gz',compresslevel=6) as target:
        for member in original:
            name=member.name.removeprefix('./')
            if member.isdir():continue
            rel=PurePosixPath(name)
            if not member.isfile() or rel.is_absolute() or '..' in rel.parts or name in seen:
                raise ValueError('Unsafe or duplicate archive member: '+name)
            seen.add(name)
            row=expected[name]; destination=row['destination']; mode=member.mode&0o777
            if destination not in {'HF','GitHub','HF_AND_GITHUB'}:raise ValueError('Unresolved destination: '+name)
            retain=destination in {'HF','HF_AND_GITHUB'} and name not in generated
            move=destination in {'GitHub','HF_AND_GITHUB'} or name in generated
            if name in generated:superseded.append(name)
            h=hashlib.sha256(); size=0
            # A single member is materialized only for small Git source files.
            # Asset bytes stream directly through the gzip writer.
            with original.extractfile(member) as stream:
                if move:
                    data=stream.read();size=len(data);h.update(data)
                    if retain:
                        info=copy.copy(member);info.name=name;target.addfile(info,io.BytesIO(data))
                    key=(h.hexdigest(),mode&0o111)
                    source_name=known.get(key)
                    if source_name is None:
                        local_rel=name.removeprefix('bundle/') if ident!='xr1-h01-741-v1' else name
                        source_name=f'runtime/scene-bundles/{ident}/{local_rel}'
                        path=repo/source_name;path.parent.mkdir(parents=True,exist_ok=True)
                        if path.exists() and path.read_bytes()!=data:raise ValueError('Conflicting Git source: '+source_name)
                        path.write_bytes(data);path.chmod(0o755 if mode&0o111 else 0o644);known[key]=source_name
                    elif digest(repo/source_name)!=h.hexdigest():raise ValueError('Changed shared source: '+source_name)
                    code.append(dict(path=name,source=source_name,bytes=size,sha256=h.hexdigest(),mode=mode))
                else:
                    class Reader:
                        def read(self,n=-1):
                            nonlocal size
                            block=stream.read(n);h.update(block);size+=len(block);return block
                    info=copy.copy(member);info.name=name;target.addfile(info,Reader())
            if size!=row['bytes'] or h.hexdigest()!=row['sha256']:raise ValueError('Member identity mismatch: '+name)
            if retain:assets.append(dict(path=name,bytes=size,sha256=h.hexdigest(),mode=mode))
        if seen!=set(expected):raise ValueError('Archive file set differs from reviewed inventory')
        assets.sort(key=lambda r:r['path']);code.sort(key=lambda r:r['path'])
        asset_manifest=dict(schema='humanoiddojo-assets-only-v1',bundle_id=ident,legacy_archive_sha256=legacy['sha256'],
            code_repository='HumanoidDojo/HumanoidDojo-Benchmark',code_inventory_sha256=hashlib.sha256(encoded(code)).hexdigest(),files=assets)
        payload=encoded(asset_manifest);info=tarfile.TarInfo('HF_ASSETS.json');info.size=len(payload);info.mode=0o644;info.mtime=0
        target.addfile(info,io.BytesIO(payload))
    result=dict(schema='humanoiddojo-split-scene-v1',id=ident,legacy_archive=legacy,
        legacy_file_count=len(expected),asset_archive=dict(filename=output.name,bytes=output.stat().st_size,sha256=digest(output),
            asset_manifest_sha256=hashlib.sha256(payload).hexdigest()),asset_files=assets,code_files=code,
        reconstructed_inventory_paths=superseded,all_original_payload_hashes_preserved=True)
    write_json(record_dir/f'{ident}.json',result)
    print(json.dumps(dict(id=ident,asset_files=len(assets),code_runtime_paths=len(code),unique_code_sources=len({r['source'] for r in code}),asset_archive=result['asset_archive']),indent=2),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--bundle',required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    split(a.repo,a.bundle,a.source,a.output)


if __name__=='__main__':main()
