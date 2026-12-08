#!/usr/bin/env python3
"""Verify HF assets and Git-managed code, then assemble the original runtime layout.

No network access or implicit model downloads. Original algorithms are copied
byte-for-byte from their pinned Git inventory. Output must be a new directory.
"""
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import shutil
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(8<<20):h.update(block)
    return h.hexdigest()


def encoded(obj):
    return (json.dumps(obj,indent=2,ensure_ascii=False)+'\n').encode()


def safe(root,name):
    rel=PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts or not rel.parts or str(rel)!=name:
        raise ValueError('Unsafe inventory path: '+name)
    out=root.joinpath(*rel.parts)
    if not out.resolve().is_relative_to(root.resolve()) or any(x.is_symlink() for x in [out,*out.parents] if x!=root.parent):
        raise ValueError('Symlink or escaped inventory path: '+name)
    return out


def check(root,row,name_key='path'):
    path=safe(root,row[name_key])
    if not path.is_file() or path.stat().st_size!=row['bytes'] or digest(path)!=row['sha256']:
        raise ValueError('File identity mismatch: '+row[name_key])
    return path


def inventory(root,exclude=()):
    return [dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=digest(p))
            for p in sorted(root.rglob('*')) if p.is_file() and str(p.relative_to(root)) not in exclude]


def regenerate_manifests(workspace):
    delivery=workspace/'DELIVERY.json'
    if delivery.is_file():
        spec=json.loads(delivery.read_text());bundle=workspace/'bundle'
        reference=spec.get('current_manifest_file',spec['original_manifest_file'])
        destination=safe(bundle,reference['path'])
        destination.write_bytes(encoded(inventory(bundle,exclude=(reference['path'],))))
        spec['current_manifest_file']=dict(path=reference['path'],bytes=destination.stat().st_size,sha256=digest(destination))
        spec['included_files']=inventory(bundle)
        spec['assembly_note']='Current manifests regenerated after verified HF asset / Git code assembly; original algorithms unchanged.'
        delivery.write_bytes(encoded(spec))
    payload=workspace/'PAYLOAD.json'
    if payload.is_file():
        spec=json.loads(payload.read_text());spec['files']=inventory(workspace,exclude=('PAYLOAD.json',))
        payload.write_bytes(encoded(spec))


def assemble(bundle_id,archive,output,repo=ROOT):
    repo=repo.resolve();archive=archive.resolve();output=output.absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(repo) or archive.is_relative_to(output.resolve()):
        raise ValueError('Use a new output directory outside the checkout and archive')
    spec_path=safe(repo,f'resources/scene-bundles/{bundle_id}.json')
    spec=json.loads(spec_path.read_text());artifact=spec['asset_archive']
    if archive.stat().st_size!=artifact['bytes'] or digest(archive)!=artifact['sha256']:
        raise ValueError('HF asset archive identity mismatch')
    expected={r['path']:r for r in spec['asset_files']}
    if len(expected)!=len(spec['asset_files']):raise ValueError('Duplicate asset inventory path')
    codes={r['path']:r for r in spec['code_files']}
    if len(codes)!=len(spec['code_files']):raise ValueError('Duplicate code inventory path')
    overrides={row['path']:row for row in spec.get('git_metadata_overrides',[])}
    if len(overrides)!=len(spec.get('git_metadata_overrides',[])):raise ValueError('Duplicate Git metadata override')
    for name,row in overrides.items():
        if (name not in expected or name not in codes or not name.endswith('.json')
                or row.get('asset_sha256')!=expected[name]['sha256']
                or row.get('code_sha256')!=codes[name]['sha256']):
            raise ValueError('Invalid explicit Git metadata override: '+name)
    for row in codes.values():
        check(repo,row,'source')
        if row['path'] in expected and any(row[k]!=expected[row['path']][k] for k in ('bytes','sha256')):
            if row['path'] not in overrides:raise ValueError('Conflicting asset/code overlap: '+row['path'])
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=output.name+'.partial-',dir=output.parent))
    try:
        seen=set();asset_manifest=None
        with tarfile.open(archive,'r|gz') as tar:
            for member in tar:
                name=member.name
                if not member.isfile() or name in seen:raise ValueError('Unsafe or duplicate asset member')
                target=safe(stage,name);seen.add(name)
                if name=='HF_ASSETS.json':
                    data=tar.extractfile(member).read()
                    if hashlib.sha256(data).hexdigest()!=artifact['asset_manifest_sha256']:raise ValueError('Asset manifest identity mismatch')
                    asset_manifest=json.loads(data);continue
                if name not in expected:raise ValueError('Unexpected HF asset: '+name)
                row=expected[name]
                if member.size!=row['bytes']:raise ValueError('Asset size mismatch: '+name)
                target.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();size=0
                with tar.extractfile(member) as src,target.open('xb') as dst:
                    while block:=src.read(8<<20):dst.write(block);h.update(block);size+=len(block)
                if size!=row['bytes'] or h.hexdigest()!=row['sha256']:raise ValueError('Asset hash mismatch: '+name)
                target.chmod(row.get('mode',0o644))
        if seen!=set(expected)|{'HF_ASSETS.json'}:raise ValueError('HF asset file set mismatch')
        if asset_manifest is None or asset_manifest['files']!=spec['asset_files'] or asset_manifest['bundle_id']!=bundle_id:
            raise ValueError('Asset manifest does not describe this bundle')
        # The HF header's code hash records the originally tested release only.
        # Current code identity belongs to Git, so an algorithm-only update does
        # not require rebuilding or uploading immutable scene assets.
        if asset_manifest['legacy_archive_sha256']!=spec['legacy_archive']['sha256']:
            raise ValueError('Asset source identity mismatch')
        for name,row in codes.items():
            target=safe(stage,name)
            if target.exists() and name not in overrides:check(stage,row);continue
            if name in overrides:check(stage,expected[name])
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(check(repo,row,'source'),target);target.chmod(row.get('mode',0o644));check(stage,row)
        if {str(p.relative_to(stage)) for p in stage.rglob('*') if p.is_file()}!=set(expected)|set(codes):
            raise ValueError('Assembled runtime file set mismatch')
        regenerate_manifests(stage)
        receipt=dict(schema='humanoiddojo-scene-install-v1',bundle_id=bundle_id,asset_archive_sha256=artifact['sha256'],
            code_inventory_sha256=hashlib.sha256(encoded(spec['code_files'])).hexdigest(),asset_files=len(expected),
            original_release_code_inventory_sha256=asset_manifest.get('code_inventory_sha256'),
            code_runtime_paths=len(codes),algorithms_copied_without_changes=True,
            generated_runtime_manifests=spec['reconstructed_inventory_paths'],git_metadata_overrides=list(overrides.values()))
        (stage/'SCENE_INSTALL.json').write_bytes(encoded(receipt))
        stage.rename(output)
        return receipt
    except BaseException:
        shutil.rmtree(stage)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(json.dumps(assemble(a.bundle,a.archive,a.output),indent=2))


if __name__=='__main__':main()
