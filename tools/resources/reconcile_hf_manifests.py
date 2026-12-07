#!/usr/bin/env python3
"""Rebuild GitHub inventories from verified HF archive member hashes.

Run after audit_hf_archives.py and audit_hf_tree.py. Does not modify HF,
archive contents, dataset payloads, or runtime algorithms.
"""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import subprocess
from audit_hf_archives import write_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diff_rows(old, new):
    old, new = {r['path']:r for r in old}, {r['path']:r for r in new}
    return dict(removed=sorted(old.keys()-new.keys()), added=sorted(new.keys()-old.keys()),
                changed=sorted(k for k in old.keys()&new.keys() if old[k]!=new[k]))


def classify(path):
    """Ordered file-level rules; unknown files are explicit review items."""
    p = Path(path)
    suffix, name, low = p.suffix.lower(), p.name.lower(), path.lower()
    if suffix in {'.py','.sh','.bash','.cpp','.cc','.c','.h','.hpp','.cu','.cuh','.js','.ts','.ipynb','.cmake','.html','.css','.bat'} or name in {'dockerfile','makefile','cmakelists.txt'}:
        return 'GitHub', 'code_or_build_recipe'
    if suffix in {'.whl','.deb','.so','.dll','.dylib','.pyc','.pyo'} or '.so.' in name:
        return 'EXTERNAL_DEPENDENCY', 'upstream_package_or_generated_binary'
    if suffix in {'.onnx','.pt','.pth','.safetensors','.ckpt'}:
        return 'HF', 'model_weights'
    if any(x in name for x in ['license','third_party','third-party','notice','credits','copyright']):
        return 'HF_AND_GITHUB', 'retain_attribution_with_assets_and_code'
    if suffix in {'.usd','.usda','.usdc','.usdz','.xml','.mjb','.urdf','.obj','.stl','.ply','.dae','.mtl','.mdl','.png','.jpg','.jpeg','.exr','.hdr','.tga','.bmp','.dds','.ktx','.ktx2','.gif','.tif','.tiff','.webp','.cube','.blend','.fbx','.bin','.npy','.npz','.parquet','.mp4','.wav','.ogg','.ttf','.otf','.mesh','.svg','.stp','.step','.ocio','.model','.glb','.gltf','.spi1d','.spimtx'}:
        return 'HF', 'scene_robot_data_or_media_asset'
    if suffix in {'.tar','.gz','.zip','.7z','.zst'}:
        return 'REVIEW', 'nested_archive_requires_member_audit'
    if suffix == '.json' and (any(part in path for part in [
        '/source/blender_master/robots/', '/asset_library/', '/isaac_assets/',
        '/source/external/', '/models/assets/', '/camera_mounts/'
    ]) or name.startswith('g1_o06_chair_collision') or name == 'assets-manifest.json'):
        return 'HF', 'static_geometry_collision_or_asset_metadata_content_reviewed'
    if '/tactile_assets/' in low:
        return 'HF', 'static_tactile_layout_and_calibration'
    if '/pretrained/' in low or '/policy-reference-banks/' in low:
        return 'HF', 'model_support_files_or_recorded_reference_data'
    if '/scenes/' in low and suffix == '.json':
        return 'HF', 'scene_layout_or_initial_state_metadata'
    if '/provenance/' in low or name.startswith('case-') or name in {'source.json','sources.json','source_manifest.json'}:
        return 'HF', 'asset_or_episode_provenance'
    if 'manifest' in low or name in {'files.json','delivery.json','payload.json','source-lock.json','package_validation.json','moving_video_validation.json'}:
        return 'HF_AND_GITHUB', 'artifact_manifest_on_hf_version_binding_on_github'
    if name.startswith('readme'):
        return 'HF_AND_GITHUB', 'asset_usage_docs_and_code_docs_to_split'
    if suffix == '.md':
        return ('HF', 'asset_documentation') if '/figure_dojo/' in low or '/source/external/' in low else ('GitHub', 'code_or_workflow_documentation')
    if suffix in {'.json','.yaml','.yml','.toml','.ini','.cfg','.lock','.txt'} or name in {'.gitignore','.gitattributes'}:
        return 'GitHub', 'runtime_algorithm_or_dependency_configuration'
    return 'REVIEW', 'unrecognized_file_requires_review'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--audit-dir',type=Path,required=True)
    parser.add_argument('--baseline',default='46ed4be1a7228d9f974d0dbca0c74c4b1ff584c4')
    a=parser.parse_args(); root=a.repo; res=root/'resources'
    def original(path):
        return json.loads(subprocess.check_output(['git','show',f'{a.baseline}:{path}'],cwd=root))
    downloads=json.loads((res/'scene-downloads.json').read_text())
    catalog=original('resources/catalog.json')
    tree=json.loads((a.audit_dir/'scenes-tree.json').read_text())
    remote={r['path']:r for r in tree['entries'] if r['type']=='file'}
    sidecars=json.loads((a.audit_dir/'hf-sidecars.json').read_text())
    report=dict(schema='humanoiddojo-manifest-reconciliation-v1',baseline_git_commit=a.baseline,
                hf_scene_revision=tree['revision'],scope='Verified archive files; no HF payload changes',resources=[])
    classifications=[]
    nested_path=a.audit_dir/'full40-nested-archive.json'
    nested=json.loads(nested_path.read_text()) if nested_path.exists() else None
    for r in catalog['resources']:
        if r['id'] not in {'fivefinger-cpu','fivefinger-render-control','full40-render-control'}:
            continue
        ident=r['id']; audited=json.loads((a.audit_dir/f'{ident}-archive.json').read_text())
        assert audited['archive_verified']
        spec=next(x for x in downloads['resources'] if x['id']==ident)
        for key in ['bytes','sha256']:
            assert spec[key]==audited['archive'][key]
        hf=remote['scenes/v1.0/'+ident+'.tar.gz']
        assert hf['lfs']['oid']==spec['sha256'] and hf['size']==spec['bytes']
        assert all('type' not in x for x in audited['members']), 'Linked members require review'
        included=[dict(x,path=x['path'].removeprefix('bundle/')) for x in audited['members'] if x['path'].startswith('bundle/')]
        embedded=audited['embedded_manifests']; delivery=copy.deepcopy(embedded['DELIVERY.json'])
        declared=copy.deepcopy(delivery['included_files'])
        delivery['included_files']=included
        manifest_ref=delivery.get('current_manifest_file',delivery['original_manifest_file'])
        manifest_path=manifest_ref['path']
        observed_ref=next(x for x in included if x['path']==manifest_path)
        runtime=sorted([x for x in included if x['path']!=manifest_path],key=lambda x:x['path'])
        assert not ({x['path'] for x in included}&{x['path'] for x in delivery['external_dependencies']})
        current_embedded=embedded['bundle/'+manifest_path]
        assert isinstance(current_embedded,list)
        internal_expected = runtime if 'current_manifest_file' in delivery else sorted(runtime+delivery['external_dependencies'],key=lambda x:x['path'])
        internal_diff=diff_rows(current_embedded,internal_expected)
        delivery['current_manifest_file']=observed_ref
        delivery['audit_source']=dict(repository=downloads['repository'],revision=downloads['revision'],archive_sha256=spec['sha256'])
        delivery['embedded_manifest_consistent']=not any(internal_diff.values())
        # The canonical runtime inventory is regenerated; original_manifest_file
        # remains explicitly historical and must not be used for current validation.
        write_json(res/r['manifest'],runtime)
        write_json(res/r['delivery_manifest'],delivery)
        old=original('resources/'+r['delivery_manifest'])
        sidecar=sidecars[r['manifest']]
        assert sidecar['content']['archive_sha256']==spec['sha256']
        report['resources'].append(dict(id=ident,archive_bytes=spec['bytes'],archive_sha256=spec['sha256'],
            archive_members=len(audited['members']),before_included_files=len(old['included_files']),included_files=len(included),
            external_dependency_files=len(delivery['external_dependencies']),
            github_changes=diff_rows(old['included_files'],included),
            embedded_delivery_changes=diff_rows(declared,included),embedded_runtime_changes=internal_diff,
            hf_sidecar_sha256=sidecar['sha256'],hf_sidecar_changes=diff_rows(sidecar['content']['files'],included)))
        r.update(files=len(runtime),bytes=sum(x['bytes'] for x in runtime),included_files=len(included),
            included_bytes=sum(x['bytes'] for x in included),external_dependency_files=len(delivery['external_dependencies']),
            manifest_sha256=sha(res/r['manifest']),delivery_manifest_sha256=sha(res/r['delivery_manifest']),
            archive_bytes=spec['bytes'],archive_sha256=spec['sha256'],download_url=spec['url'],revision=downloads['revision'],
            manifest_semantics='delivered bundle files excluding the embedded manifest itself; external dependencies listed separately in delivery manifest',
            inventory_audit='resources/manifest-reconciliation.json',download_acceptance='resources/manifest-reconciliation.json')
    scope_hash=sha(res/catalog['publication_scope'])
    report['publication_scope_binding']=dict(before=catalog['publication_scope_sha256'],after=scope_hash,
        note='Rehash existing metadata only; publication scope content is unchanged')
    catalog['publication_scope_sha256']=scope_hash
    if nested:
        assert nested['archive_verified']
        physics=next(x for x in catalog['resources'] if x['id']=='main40-physics')
        assert physics['archive_sha256']==nested['archive']['sha256']
        physics['delivery']='Verified nested archive in the HF full40-render-control resource; source is not stored in GitHub.'
        physics['container_resource']='full40-render-control'
        physics['container_member']=nested['archive']['path']
        report['nested_archive']=dict(path=nested['archive']['path'],sha256=nested['archive']['sha256'],files=len(nested['members']),
            members_verified=nested.get('members_verified',True),verification_note=nested.get('verification_note','Fresh decompression and member hash verification'))
    write_json(res/'catalog.json',catalog)
    write_json(res/'manifest-reconciliation.json',report)
    for spec in downloads['resources']:
        ident=spec['id']; audited=json.loads((a.audit_dir/f'{ident}-archive.json').read_text())
        assert audited['archive_verified']
        rows=[]
        for member in audited['members']:
            destination,reason=classify(member['path'])
            if ident=='full40-render-control' and nested and member['path']==nested['archive']['path']:
                assert member['sha256']==nested['archive']['sha256']
                destination,reason='HF','hash_bound_nested_physics_scene_archive'
            rows.append(dict(**member,destination=destination,reason=reason))
        classifications.append(dict(resource=ident,archive_sha256=audited['archive']['sha256'],
            counts=dict(Counter(x['destination'] for x in rows)),files=rows))
    if nested:
        nested_rows=[]
        for member in nested['members']:
            destination,reason=classify(member['path'])
            if Path(member['path']).suffix.lower()=='.json':
                destination,reason='HF','physics_scene_initial_state_metadata'
            nested_rows.append(dict(**member,destination=destination,reason=reason))
        assert all(x['destination']=='HF' for x in nested_rows), 'Nested scene archive contains non-assets; split it before assigning HF'
        classifications.append(dict(resource='full40-render-control::bundle/resources/full40.tar.zst',
            archive_sha256=nested['archive']['sha256'],members_verified=nested.get('members_verified',True),
            verification=nested.get('verification_note','Fresh decompression and member hash verification'),
            counts=dict(Counter(x['destination'] for x in nested_rows)),files=nested_rows))
    dataset=json.loads((a.audit_dir/'dataset-tree.json').read_text())
    data_rows=[]
    for row in dataset['entries']:
        if row['type']!='file':continue
        suffix=Path(row['path']).suffix.lower()
        assert suffix in {'','.parquet','.mp4','.json','.jsonl','.md'}, row['path']
        record=dict(path=row['path'],bytes=row['size'],destination='HF',reason='dataset_payload_metadata_or_dataset_card')
        if row.get('lfs'):record['hf_lfs_sha256']=row['lfs']['oid']
        else:record['git_blob_oid']=row['oid']
        data_rows.append(record)
    classifications.append(dict(resource='HumanoidLab/HumanoidDojo',revision=dataset['revision'],
        verification=dataset['verification'],counts={'HF':len(data_rows)},files=data_rows))
    write_json(res/'file-destinations.json',dict(schema='humanoiddojo-file-destinations-v1',
        scope='Destination plan only; no files migrated',
        destinations={'HF':'Data, scenes, robot geometry, calibration, model weights',
            'GitHub':'Source, algorithms, runtime configuration, build/install/test scripts',
            'HF_AND_GITHUB':'Artifact metadata/licenses travel with HF assets; authoritative code-side copies or bindings in GitHub',
            'EXTERNAL_DEPENDENCY':'Use upstream package or image registry; do not vendor compiled dependencies into Git',
            'REVIEW':'Do not migrate until explicitly reviewed'},resources=classifications))
    print(json.dumps([{k:v for k,v in r.items() if k!='files'} for r in classifications],indent=2))


if __name__=='__main__':main()
