#!/usr/bin/env python3
"""Bind the active Git catalog to a published asset-only HF revision."""
import argparse,copy,hashlib,json
from pathlib import Path
from audit_hf_archives import write_json


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--hf-revision',required=True);a=p.parse_args();root=a.repo;res=root/'resources'
 legacy=res/'legacy';legacy.mkdir(exist_ok=True)
 for source,target in [(res/'scene-downloads.json',legacy/'scene-downloads-v1.json'),(res/'catalog.json',legacy/'catalog-before-split.json'),(root/'portable/xr1_h01/release.json',legacy/'h01-release-v1.json')]:
  if not target.exists():target.write_bytes(source.read_bytes())
 downloads=json.loads((legacy/'scene-downloads-v1.json').read_text());downloads['revision']=a.hf_revision
 catalog=json.loads((legacy/'catalog-before-split.json').read_text())
 specs={p.stem:json.loads(p.read_text()) for p in (res/'scene-bundles').glob('*.json')}
 assert len(specs)==4
 for row in downloads['resources']:
  spec=specs[row['id']];artifact=spec['asset_archive'];path='scenes/v1.0/'+artifact['filename']
  row.update(url=f"https://huggingface.co/datasets/{downloads['repository']}/resolve/{a.hf_revision}/{path}",bytes=artifact['bytes'],sha256=artifact['sha256'],revision=a.hf_revision,assets_only=True,assembly_tool='tools/assemble_scene_bundle.py')
  if row['id']=='xr1-h01-741-v1':row['scope']='H01 / frozen initial 01; HF assets plus Git runtime code; controller and policy weights acquired separately'
  entry=next((r for r in catalog['resources'] if r['id']==row['id']),None)
  if entry is None:
   entry=dict(id=row['id'],manifest_location='resources_directory',status='official_release_v1.1',weight_payload_excluded=True)
   catalog['resources'].append(entry)
  for key in ['delivery_manifest','delivery_manifest_sha256']:
   if key in entry:entry['legacy_'+key]=entry.pop(key)
  entry.update(manifest=f"scene-bundles/{row['id']}.json",manifest_location='resources_directory',manifest_sha256=sha(res/'scene-bundles'/f"{row['id']}.json"),
   files=len(spec['asset_files']),included_files=len(spec['asset_files']),bytes=sum(r['bytes'] for r in spec['asset_files']),included_bytes=sum(r['bytes'] for r in spec['asset_files']),
   code_runtime_paths=len(spec['code_files']),archive_filename=artifact['filename'],archive_bytes=artifact['bytes'],archive_sha256=artifact['sha256'],download_url=row['url'],revision=a.hf_revision,
   manifest_semantics='HF assets and Git code mappings are separate; files/bytes count HF asset payload only',delivery_role='asset_only_scene_bundle',
   assembly_tool='tools/assemble_scene_bundle.py',status='official_release_v1.1',inventory_audit='resources/scene-migration-validation.json',download_acceptance='resources/scene-migration-validation.json')
 write_json(res/'scene-downloads.json',downloads);write_json(res/'catalog.json',catalog)
 release=json.loads((legacy/'h01-release-v1.json').read_text());artifact=specs['xr1-h01-741-v1']['asset_archive'];release.update(id='xr1-h01-741-v2-assets',revision=a.hf_revision)
 release['scene']=dict(hub_path='scenes/v1.0/'+artifact['filename'],filename=artifact['filename'],bytes=artifact['bytes'],sha256=artifact['sha256'],assets_only=True,bundle_id='xr1-h01-741-v1')
 write_json(root/'portable/xr1_h01/release.json',release)
 print('Bound all four scene resources to HF revision',a.hf_revision)


if __name__=='__main__':main()
