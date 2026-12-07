#!/usr/bin/env python3
"""Refresh Git code identities after algorithm edits without modifying HF assets."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_hf_archives import write_json


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--write',action='store_true');a=p.parse_args();changes=[];updated={}
 for path in sorted((a.repo/'resources/scene-bundles').glob('*.json')):
  spec=json.loads(path.read_text());changed=False
  for row in spec['code_files']:
   source=a.repo/row['source']
   if not source.resolve().is_relative_to(a.repo.resolve()) or source.is_symlink():raise ValueError('Unsafe Git source path')
   data=source.read_bytes();new=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
   if any(row[k]!=v for k,v in new.items()):
    changes.append(dict(bundle=spec['id'],runtime_path=row['path'],source=row['source'],before={k:row[k] for k in new},after=new));row.update(new);changed=True
  if changed and a.write:write_json(path,spec);updated[spec['id']]=hashlib.sha256(path.read_bytes()).hexdigest()
 if updated:
  path=a.repo/'resources/catalog.json';catalog=json.loads(path.read_text())
  for row in catalog['resources']:
   if row['id'] in updated:row['manifest_sha256']=updated[row['id']]
  write_json(path,catalog)
 print(json.dumps(dict(changes=changes,written=a.write,asset_archives_modified=False),indent=2))
 if changes and not a.write:raise SystemExit(1)


if __name__=='__main__':main()
