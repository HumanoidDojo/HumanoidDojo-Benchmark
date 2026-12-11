"""Reconstruct the original pinned LeRobot package from existing frozen sources."""
import hashlib
import json
from pathlib import Path
import shutil


def prepare(repo,output):
    repo=Path(repo);output=Path(output)
    if output.exists():raise ValueError('Use a new private LeRobot source directory')
    prefix='benchmark/sources/models/pi05/external/lerobot/'
    original=json.loads((repo/'policies/pi05/source-files.json').read_text())
    supplement=json.loads((repo/'portable/pi05/source-supplement.json').read_text())
    rows=[];seen=set()
    for row in original:
        if row['path'].startswith(prefix+'lerobot/'):
            rows.append((repo/row['path'],row['path'].removeprefix(prefix),row))
    for row in supplement['files']:
        if row['path'].startswith('external/lerobot/lerobot/'):
            rows.append((repo/'portable/pi05/source-supplement'/row['path'],row['path'].removeprefix('external/lerobot/'),row))
    if not rows:raise ValueError('Original pinned LeRobot source inventory is missing')
    verified=[]
    for source,relative,row in rows:
        p=Path(relative)
        if p.is_absolute() or '..'in p.parts or relative in seen:raise ValueError('Invalid or overlapping LeRobot source inventory')
        raw=source.read_bytes()
        if len(raw)!=row['bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('Original LeRobot source differs: '+relative)
        seen.add(relative);verified.append((source,p,row))
    for source,relative,row in verified:
        target=output/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    receipt=dict(repository=supplement['repository'],revision=supplement['revision'],
        package_files=len(verified),files=[dict(path=str(relative),bytes=row['bytes'],sha256=row['sha256'])for _,relative,row in verified],
        original_bytes_preserved=True,foreign_site_packages_used=False)
    (output/'source-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return output,receipt
