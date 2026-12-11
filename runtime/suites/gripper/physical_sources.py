"""Materialize only exact original gripper physical-observer dependencies."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));from runtime import REPO,sha,read


def prepare(output):
    output=Path(output).absolute()
    if output.exists() or output.is_symlink():raise ValueError('Use a new physical-observer source directory')
    manifest_path=REPO/'extensions/scoring/vendor/gripper/physical/provenance.json'
    manifest=read(manifest_path)
    pins=read(REPO/'extensions/scoring/vendor/gripper/scorer-pins.json')
    rows={row['path']:row for row in manifest['files']}
    if len(rows)!=len(manifest['files']) or not rows:raise ValueError('Empty/duplicate original physical source inventory')
    for relative,expected in pins.items():
        if relative in rows and rows[relative]['sha256']!=expected:raise ValueError('Physical observer protocol pin differs')
    if rows.get('robocasa-tools/g1_scoring_observer.py',{}).get('sha256')!=pins['robocasa-tools/g1_scoring_observer.py']:raise ValueError('Original gripper physical observer is missing')
    for row in rows.values():
        name=Path(row['path']);source=(REPO/row['repository_source']).resolve(strict=True)
        if name.is_absolute() or '..' in name.parts or not source.is_relative_to(REPO):raise ValueError('Unsafe original observer source path')
        if source.stat().st_size!=row['bytes'] or sha(source)!=row['sha256']:raise ValueError('Original physical source identity mismatch: '+row['path'])
    for row in rows.values():
        target=output/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((REPO/row['repository_source']).read_bytes())
    return output,dict(provenance_sha256=sha(manifest_path),source_manifest_sha256=manifest['source_manifest_sha256'],
                       files=len(rows),observer_sha256=pins['robocasa-tools/g1_scoring_observer.py'])
