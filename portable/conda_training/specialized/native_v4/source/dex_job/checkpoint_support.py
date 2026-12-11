"""Completed-checkpoint manifests; partial writes never become resume targets."""
from pathlib import Path
from common import sha
import hashlib
import json
import os
import uuid


def publish_checkpoint(directory, step, spec):
    directory = Path(directory)
    files = {}
    for p in sorted(directory.rglob('*')):
        if p.is_file() and p.name not in ['complete.json']:
            with p.open('rb') as f:
                digest = sha(p)
            files[str(p.relative_to(directory))] = {'bytes': p.stat().st_size, 'sha256': digest}
    assert files, 'Checkpoint contains no state'
    value = dict(passed=True,step=int(step),world_size=8,global_batch=spec['batch'],
                 model=spec['model'],group=spec['group'],source_root=spec['source_root'],files=files)
    temporary = directory / ('.complete-'+uuid.uuid4().hex)
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    os.replace(temporary,directory/'complete.json')
    from archive_support import archive_checkpoint
    archive_checkpoint(directory,step)
    if spec['model']=='FastWAM':
        weight=directory.parent.parent/'weights'/(directory.name+'.pt')
        if weight.exists():archive_checkpoint(weight,step,'weights')
    print('CHECKPOINT_COMPLETE',step,str(directory),flush=True)
    return value


def validate_checkpoint(directory):
    directory = Path(directory)
    meta = json.loads((directory/'complete.json').read_text())
    assert meta['passed']
    for name, entry in meta['files'].items():
        p = directory/name
        assert p.resolve().is_relative_to(directory.resolve())
        with p.open('rb') as f:
            assert sha(p)==entry['sha256'],name
        assert p.stat().st_size==entry['bytes']
    return meta
