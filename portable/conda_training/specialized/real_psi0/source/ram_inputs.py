"""Stage a complete model view on the assigned host; every copied file is verified."""
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from common import JOB_DIR,local_node,now,plan,read_json,sha256,write_json

def stage(model, group):
    config=plan();spec=config['models'][model];source=JOB_DIR/'data'/spec['data_kind']/group
    manifest=read_json(source/'meta/view_manifest.json');proof=read_json(JOB_DIR/'dataset_sha256.json')
    root=Path('/dev/shm')/('guobench-realrobot-'+str(os.getuid()))
    root.mkdir(mode=0o700,exist_ok=True)
    if root.is_symlink() or root.stat().st_uid!=os.getuid():raise ValueError('Unexpected cache owner')
    identity=sha256(source/'meta/view_manifest.json');parent=root/identity;parent.mkdir(exist_ok=True)
    target=parent/group
    expected=dict(manifest['files_sha256']);expected['meta/view_manifest.json']=identity
    for p in sorted((source/'videos').rglob('*.mp4')):
        real=p.resolve(strict=True)
        if not real.is_relative_to(Path(config['source_dataset'])):raise ValueError(str(real))
        expected[str(p.relative_to(source))]=proof[str(real)]
    videos=[k for k in expected if k.startswith('videos/')]
    if len(videos)!=160:raise ValueError('Incomplete camera inventory')
    with (parent/'stage.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not target.is_dir():
            required=sum((source/k).stat().st_size for k in expected)
            if shutil.disk_usage(root).free<required+2*1024**3:raise OSError('Insufficient local RAM for input')
            with tempfile.TemporaryDirectory(dir=parent,prefix='.stage-') as tmp:
                built=Path(tmp)/group;built.mkdir()
                for rel,digest in expected.items():
                    out=built/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/rel,out)
                    if sha256(out)!=digest:raise ValueError('Cache copy differs: '+rel)
                built.rename(target)
        else:
            for rel,digest in expected.items():
                if sha256(target/rel)!=digest:raise ValueError('Cached file changed: '+rel)
    return dict(model=model,group=group,port=local_node()['ssh_port'],source=config['source_dataset'],prepared_view=str(source),mode='verified_ram',
                local_view=str(target),files=len(videos),verified_files=len(expected),frames=158911,fps=30,view_manifest_sha256=identity,checked_at=now())

def prepare_training(model,group,output):
    result=stage(model,group);link=Path(output)/'cache_assessment';parent=Path(result['local_view']).parent
    if link.is_symlink():
        if link.resolve()!=parent:raise ValueError('Unexpected existing training input')
    else:link.symlink_to(parent,target_is_directory=True)
    result['view']=str(link/group);write_json(Path(output)/'cache_input.json',result)
    return result
