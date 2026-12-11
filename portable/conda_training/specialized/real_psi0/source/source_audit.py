"""Verify this reviewed v3 export and record the exact input files."""
import hashlib
import json
from pathlib import Path
import av
import pyarrow.parquet as pq
from common import JOB_DIR, now, plan, sha256, write_json

def audit():
    config=plan()
    source=Path(config['source_dataset'])
    if source.resolve() != source or source != Path('/gaozt-test1/guoerxin/guobench/Dataset.v3/maching'):
        raise ValueError('Incorrect v3 release')
    tasks=config['groups']['real_robot']['tasks']
    if sorted(p.name for p in source.iterdir() if p.is_dir()) != sorted(tasks):
        raise ValueError('Release task inventory changed')
    manifest={}; counts={}
    for name in tasks:
        task=source/name
        checks=json.loads((task/'checksums.json').read_text())
        actual={p.relative_to(task).as_posix() for p in task.rglob('*') if p.is_file()}-{'checksums.json'}
        if actual!=set(checks):
            raise ValueError('Missing or unexpected files in '+name)
        for rel,digest in checks.items():
            p=task/rel
            if p.resolve()!=p or sha256(p)!=digest:
                raise ValueError('Source fingerprint differs: '+str(p))
            manifest[str(p)]=digest
        manifest[str(task/'checksums.json')]=sha256(task/'checksums.json')
        meta=json.loads((task/'meta/info.json').read_text())
        episodes=[json.loads(line) for line in (task/'meta/episodes.jsonl').read_text().splitlines() if line]
        cameras=[k for k,v in meta['features'].items() if v['dtype']=='video']
        if len(cameras)!=1 or meta['fps']!=30 or [e['episode_index'] for e in episodes]!=list(range(40)):raise ValueError(name)
        total=0
        for e in episodes:
            idx=e['episode_index'];fmt=dict(episode_chunk=idx//meta['chunks_size'],episode_index=idx,video_key=cameras[0])
            parquet=task/meta['data_path'].format(**fmt)
            video=task/meta['video_path'].format(**fmt)
            count=pq.ParquetFile(parquet).metadata.num_rows
            with av.open(str(video)) as c:
                s=c.streams.video[0]
                if count!=e['length'] or s.frames!=count or s.average_rate!=30 or (s.width,s.height)!=(640,480):
                    raise ValueError('Incomplete paired trajectory '+str(parquet))
            total+=count
        if total!=meta['total_frames']: raise ValueError(name)
        counts[name]={'episodes':len(episodes),'frames':total,'files_checked':len(checks),'fps':30}
    for nm in ('export_summary.json','source_review.json'):manifest[str(source/nm)]=sha256(source/nm)
    if sum(v['frames'] for v in counts.values())!=158911 or sum(v['files_checked'] for v in counts.values())!=624:raise ValueError('Unreviewed release')
    write_json(JOB_DIR/'dataset_sha256.json',manifest)
    write_json(JOB_DIR/'audit_report.json',dict(summary=dict(root=str(source),status='completed',errors=[],episodes=160,frames=158911,fps=30),tasks=counts,checked_at=now()))
if __name__=='__main__':audit()
