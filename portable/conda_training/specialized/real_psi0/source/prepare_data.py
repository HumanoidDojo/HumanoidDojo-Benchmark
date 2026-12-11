"""CPU-only Office V2 views. Original parquets/videos are never modified."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import threading
import uuid
from real_data import read_episode, camera_key, joint_names
from common import JOB_DIR, now, plan, read_json, sha256, write_json

HAND = [26,27,28,22,23,24,25,40,41,42,36,37,38,39]
PSI_STATE = [*range(22), *range(29,36), *HAND]
XR_STATE = [*range(22), *range(29,36), *range(22,29), *range(36,43)]
VECTORS = {'observation.state':43, 'action.wbc':43, 'observation.projected_gravity':3,
           'action.motion_token':64, 'teleop.left_hand_joints':7, 'teleop.right_hand_joints':7}
_THREAD_LOCKS = {}
_THREAD_LOCK_GUARD = threading.Lock()

@contextmanager
def shared_data_lock(path):
    path = Path(path)
    with _THREAD_LOCK_GUARD:
        lock = _THREAD_LOCKS.setdefault(str(path.resolve()), threading.Lock())
    with lock, path.open('a+') as stream:
        # GPFS flock was experimentally local-only; POSIX record locks are global.
        fcntl.lockf(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.lockf(stream.fileno(), fcntl.LOCK_UN)

def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def lines(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n' for row in rows))

def summarize(values):
    import numpy as np
    a = np.asarray(values, dtype=np.float64)
    if a.ndim == 1:
        a = a[:,None]
    if not len(a) or not np.isfinite(a).all():
        raise ValueError('Non-finite or empty training vectors')
    return dict(min=a.min(0).tolist(), max=a.max(0).tolist(), mean=a.mean(0).tolist(),
                std=a.std(0).tolist(), q01=np.quantile(a,.01,axis=0).tolist(),
                q99=np.quantile(a,.99,axis=0).tolist(), count=[len(a)])

def chunk_weights(length, horizon):
    import numpy as np
    if length < 1 or horizon < 1:
        raise ValueError('Empty episode or horizon')
    weights = np.minimum(np.arange(1,length+1,dtype=np.int64), horizon)
    weights[-1] += length*horizon-int(weights.sum())
    return weights

def weighted_summary(values, weights):
    """Exact quantiles of the repeated, end-clamped action chunks, without expansion."""
    import numpy as np
    a = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights,dtype=np.int64)
    if len(a)!=len(w) or (w<1).any() or not np.isfinite(a).all():
        raise ValueError('Invalid weighted vectors')
    total = int(w.sum()); mean = np.average(a,axis=0,weights=w)
    quantiles = []
    for q in (.01,.99):
        coordinate = (total-1)*q; lo=math.floor(coordinate); hi=math.ceil(coordinate)
        result=[]
        for column in a.T:
            order=np.argsort(column,kind='stable'); cumulative=np.cumsum(w[order])
            left=column[order[np.searchsorted(cumulative,lo,side='right')]]
            right=column[order[np.searchsorted(cumulative,hi,side='right')]]
            result.append(float(left+(right-left)*(coordinate-lo)))
        quantiles.append(result)
    return dict(mean=mean.tolist(),std=np.sqrt(np.average((a-mean)**2,axis=0,weights=w)).tolist(),
                q01=quantiles[0],q99=quantiles[1])

def converted_vectors(arrays):
    import numpy as np
    raw=arrays['observation.state']; motion=arrays['action.motion_token']
    teleop=np.concatenate([arrays['teleop.left_hand_joints'],arrays['teleop.right_hand_joints']],axis=1)
    return dict(psi_state=raw[:,PSI_STATE],
                psi_action=np.concatenate([motion,teleop],axis=1),
                xr_state=np.concatenate([raw[:,XR_STATE],arrays['observation.projected_gravity']],axis=1),
                native_action=np.concatenate([motion,teleop],axis=1))

def source_selection(group):
    config=plan(); expected=config['groups'][group]; base=Path(config['source_dataset'])
    sources=[]; names=None
    audit=read_json(config['audit_report'])['summary']
    if audit['status']!='completed' or audit['errors'] or Path(audit['root']).resolve()!=base.resolve():
        raise ValueError('Full source integrity audit must pass for the selected dataset')
    input_root=Path(expected.get('training_input_root',base))
    if input_root!=base:
        from prepare_psi0_30hz import build
        alignment=build()
        if alignment['status']!='passed' or alignment['aligned_frames']!=expected['frames']:
            raise ValueError('Paired camera and state/action rows have not passed alignment')
    for task in expected['tasks']:
        candidates=[p for p in [input_root/task] if (p/'meta/info.json').is_file()]
        if len(candidates)!=1:
            raise ValueError(f'Task root is not unique: {task}')
        root=candidates[0]; info=read_json(root/'meta/info.json')
        if info['fps']!=expected['fps'] or info['codebase_version']!='v2.1':
            raise ValueError('Unexpected source frequency or LeRobot version')
        current=joint_names(info)
        if len(current)!=43 or info['features']['action.wbc']['names']!=current:
            raise ValueError('State and WBC joint meaning differs')
        if names is not None and current!=names:
            raise ValueError('Joint names/order differ across tasks')
        names=current
        tasks=jsonl(root/'meta/tasks.jsonl'); episodes=jsonl(root/'meta/episodes.jsonl')
        if len(tasks)!=1 or len(episodes)!=info['total_episodes'] or sum(e['length'] for e in episodes)!=info['total_frames']:
            raise ValueError('Source task metadata differs')
        sources.append((task,root,info,tasks[0],episodes))
    if sum(len(x[4]) for x in sources)!=expected['episodes'] or sum(x[2]['total_frames'] for x in sources)!=expected['frames']:
        raise ValueError('Mixed task counts differ from the reviewed plan')
    # Explicit semantic assertions, so dimension equality cannot hide a joint permutation.
    if [names[i] for i in HAND[:3]]!=['left_hand_thumb_0_joint','left_hand_thumb_1_joint','left_hand_thumb_2_joint']:
        raise ValueError('Unexpected hand joint order')
    return sources

def modality():
    parts={'left_leg':(0,6),'right_leg':(6,12),'waist':(12,15),'left_arm':(15,22),
           'left_hand':(22,29),'right_arm':(29,36),'right_hand':(36,43)}
    return dict(state={**{k:dict(start=a,end=b,original_key='observation.state') for k,(a,b) in parts.items()},
                       'projected_gravity':dict(start=0,end=3,original_key='observation.projected_gravity')},
        action={'motion_token':dict(start=0,end=64,original_key='action.motion_token'),
                'left_hand_joints':dict(start=0,end=7,original_key='teleop.left_hand_joints'),
                'right_hand_joints':dict(start=0,end=7,original_key='teleop.right_hand_joints')},
        video={'ego_view':dict(original_key='observation.images.ego_view')},
        annotation={'human.task_description':dict(original_key='task_index')})

def validate_view(group, model='Psi0'):
    kind='native' if model=='XR1' else plan()['models'][model]['data_kind']; dest=JOB_DIR/'data'/kind/group
    validation=read_json(dest/'meta/validation.json'); manifest=read_json(dest/'meta/view_manifest.json')
    expected=plan()['groups'][group]
    if (validation['status'],validation['episodes'],validation['frames'],validation['tasks'])!=('PASS',expected['episodes'],expected['frames'],len(expected['tasks'])):
        raise ValueError('Prepared mixture differs')
    if validation['fps']!=expected['fps']:raise ValueError('Prepared input rate differs from its recipe')
    if manifest['source']!=plan()['source_dataset'] or manifest['tasks']!=expected['tasks']:
        raise ValueError('Wrong source dataset')
    for record in manifest['source_files']:
        stat=Path(record['path']).stat()
        if (stat.st_size,stat.st_mtime_ns)!=(record['bytes'],record['mtime_ns']):
            raise ValueError(f"Source changed: {record['path']}")
        if not os.access(record['path'],os.R_OK):
            raise PermissionError(f"Source is not readable by training uid {os.getuid()}: {record['path']}")
    for name,digest in manifest['files_sha256'].items():
        if sha256(dest/name)!=digest:
            raise ValueError(f'Derived file changed: {dest/name}')
    for p in dest.glob('videos/*/*/*.mp4'):
        if not p.is_file():
            raise FileNotFoundError(p)
        if not os.access(p,os.R_OK):
            raise PermissionError(f'Video is not readable by training uid {os.getuid()}: {p}')
    return validation

def prepare(group, model='Psi0'):
    """Build both model contracts once per group; shared videos consume no duplicate space."""
    if model in ('StarVLA','GR00T','FastWAM','OpenWAM'):
        import subprocess
        from common import clean_training_environment, verify_package, verify_sources
        prepare(group, model='XR1')
        spec = plan()['models'][model]
        marker = JOB_DIR/'data'/spec['data_kind']/group/'meta/model_validation.json'
        with shared_data_lock(JOB_DIR/'.locks'/f'adapter-{model}-{group}.lock'):
            if not marker.exists():
                verify_package()
                verify_sources()
                environment = clean_training_environment(os.environ)
                environment.update(PREFLIGHT_VERIFIED='yes', GLOBAL_BATCH_SIZE='128')
                subprocess.run(['bash',str(JOB_DIR/spec['entry_script']),group,'--prepare-data'],
                               env=environment,cwd=JOB_DIR,check=True)
            evidence = read_json(marker)
            if (evidence.get('model'),evidence.get('group'),evidence.get('status')) != (model,group,'passed'):
                raise ValueError(f'Invalid prepared adapter for {model}/{group}')
            return validate_view(group,model)
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    sources=source_selection(group); expected=plan()['groups'][group]
    lock=JOB_DIR/'.locks'/f'data-{group}.lock'; lock.parent.mkdir(parents=True,exist_ok=True)
    with shared_data_lock(lock):
        existing=[(JOB_DIR/'data'/kind/group).exists() for kind in ('native','psi0')]
        if any(existing):
            if not all(existing):
                raise ValueError('Incomplete prior preprocessing; inspect before replacing')
            validate_view(group,'Psi0'); validate_view(group,'XR1')
            return validate_view(group,model)
        stages={kind:JOB_DIR/'data'/kind/f'.{group}.building-{uuid.uuid4().hex}' for kind in ('native','psi0')}
        for stage in stages.values():
            (stage/'meta').mkdir(parents=True,exist_ok=False)
        try:
            buffers={key:[] for key in (*VECTORS,'psi_state','psi_action','xr_state','native_action')}
            episodes=[]; provenance=[]; task_rows=[]; signatures=[]
            episodestats={kind:[] for kind in stages}; offset=0; index=0
            for task_index,(task,root,info,taskrow,source_eps) in enumerate(sources):
                task_rows.append(dict(task_index=task_index,task=taskrow['task']))
                for metadata in sorted((root/'meta').glob('*.json*')):
                    s=metadata.stat();signatures.append(dict(path=str(metadata),bytes=s.st_size,mtime_ns=s.st_mtime_ns))
                for ep in source_eps:
                    old=ep['episode_index']; length=ep['length']
                    values=dict(episode_index=old,episode_chunk=old//info['chunks_size'],video_key=camera_key(info))
                    parquet=root/info['data_path'].format(**values); video=root/info['video_path'].format(**values)
                    for path in (parquet,video):
                        s=path.stat();signatures.append(dict(path=str(path),bytes=s.st_size,mtime_ns=s.st_mtime_ns))
                    table,arrays=read_episode(parquet,info,length,PSI_STATE,VECTORS)
                    if len(table)!=length: raise ValueError('Episode length changed')
                    np.testing.assert_array_equal(table['frame_index'].to_numpy(),np.arange(length))
                    np.testing.assert_array_equal(table['episode_index'].to_numpy(),np.full(length,old))
                    np.testing.assert_array_equal(table['task_index'].to_numpy(),np.full(length,taskrow['task_index']))
                    for name,width in VECTORS.items():
                        if arrays[name].shape!=(length,width) or not np.isfinite(arrays[name]).all(): raise ValueError(f'Bad vector: {parquet}:{name}')
                    derived=converted_vectors(arrays)
                    for name,a in {**arrays,**derived}.items(): buffers[name].append(a)
                    scalars=dict(timestamp=table['timestamp'].to_numpy().astype(np.float32),frame_index=np.arange(length,dtype=np.int64),
                                 episode_index=np.full(length,index,dtype=np.int64),task_index=np.full(length,task_index,dtype=np.int64),
                                 index=np.arange(offset,offset+length,dtype=np.int64))
                    for kind,stage in stages.items():
                        vectors=arrays if kind=='native' else dict(states=derived['psi_state'],action=derived['psi_action'])
                        columns={k:pa.array(a) for k,a in scalars.items()}
                        columns.update({k:pa.FixedSizeListArray.from_arrays(pa.array(a.ravel(),type=pa.float32()),a.shape[1]) for k,a in vectors.items()})
                        dest=stage/f'data/chunk-000/episode_{index:06d}.parquet';dest.parent.mkdir(parents=True,exist_ok=True)
                        pq.write_table(pa.table(columns),dest,compression='zstd')
                        camera='observation.images.ego_view' if kind=='native' else 'observation.images.egocentric'
                        dest=stage/f'videos/chunk-000/{camera}/episode_{index:06d}.mp4';dest.parent.mkdir(parents=True,exist_ok=True);dest.symlink_to(video)
                        # Episode metadata includes the actual vector statistics, with no source placeholders.
                        episodestats[kind].append(dict(episode_index=index,stats={k:summarize(a) for k,a in {**scalars,**vectors}.items()}))
                    episodes.append(dict(episode_index=index,tasks=[taskrow['task']],length=length,dataset_from_index=offset,dataset_to_index=offset+length))
                    provenance.append(dict(episode_index=index,task_id=task,source_episode_index=old,source_root=str(root),parquet=str(parquet),video=str(video)))
                    offset+=length;index+=1
                    if index%25==0: write_json(JOB_DIR/'build_state.json',dict(message=f'预处理 {group}: {index}/{expected["episodes"]} 条轨迹',updated_at=now()))
            merged={k:np.concatenate(v) for k,v in buffers.items()}
            for kind,stage in stages.items():
                firstinfo=sources[0][2]; features={k:copy.deepcopy(firstinfo['features'][k]) for k in (*VECTORS,'timestamp','frame_index','episode_index','index','task_index')}
                for name in VECTORS: features[name]['dtype']='float32'
                if kind=='psi0':
                    names=firstinfo['features']['observation.state']['names']
                    features={k:v for k,v in features.items() if k not in VECTORS}
                    features.update(states=dict(dtype='float32',shape=[43],names=[names[i] for i in PSI_STATE]),
                                    action=dict(dtype='float32',shape=[78],names=[f'motion_token_{i}' for i in range(64)]+[names[i] for i in HAND]))
                    stats=dict(states=summarize(merged['psi_state']),action=summarize(merged['psi_action']))
                    write_json(stage/'meta/stats_psi0.json',stats)
                else:
                    stats={k:summarize(merged[k]) for k in VECTORS}
                camera='observation.images.ego_view' if kind=='native' else 'observation.images.egocentric'
                features[camera]=copy.deepcopy(firstinfo['features']['observation.images.ego_view'])
                info=dict(codebase_version='v2.1',robot_type='g1_sonic',fps=firstinfo['fps'],total_episodes=index,total_frames=offset,total_tasks=len(task_rows),
                          total_videos=index,total_chunks=1,chunks_size=1000,splits={'train':f'0:{index}'},features=features,
                          data_path='data/chunk-000/episode_{episode_index:06d}.parquet',video_path='videos/chunk-000/{video_key}/episode_{episode_index:06d}.mp4',
                          rgb_available=True,training_ready=True)
                write_json(stage/'meta/info.json',info);write_json(stage/'meta/stats.json',stats);write_json(stage/'meta/modality.json',modality())
                for name,rows in [('tasks',task_rows),('episodes',episodes),('episodes_stats',episodestats[kind]),('episode_provenance',provenance)]:lines(stage/f'meta/{name}.jsonl',rows)
                validation=dict(status='PASS',episodes=index,frames=offset,tasks=len(task_rows),task_ids=expected['tasks'],fps=firstinfo['fps'],
                                source_unchanged=True,source=plan()['source_dataset'],sampling='uniform_over_frames',data_kind=kind,
                                psi0_action='motion_token64 + recorded teleop hands14; prepacked real episodes preserved exactly',native_action='motion_token64 + teleop hands14',
                                held_out_validation=False,prepared_at=now())
                write_json(stage/'meta/validation.json',validation)
                files={str(p.relative_to(stage)):sha256(p) for p in stage.rglob('*') if p.is_file() and not p.is_symlink()}
                write_json(stage/'meta/view_manifest.json',dict(source=plan()['source_dataset'],tasks=expected['tasks'],source_files=signatures,
                           files_sha256=files,video_policy='symlink to audited source'))
            for record in signatures:
                s=Path(record['path']).stat()
                if (s.st_size,s.st_mtime_ns)!=(record['bytes'],record['mtime_ns']):raise ValueError('Source changed during preprocessing')
            for kind,stage in stages.items():stage.rename(JOB_DIR/'data'/kind/group)
        except BaseException:
            for stage in stages.values():
                if stage.exists() and stage.name.startswith('.'+group+'.building-'):shutil.rmtree(stage)
            raise
    validate_view(group,'Psi0');validate_view(group,'XR1')
    return validate_view(group,model)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',choices=tuple(plan()['groups']))
    parser.add_argument('--model',choices=tuple(plan()['models']),default='Psi0')
    parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    result={}
    for group in ([args.group] if args.group else plan()['groups']):
        result[group]=(validate_view if args.check_only else prepare)(group,args.model)
        with shared_data_lock(JOB_DIR/'.locks/preprocessing-status.lock'):
            path=JOB_DIR/'data_preprocessing.json'
            previous=read_json(path) if path.exists() else {}
            active=plan()['groups'];groups={g:v for g,v in previous.get('groups',{}).items() if g in active}
            groups[group]=result[group]
            write_json(path,dict(status='completed' if set(groups)==set(active) else 'preparing',
                                groups=groups,source=plan()['source_dataset'],updated_at=now()))
        print(json.dumps({group:result[group]},ensure_ascii=False),flush=True)
