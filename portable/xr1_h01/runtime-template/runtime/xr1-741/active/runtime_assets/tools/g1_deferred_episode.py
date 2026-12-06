"""Validate and transactionally publish one saved episode into its own dataset.

Unlike session rendering, this mode reads an immutable saved episode while its
producer and collector remain alive. The episode seal, state hashes, and exact
Parquet bindings replace the session-wide process/exit gate for this mode only.
``meta/episode_render/episode_N.json`` is the publication source of truth.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import time
import uuid


def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _atomic(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def publication_path(raw, episode):
    return Path(raw)/'meta/episode_render'/f'episode_{episode:06d}.json'


def _relative(info, episode, *, video_key=None):
    key='video_path' if video_key else 'data_path'
    default=('videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'
             if video_key else 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet')
    return info.get(key,default).format(episode_chunk=episode//int(info.get('chunks_size',1000)),
                                      episode_index=episode,video_key=video_key)


def _contained(raw, relative):
    result=(Path(raw)/relative).resolve()
    if not result.is_relative_to(Path(raw).resolve()):raise ValueError('Episode path escapes dataset')
    return result


def validate_saved_episode(raw_dataset, episode, *, verify_sources=True, path_map=None):
    import pyarrow.parquet as pq
    from g1_scene_recording import load_manifest,decode_scene_snapshot
    raw=Path(raw_dataset).resolve()
    if type(episode) is not int or episode<0:raise ValueError('Invalid episode index')
    info=_read(raw/'meta/info.json');meta=_read(raw/'meta/deferred_render.json')
    if meta.get('camera_mode')!='deferred':raise ValueError('Not a deferred scene recording')
    if episode>=int(info.get('total_episodes',0)):raise ValueError('Episode has not been saved')
    seal=meta.get('episodes',{}).get(str(episode),{})
    if seal.get('complete') is not True:raise ValueError('Episode scene-state seal is incomplete')
    count=int(seal.get('frame_count',0))
    if count<=0:raise ValueError('Cannot render an empty episode')
    discarded=episode in info.get('discarded_episode_indices',[])
    if 'discarded' in seal and bool(seal['discarded'])!=discarded:
        raise ValueError('Episode discarded flag disagrees with its original seal')
    link=_read(raw/'meta/scene_recording/source_link.json')
    manifest_sha=link['manifest_sha256']
    if manifest_sha!=meta.get('manifest_sha256'):raise ValueError('Episode manifest binding mismatch')
    source=raw/'meta/scene_recording/source.json'
    manifest=load_manifest(source,expected_sha256=manifest_sha,verify_files=verify_sources,path_map=path_map)
    cameras=list(manifest['camera_names'])
    features=meta.get('expected_video_features',{})
    if set(cameras)!={key.rsplit('.',1)[-1] for key in features}:
        raise ValueError('Saved episode camera configuration mismatch')
    episode_rows=[json.loads(line) for line in (raw/'meta/episodes.jsonl').read_text().splitlines() if line.strip()]
    selected=[row for row in episode_rows if int(row['episode_index'])==episode]
    if len(selected)!=1 or int(selected[0]['length'])!=count:raise ValueError('Episode metadata length mismatch')
    sidecar=raw/'scene_state'/f'episode_{episode:06d}.jsonl'
    sidecar_sha=_sha(sidecar)
    if sidecar_sha!=seal.get('sidecar_sha256'):raise ValueError('Sealed sidecar SHA256 mismatch')
    parquet=_contained(raw,_relative(info,episode));table=pq.read_table(parquet)
    if (table.num_rows!=count or int(seal.get('sidecar_rows',-1))!=count
            or int(seal.get('parquet_rows',-1))!=count):raise ValueError('Parquet/sidecar seal count mismatch')
    fps=float(info['fps'])
    if not math.isfinite(fps) or fps<=0:raise ValueError('Invalid recorded fps')
    indices=table['frame_index'].to_pylist();timestamps=table['timestamp'].to_pylist()
    if indices!=list(range(count)) or any(abs(float(t)-i/fps)>1e-4 for i,t in enumerate(timestamps)):
        raise ValueError('Noncontiguous episode frame indices/timestamps')
    from appearance_randomization import snapshot_profile
    previous=None;actual=0;chain=hashlib.sha256();appearance_profile=None
    with sidecar.open() as stream:
        for row_index,line in enumerate(stream):
            row=json.loads(line);snapshot=row['snapshot'];encoded=decode_scene_snapshot(snapshot)
            profile=snapshot_profile(manifest,snapshot)
            if appearance_profile is not None and profile!=appearance_profile:
                raise ValueError('Appearance changed inside a saved episode')
            appearance_profile=profile
            if row['frame_index']!=row_index or snapshot['manifest_sha256']!=manifest_sha:
                raise ValueError('Scene-state frame/manifest mismatch')
            expected=manifest.get('appearance_variants',{}).get(profile,manifest)
            dimensions=expected.get('model_dimensions',{})
            if 'nq' in dimensions and 'nv' in dimensions:
                nmeta,=struct.unpack('!I',encoded[:4])
                if len(encoded)-4-nmeta!=8*(dimensions['nq']+dimensions['nv']+expected.get('whiteboard_count',0)):
                    raise ValueError('Recorded generalized state dimensions mismatch')
            if previous and (snapshot['epoch']!=previous['epoch'] or snapshot['sequence']<previous['sequence']
                             or snapshot['sim_time']<previous['sim_time']):
                raise ValueError('Episode state epoch/order mismatch')
            for key,value in (('observation.scene.sequence',snapshot['sequence']),
                              ('observation.scene.sim_time_s',snapshot['sim_time']),
                              ('observation.scene.source_unix_s',snapshot['source_unix_s'])):
                item=table[key][row_index].as_py()
                if isinstance(item,list):item=item[0]
                if item!=value:raise ValueError('Parquet and scene state disagree: '+key)
            chain.update(bytes.fromhex(snapshot['state_sha256']));previous=snapshot;actual+=1
    if actual!=count:raise ValueError('Scene-state row count mismatch')
    if seal.get('appearance_profile',appearance_profile)!=appearance_profile:
        raise ValueError('Sealed appearance differs from saved scene states')
    return {'raw_dataset':str(raw),'episode_index':episode,'frame_count':count,'epoch':previous['epoch'],
            'appearance_profile':appearance_profile,
            'discarded':discarded,
            'fps':fps,'info':info,'metadata':meta,'manifest':manifest,'manifest_path':str(source),
            'manifest_sha256':manifest_sha,'raw_info_sha256':_sha(raw/'meta/info.json'),
            'sidecar_path':str(sidecar),'sidecar_sha256':sidecar_sha,
            'parquet_path':str(parquet),'parquet_sha256':_sha(parquet),
            'ordered_state_hashes_sha256':chain.hexdigest(),
            'videos':{name:_relative(info,episode,video_key='observation.images.'+name) for name in cameras}}


def build_episode_plan(raw_dataset, episode_index, staging, *, path_map=None):
    saved=validate_saved_episode(raw_dataset,episode_index,path_map=path_map)
    if path_map is not None:
        from g1_render_paths import load_path_map
        path_map=load_path_map(path_map)
    episode={key:saved[key] for key in ('episode_index','frame_count','epoch','sidecar_path','sidecar_sha256',
                                      'parquet_path','parquet_sha256','videos','ordered_state_hashes_sha256')}
    return {'schema_version':1,'episode_mode':True,'recording_scope':'sealed_episode',
            'raw_dataset':saved['raw_dataset'],'staging':str(Path(staging).resolve()),
            'manifest_path':saved['manifest_path'],'manifest_sha256':saved['manifest_sha256'],
            'manifest':saved['manifest'],'raw_info_sha256':saved['raw_info_sha256'],
            'path_map':str(path_map.path) if path_map is not None else None,
            'path_map_sha256':path_map.sha256 if path_map is not None else None,
            'fps':saved['fps'],'camera_names':saved['manifest']['camera_names'],
            'appearance_profile':saved['appearance_profile'],
            'episodes':[episode],'total_frames':saved['frame_count'],'created_unix_s':time.time()}


def existing_episode_publication(raw_dataset, episode, *, path_map=None, refresh_metadata=True):
    raw=Path(raw_dataset).resolve();path=publication_path(raw,episode)
    if not path.exists() or _read(path).get('status')!='complete':return None
    record=_read(path);saved=validate_saved_episode(raw,episode,path_map=path_map)
    for key in ('manifest_sha256','sidecar_sha256','parquet_sha256','frame_count','ordered_state_hashes_sha256'):
        if record.get(key)!=saved[key]:raise ValueError('Published episode evidence changed: '+key)
    for video in record['videos'].values():
        path=_contained(raw,video['relative_path'])
        if not path.is_file() or _sha(path)!=video['sha256']:raise ValueError('Published video changed or missing')
    if refresh_metadata:refresh_published_metadata(raw)
    return record


def refresh_published_metadata(raw_dataset, *, extra_publications=()):
    """Merge on-disk RGB descriptors only; never alter native in-memory schema.

    Native save/recorder-metadata hooks may call this after writing their raw
    metadata. Completed per-episode publication files survive those raw writes.
    """
    raw=Path(raw_dataset).resolve();info=_read(raw/'meta/info.json');meta=_read(raw/'meta/deferred_render.json')
    features=copy.deepcopy(meta.get('expected_video_features',{}))
    publications={}
    for path in (raw/'meta/episode_render').glob('episode_*.json'):
        value=_read(path)
        if value.get('status')=='complete':publications[int(value['episode_index'])]=value
    publications.update({int(p['episode_index']):p for p in extra_publications})
    valid={}
    for index,record in publications.items():
        seal=meta.get('episodes',{}).get(str(index),{})
        if (index>=int(info['total_episodes']) or record['manifest_sha256']!=meta['manifest_sha256']
                or seal.get('complete') is not True or record['frame_count']!=seal.get('frame_count')
                or record['sidecar_sha256']!=seal.get('sidecar_sha256')):
            raise ValueError('Published episode no longer matches its original seal')
        discarded=index in info.get('discarded_episode_indices',[])
        if (bool(record.get('discarded',False))!=discarded
                or ('discarded' in seal and bool(seal['discarded'])!=discarded)):
            raise ValueError('Published episode discarded flag changed')
        if set(record['videos'])!={key.rsplit('.',1)[-1] for key in features}:
            raise ValueError('Published RGB camera coverage mismatch')
        sidecar=raw/'scene_state'/f'episode_{index:06d}.jsonl'
        parquet=_contained(raw,_relative(info,index))
        if _sha(sidecar)!=record['sidecar_sha256'] or _sha(parquet)!=record['parquet_sha256']:
            raise ValueError('Published episode original state/Parquet changed')
        for camera,video in record['videos'].items():
            path=_contained(raw,video['relative_path'])
            if (not path.is_file() or path.stat().st_size!=video['size_bytes']
                    or _sha(path)!=video['sha256']):
                raise ValueError('Published RGB file is incomplete or missing')
            shape=features['observation.images.'+camera]['shape']
            if (video.get('frame_count')!=record['frame_count'] or video.get('height')!=shape[0]
                    or video.get('width')!=shape[1] or not math.isclose(float(video.get('fps',0)),float(info['fps']),abs_tol=1e-6)):
                raise ValueError('Published MP4 frame count/rate/dimensions mismatch')
            # The publisher already decoded/probed these exact hashed bytes.
            # Rehash on each refresh; avoid re-decoding all previous episodes.
            if video.get('verified_by')!='ffprobe_count_frames_and_sha256':
                probe=subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
                    '-show_entries','stream=nb_read_frames,width,height,avg_frame_rate','-of','json',str(path)],
                    check=True,capture_output=True,text=True,timeout=600)
                streams=json.loads(probe.stdout)['streams']
                if len(streams)!=1 or probe.stderr.strip():raise ValueError('Published MP4 failed integrity probe')
                stream=streams[0];numerator,denominator=map(float,stream['avg_frame_rate'].split('/'))
                if (int(stream['nb_read_frames'])!=record['frame_count'] or stream['height']!=shape[0]
                        or stream['width']!=shape[1] or not math.isclose(numerator/denominator,float(info['fps']),abs_tol=1e-6)):
                    raise ValueError('Published MP4 frame count/rate/dimensions mismatch')
        valid[index]=record
    for key in features:info['features'].pop(key,None)
    if valid:
        exemplar=next(iter(valid.values()))
        for key,feature in features.items():
            camera=key.rsplit('.',1)[-1];video=exemplar['videos'][camera]
            feature['info']={'video.height':video['height'],'video.width':video['width'],
                             'video.codec':video['codec'],'video.pix_fmt':'yuv420p','video.is_depth_map':False,
                             'video.fps':float(info['fps']),'video.channels':3,'has_audio':False}
        info['features'].update(features)
    ready=bool(info['total_episodes']) and set(valid)==set(range(int(info['total_episodes'])))
    info['total_videos']=sum(len(record['videos']) for record in valid.values())
    scope={'status':'complete' if ready else ('partial' if valid else 'pending'),
           'mode':'episode_in_place','rgb_available':ready,'rendered_episode_indices':sorted(valid),
           'capture_rgb_available':False,'publication_directory':'meta/episode_render'}
    info.setdefault('script_config',{})['offline_render']=scope
    modality=_read(raw/'meta/modality.json')
    modality['video']=copy.deepcopy(meta.get('expected_video_modality',{})) if valid else {}
    meta.update(rgb_available=ready,render_mode='episode_in_place',rendered_episode_indices=sorted(valid),
                pending_episode_indices=sorted(set(range(int(info['total_episodes'])))-set(valid)),
                rgb_status=scope['status'])
    if meta.get('sealed') is True and meta.get('status')!='failed' and not meta.get('errors'):
        meta['status']='complete' if ready else 'pending'
    _atomic(raw/'meta/info.json',info);_atomic(raw/'meta/modality.json',modality)
    _atomic(raw/'meta/deferred_render.json',meta)
    tactile_path=raw/'meta/tactile.json'
    if tactile_path.exists():
        tactile=_read(tactile_path);tactile.update(rgb_available=ready,no_images=not ready,
            capture_rgb_available=False,capture_camera_mode='deferred',render_mode='episode_in_place')
        _atomic(tactile_path,tactile)
    return scope


def publish_episode_rgb(raw_dataset, rendered_dir, episode, *, path_map=None):
    """Validate all files, then publish into root/videos; rollback on exceptions.

    The caller serializes native save and rendering with render_job_lock. A
    completion marker is written last; partial/crashed publications never get
    a ``complete`` marker. No original Parquet/state file is ever rewritten.
    """
    from g1_deferred_dataset import copy_verified_mp4
    raw=Path(raw_dataset).resolve();stage=Path(rendered_dir).resolve()
    saved=validate_saved_episode(raw,episode,path_map=path_map)
    previous=existing_episode_publication(raw,episode,path_map=path_map)
    if previous:return previous
    render=_read(stage/'render_report.json')
    if (render.get('status')!='complete' or render.get('physics_steps')!=0
            or render.get('raw_info_sha256')!=saved['raw_info_sha256']
            or render.get('manifest_sha256')!=saved['manifest_sha256']
            or float(render.get('fps',0))!=saved['fps'] or len(render.get('episodes',[]))!=1):
        raise ValueError('Rendered episode report does not match saved data')
    rendered=render['episodes'][0]
    for key in ('episode_index','frame_count','sidecar_sha256','parquet_sha256','ordered_state_hashes_sha256'):
        if rendered.get(key)!=saved[key]:raise ValueError('Rendered episode binding mismatch: '+key)
    if set(rendered['videos'])!=set(saved['videos']):raise ValueError('Rendered episode camera coverage mismatch')
    marker=publication_path(raw,episode)
    metadata_paths=[raw/'meta'/name for name in ('info.json','modality.json','deferred_render.json','tactile.json')]
    before={path:path.read_bytes() if path.exists() else None for path in metadata_paths}
    old_marker=marker.read_bytes() if marker.exists() else None
    prepared=[];installed=[];videos={}
    try:
        for camera,relative in saved['videos'].items():
            entry=rendered['videos'][camera];source=(stage/entry['path']).resolve()
            if not source.is_relative_to(stage):raise ValueError('Rendered video escapes staging')
            target=_contained(raw,relative)
            if target.exists():raise FileExistsError(f'Episode video already exists: {target}')
            temporary=target.with_name(target.stem+'.publishing-'+uuid.uuid4().hex+'.mp4')
            shape=saved['metadata']['expected_video_features']['observation.images.'+camera]['shape']
            verified=copy_verified_mp4(source,temporary,frame_count=saved['frame_count'],fps=saved['fps'],
                                       width=int(shape[1]),height=int(shape[0]))
            prepared.append(temporary)
            if entry.get('sha256')!=verified['sha256']:raise ValueError('Rendered video SHA256 mismatch')
            videos[camera]={**verified,'relative_path':relative,'size_bytes':temporary.stat().st_size,
                            'verified_by':'ffprobe_count_frames_and_sha256','verified_unix_s':time.time()}
        # Recheck immutable rows immediately before any final output appears.
        if _sha(saved['parquet_path'])!=saved['parquet_sha256'] or _sha(saved['sidecar_path'])!=saved['sidecar_sha256']:
            raise ValueError('Saved episode changed during video preparation')
        complete={key:saved[key] for key in ('episode_index','frame_count','manifest_sha256','sidecar_sha256',
                  'parquet_sha256','ordered_state_hashes_sha256')}
        complete.update(schema_version=1,status='complete',render_mode='episode_in_place',fps=saved['fps'],
                        discarded=saved['discarded'],
                        raw_dataset=str(raw),videos=videos,render_report_sha256=_sha(stage/'render_report.json'),
                        completed_unix_s=time.time(),physics_steps=render.get('physics_steps'),
                        source_report=str(stage/'render_report.json'))
        complete['implementation_sha256']={
            name:_sha(Path(__file__).with_name(name))
            for name in ('g1_deferred_episode.py','render_g1_deferred_dataset.py')}
        _atomic(marker,{**complete,'status':'publishing'})
        for temporary,camera in zip(prepared,saved['videos']):
            target=_contained(raw,saved['videos'][camera])
            os.link(temporary,target)  # Atomic exclusive install, never overwrite.
            installed.append(target);temporary.unlink()
        refresh_published_metadata(raw,extra_publications=[complete])
        _atomic(marker,complete)
        return complete
    except BaseException:
        for path in installed:
            try:path.unlink()
            except OSError:pass
        for path,data in before.items():
            if data is not None:
                temporary=path.with_name(path.name+'.rollback-'+uuid.uuid4().hex)
                temporary.write_bytes(data);temporary.replace(path)
        if old_marker is not None:marker.write_bytes(old_marker)
        elif marker.exists():marker.unlink()
        raise
    finally:
        for path in prepared:
            try:path.unlink()
            except OSError:pass
