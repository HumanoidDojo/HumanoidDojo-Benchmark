"""Explicit complete-episode views for bounded software acceptance.

No video is resampled. Numerical observations/actions remain unchanged; only
episode/global indexing and aggregate metadata describe the selected episodes.
The same immutable view must be supplied to both source versions.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def lines(path):return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def select(records,count):
    if type(count)is not int or not 1<=count<=len(records):raise ValueError('Select a positive count no larger than the source episode count')
    groups={}
    for i,row in enumerate(records):groups.setdefault(row.get('task_index',0),[]).append(i)
    selected=[];position=0
    while len(selected)<count:
        for group in groups.values():
            if position<len(group):selected.append(group[position])
            if len(selected)==count:break
        position+=1
    return [records[i] for i in sorted(selected)]


def output_directory(source,output):
    source=Path(source).resolve(strict=True);output=Path(output).resolve()
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):raise ValueError('Use a new output disjoint from its source')
    output.mkdir(parents=True)
    return source,output


def update_info(info,episodes):
    result=copy.deepcopy(info);result.update(total_episodes=len(episodes),total_frames=sum(row['length']for row in episodes),
        total_videos=len(episodes)*sum(row.get('dtype')=='video' for row in info['features'].values()),
        total_chunks=1,splits={'train':'0:'+str(len(episodes))})
    return result


def raw(source,output,count):
    source,output=output_directory(source,output);info=read(source/'meta/info.json');all_episodes=lines(source/'meta/episodes.jsonl')
    if len(all_episodes)!=info['total_episodes']:raise ValueError('Source episode inventory differs')
    # Raw single-task views keep original numeric episode IDs and all frames.
    chosen=all_episodes[:count]
    if len(chosen)!=count or [r['episode_index']for r in chosen]!=list(range(count)):raise ValueError('Raw smoke view requires original initial contiguous episode IDs')
    (output/'meta').mkdir()
    for path in (source/'meta').iterdir():
        if path.is_file() and path.name not in ('info.json','episodes.jsonl','episodes_stats.jsonl'):shutil.copyfile(path,output/'meta'/path.name)
    records=[]
    for row in chosen:
        index=row['episode_index'];chunk=index//info['chunks_size'];paths=[info['data_path'].format(episode_index=index,episode_chunk=chunk)]
        paths += [info['video_path'].format(episode_index=index,episode_chunk=chunk,video_key=key) for key,feature in info['features'].items() if feature.get('dtype')=='video']
        for relative in paths:
            p=Path(relative)
            if p.is_absolute()or'..'in p.parts:raise ValueError('Source paths must remain within the dataset')
            original=source/p;target=output/p;target.parent.mkdir(parents=True,exist_ok=True)
            if original.suffix=='.mp4':target.symlink_to(original)
            else:shutil.copyfile(original,target)
            records.append(dict(path=p.as_posix(),bytes=original.stat().st_size,sha256=sha(original),unchanged=True))
    write(output/'meta/info.json',update_info(info,chosen))
    (output/'meta/episodes.jsonl').write_text(''.join(json.dumps(row)+'\n'for row in chosen))
    stats=source/'meta/episodes_stats.jsonl'
    if stats.exists():(output/'meta/episodes_stats.jsonl').write_text(''.join(json.dumps(row)+'\n'for row in lines(stats)if row['episode_index']<count))
    receipt=dict(schema='humanoiddojo-complete-episode-smoke-view-v1',kind='raw',source=str(source),output=str(output),
        source_episodes=info['total_episodes'],episodes=count,frames=sum(r['length']for r in chosen),fps=info['fps'],
        selected_source_episode_ids=[r['episode_index']for r in chosen],files=records,resampling=False,frames_removed_inside_episodes=False,
        aggregate_stats='Original metadata preserved; each native training/conversion path retains its original statistics handling',formal_dataset=False,source_modified=False)
    write(output/'smoke-selection.json',receipt);return receipt


def collection(source,output,fps,tasks):
    """Ten complete episodes total across four existing task repositories."""
    if fps not in (30,50) or len(tasks)!=4 or len(set(tasks))!=4:
        raise ValueError('Select four explicit task IDs and their existing30/50Hz data')
    source,output=output_directory(source,output);counts=[3,3,2,2];rows=[]
    for task,count in zip(tasks,counts):
        if Path(task).name!=task or task in ('.','..'):raise ValueError('Invalid task ID')
        row=raw(source/task/f'{fps}hz',output/task/f'{fps}hz',count)
        rows.append(dict(task=task,episodes=count,frames=row['frames'],receipt_sha256=sha(output/task/f'{fps}hz/smoke-selection.json')))
    receipt=dict(schema='humanoiddojo-complete-episode-smoke-view-v1',kind='collection',source=str(source),output=str(output),
        episodes=10,fps=fps,tasks=rows,frames=sum(r['frames']for r in rows),resampling=False,
        frames_removed_inside_episodes=False,formal_dataset=False,source_modified=False)
    write(output/'smoke-selection.json',receipt);return receipt


def collection_contract(root,fps,tasks):
    """Keep full-data defaults; admit an explicitly identified ten-episode view."""
    root=Path(root);path=root/'smoke-selection.json'
    if not path.is_file():return None
    row=read(path)
    if (row.get('schema'),row.get('kind'),row.get('episodes'),row.get('fps'),row.get('formal_dataset'))!=(
        'humanoiddojo-complete-episode-smoke-view-v1','collection',10,fps,False):
        raise ValueError('Explicit complete ten-episode collection receipt required')
    if [r['task']for r in row['tasks']]!=list(tasks) or [r['episodes']for r in row['tasks']]!=[3,3,2,2]:
        raise ValueError('Ten episodes must cover the original four tasks in their original order')
    for item in row['tasks']:
        data=root/item['task']/f'{fps}hz';selected=read(data/'smoke-selection.json');info=read(data/'meta/info.json')
        if (sha(data/'smoke-selection.json')!=item['receipt_sha256'] or
            (selected.get('kind'),selected.get('episodes'),selected.get('fps'),selected.get('formal_dataset'))!=('raw',item['episodes'],fps,False) or
            info['total_episodes']!=item['episodes'] or info['total_frames']!=item['frames'] or selected.get('frames_removed_inside_episodes')is not False):
            raise ValueError('Raw complete-episode selection identity differs')
        for entry in selected['files']:
            relative=Path(entry['path'])
            if relative.is_absolute() or '..'in relative.parts:raise ValueError('Invalid selected data path')
            actual=data/relative
            if actual.stat().st_size!=entry['bytes'] or sha(actual)!=entry['sha256']:
                raise ValueError('Original complete-episode file bytes differ: '+str(actual))
    return row


def prepared(source,output,count):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    source,output=output_directory(source,output);info=read(source/'meta/info.json');records=read(source/'episodes.json')
    chosen=select(records,count);(output/'meta').mkdir()
    for name in ('tasks.jsonl','modality.json','tactile_contract.json'):
        p=source/'meta'/name
        if p.is_file():shutil.copyfile(p,output/'meta'/name)
    converted=[];episode_stats=[];states=[];actions=[];offset=0;identities=[]
    source_stats={row['episode_index']:row for row in lines(source/'meta/episodes_stats.jsonl')}
    for index,old in enumerate(chosen):
        row=dict(old,episode_index=index,start=offset,end=offset+old['length'],source_prepared_episode_index=old['episode_index'])
        arraydir=Path(old['array_directory']);state=np.load(arraydir/'state.npy',mmap_mode='r');action=np.load(arraydir/'action.npy',mmap_mode='r')
        if len(state)!=old['length']or len(action)!=old['length']:raise ValueError('Complete source episode length differs')
        states.append(np.asarray(state));actions.append(np.asarray(action))
        oldpath=source/info['data_path'].format(episode_index=old['episode_index'],episode_chunk=old['episode_index']//info['chunks_size'])
        table=pq.read_table(oldpath)
        if len(table)!=old['length']:raise ValueError('Prepared parquet episode length differs')
        for key,value in [('episode_index',np.full(len(table),index,np.int64)),('index',np.arange(offset,offset+len(table),dtype=np.int64))]:
            at=table.column_names.index(key);table=table.set_column(at,table.schema.field(at),pa.array(value))
        target=output/info['data_path'].format(episode_index=index,episode_chunk=index//info['chunks_size']);target.parent.mkdir(parents=True,exist_ok=True);pq.write_table(table,target,compression='zstd')
        # These are original complete arrays/video files, with original frames.
        row['array_directory']=str(arraydir.resolve());row['video']=str(Path(old['video']).resolve())
        link=output/info['video_path'].format(episode_index=index,episode_chunk=index//info['chunks_size'],video_key='observation.images.ego_view');link.parent.mkdir(parents=True,exist_ok=True);link.symlink_to(row['video'])
        converted.append(row);stats=copy.deepcopy(source_stats[old['episode_index']]);stats['episode_index']=index
        for key,values in [('episode_index',np.full((len(table),1),index)),('index',np.arange(offset,offset+len(table)).reshape(-1,1))]:
            stats['stats'][key]=statistics(values,quantiles=False)
        episode_stats.append(stats)
        identities.append(dict(source_prepared_episode_index=old['episode_index'],source_episode=old['source_episode'],task_index=old['task_index'],frames=old['length'],
            state_sha256=sha(arraydir/'state.npy'),action_sha256=sha(arraydir/'action.npy'),video_sha256=sha(Path(old['video'])),
            original_tactile_sha256=sha(arraydir/'tactile.npy')if(arraydir/'tactile.npy').exists()else None))
        offset+=old['length']
    merged={'observation.state':statistics(np.concatenate(states)),'action':statistics(np.concatenate(actions))}
    write(output/'meta/stats.json',merged);write(output/'meta/info.json',update_info(info,converted));write(output/'episodes.json',converted)
    (output/'meta/episodes.jsonl').write_text(''.join(json.dumps({k:r[k]for k in ('episode_index','length','tasks')})+'\n'for r in converted))
    (output/'meta/episodes_stats.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in episode_stats))
    # Same original native Xiaomi offset statistics, evaluated on the selection.
    means=[];stds=[]
    for shift in range(30):
        values=np.concatenate([a[shift:]for a in actions if len(a)>shift]).astype(np.float64)
        means.append(values.mean(0).tolist());stds.append(values.std(0).tolist())
    write(output/'xiaomi_stats.json',dict(mean=means,std=stds,q01=merged['observation.state']['q01'],q99=merged['observation.state']['q99'],episodes=count,frames=offset,horizon=30))
    original=read(source/'prepared.json');groups={}
    for row in converted:
        group=groups.setdefault(row['source_dataset'],dict(source=row['source_dataset'],episodes=0,frames=0))
        group['episodes']+=1;group['frames']+=row['length']
    write(output/'prepared.json',dict(original,episodes=count,frames=offset,sources=list(groups.values()),smoke_view=True,formal_dataset=False,passed=True))
    receipt=dict(schema='humanoiddojo-complete-episode-smoke-view-v1',kind='prepared',source=str(source),output=str(output),source_episodes=len(records),episodes=count,frames=offset,fps=info['fps'],
        selection='Round-robin source task coverage, then original episode order',selected=identities,numerical_arrays_and_video_bytes_unchanged=True,resampling=False,
        frames_removed_inside_episodes=False,task_indices_renumbered=False,index_columns_rebased=True,stats='Original float64 population/quantile and Xiaomi per-offset formulas on selected complete episodes',source_modified=False,formal_dataset=False)
    write(output/'smoke-selection.json',receipt);return receipt


def statistics(values,quantiles=True):
    # Exact formula used by the retained native-v4 prepare_data.statistics.
    import numpy as np
    x=np.asarray(values,dtype=np.float64)
    result={'min':x.min(0).tolist(),'max':x.max(0).tolist(),'mean':x.mean(0).tolist(),'std':x.std(0).tolist(),'count':[len(x)]}
    if quantiles:result.update(q01=np.quantile(x,.01,axis=0).tolist(),q99=np.quantile(x,.99,axis=0).tolist())
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--kind',choices=['raw','prepared','collection'],required=True)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--episodes',type=int,default=10)
    parser.add_argument('--fps',type=int,choices=[30,50]);parser.add_argument('--tasks',nargs=4)
    args=parser.parse_args()
    if args.kind=='collection':
        if args.episodes!=10 or not args.fps or not args.tasks:parser.error('Collection requires --episodes10, --fps and four --tasks')
        result=collection(args.source,args.output,args.fps,args.tasks)
    else:result=(raw if args.kind=='raw'else prepared)(args.source,args.output,args.episodes)
    print(json.dumps({k:result[k]for k in ('kind','episodes','frames','fps','output')}))
