"""Create an explicit H01 V4 pi0.5 derivative and exact all-train statistics."""
import json
from pathlib import Path
import shutil

from prepare import sha,write,snapshot

STATE_ORDER=['left_leg','right_leg','waist','left_arm','left_hand','right_arm','right_hand']
WIDTHS=[6,6,3,7,7,7,7]
ACTION_ORDER=['motion_token','left_hand_joints','right_hand_joints']
ACTION_COLUMNS=['action.motion_token','teleop.left_hand_joints','teleop.right_hand_joints']
HORIZON=16

def chunk_weights(length,horizon=HORIZON):
    import numpy as np
    if length<1 or horizon<1:raise ValueError('Positive episode length and horizon required')
    w=np.minimum(np.arange(1,length+1,dtype=np.int64),horizon)
    w[-1]+=length*horizon-int(w.sum())
    return w

def summary(values,weights=None):
    import numpy as np
    a=np.asarray(values,dtype=np.float64)
    if a.ndim!=2 or not len(a) or not np.isfinite(a).all():raise ValueError('Invalid vectors')
    if weights is None:weights=np.ones(len(a),dtype=np.int64)
    if len(weights)!=len(a) or np.any(weights<1):raise ValueError('Invalid weights')
    total=int(weights.sum());mean=np.average(a,axis=0,weights=weights)
    qs=[]
    for q in [.01,.99]:
        coordinate=(total-1)*q;lo=int(np.floor(coordinate));hi=int(np.ceil(coordinate));v=[]
        for column in a.T:
            order=np.argsort(column,kind='stable');cumulative=np.cumsum(weights[order])
            left=column[order[np.searchsorted(cumulative,lo,side='right')]];right=column[order[np.searchsorted(cumulative,hi,side='right')]]
            v.append(float(left+(right-left)*(coordinate-lo)))
        qs.append(v)
    return dict(mean=mean.tolist(),std=np.sqrt(np.average((a-mean)**2,axis=0,weights=weights)).tolist(),q01=qs[0],q99=qs[1])

def convert(data,output,binding):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    data=Path(data);output=Path(output)
    if snapshot(data)!=binding['files']:raise ValueError('V4 file identities differ')
    if binding.get('dataset_version')!='Dataset.v4' or binding.get('task_id')!='H01':raise ValueError('H01 V4 binding required')
    info=json.loads((data/'meta/info.json').read_text());modality=json.loads((data/'meta/modality.json').read_text())
    if (info['total_episodes'],info['total_frames'],info['fps'])!=(50,34322,50):raise ValueError('Unexpected fixed H01 dataset')
    names=info['features']['observation.state']['names'];order=[]
    for key,width in zip(STATE_ORDER,WIDTHS):
        spec=modality['state'][key]
        if spec['original_key']!='observation.state' or spec['end']-spec['start']!=width:raise ValueError('State field meaning differs')
        order.extend(range(spec['start'],spec['end']))
    if len(set(order))!=43 or any(names[i].startswith('gravity') for i in order):raise ValueError('Joint selection invalid')
    if [names[i] for i in order[22:29]]!=['left_hand_index_0_joint','left_hand_index_1_joint','left_hand_middle_0_joint','left_hand_middle_1_joint','left_hand_thumb_0_joint','left_hand_thumb_1_joint','left_hand_thumb_2_joint']:raise ValueError('Hand ordering differs')
    action_names=info['features']['action']['names'];slices=[]
    for key,width in zip(ACTION_ORDER,[64,7,7]):
        spec=modality['action'][key]
        if spec['original_key']!='action' or spec['end']-spec['start']!=width:raise ValueError('Action semantics differ')
        slices.append(slice(spec['start'],spec['end']))
    view=output/'datasets/H01';shutil.copytree(data,view)
    states=[];actions=[];weights=[];episodes=[]
    for file in sorted((view/'data').rglob('*.parquet')):
        table=pq.read_table(file);state=np.asarray(table['observation.state'].to_pylist(),dtype=np.float32);action=np.asarray(table['action'].to_pylist(),dtype=np.float32)
        if state.shape[1:]!=(46,) or action.shape[1:]!=(78,) or not np.isfinite(state).all() or not np.isfinite(action).all():raise ValueError('Invalid source vectors')
        state=state[:,order];states.append(state);actions.append(action);weights.append(chunk_weights(len(table)))
        table=table.set_column(table.schema.get_field_index('observation.state'),'observation.state',pa.array(state.tolist(),type=pa.list_(pa.float32(),43)))
        for column,s in zip(ACTION_COLUMNS,slices):table=table.append_column(column,pa.array(action[:,s].tolist(),type=pa.list_(pa.float32(),s.stop-s.start)))
        pq.write_table(table,file)
        episodes.append(dict(episode=int(table['episode_index'][0].as_py()),frames=len(table)))
    info['features']['observation.state'].update(shape=[43],names=[names[i] for i in order])
    for column,s in zip(ACTION_COLUMNS,slices):info['features'][column]=dict(dtype='float32',shape=[s.stop-s.start],names=action_names[s])
    write(view/'meta/info.json',info)
    for path in [view/'meta/stats.json',view/'meta/episodes_stats.jsonl']:
        records=[json.loads(x) for x in path.read_text().splitlines()] if path.suffix=='.jsonl' else [json.loads(path.read_text())]
        for record in records:
            stats=record.get('stats',record)
            for key,value in stats['observation.state'].items():
                if key!='count':stats['observation.state'][key]=np.asarray(value)[order].tolist()
            for column,s in zip(ACTION_COLUMNS,slices):stats[column]={key:value if key=='count' else np.asarray(value)[s].tolist() for key,value in stats['action'].items()}
        if path.suffix=='.jsonl':path.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in records))
        else:write(path,records[0])
    # Derived metadata must agree with the new column layout.
    offset=0;newstate={}
    for key,width in zip(STATE_ORDER,WIDTHS):newstate[key]=dict(start=offset,end=offset+width,original_key='observation.state');offset+=width
    modality['state']=newstate
    modality['action']={key:dict(start=0,end=width,original_key=column) for key,width,column in zip(ACTION_ORDER,[64,7,7],ACTION_COLUMNS)}
    write(view/'meta/modality.json',modality)
    state=np.concatenate(states);action=np.concatenate(actions);weight=np.concatenate(weights)
    stats=dict(state=summary(state),actions=summary(action,weight))
    assets=output/'assets/H01';assets.mkdir(parents=True);write(assets/'norm_stats.json',dict(norm_stats=stats))
    video_unchanged=all(sha(view/r['path'])==r['sha256'] for r in binding['files'] if r['path'].startswith('videos/'))
    if not video_unchanged or snapshot(data)!=binding['files']:raise ValueError('Source or video changed')
    report=dict(status='passed',dataset_version='Dataset.v4',revision=binding['revision'],task='H01',episodes=len(episodes),frames=len(state),fps=50,split='all_50_train',source_state_dim=46,state_dim=43,state_source_indices=order,state_names=info['features']['observation.state']['names'],action_dim=78,padded_model_dim=80,horizon=16,action_target_count=int(weight.sum()),statistics='all training frames, exact horizon-weighted action quantiles',normalization_sha256=sha(assets/'norm_stats.json'),video_files_unchanged=50,source_modified=False,episode_checks=episodes)
    write(output/'conversion.json',report)
    return view,assets,report
