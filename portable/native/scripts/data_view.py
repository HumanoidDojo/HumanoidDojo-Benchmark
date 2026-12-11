"""Convert V4 packed vectors to the legacy 43-joint SONIC model view."""
import hashlib,json,shutil
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
ORDER=['left_leg','right_leg','waist','left_arm','left_hand','right_arm','right_hand']
WIDTHS=[6,6,3,7,7,7,7]
def create(source,target):
 source=Path(source);target=Path(target);target.mkdir();shutil.copytree(source/'meta',target/'meta');(target/'videos').symlink_to(source/'videos')
 info=json.loads((target/'meta/info.json').read_text());mod=json.loads((target/'meta/modality.json').read_text());order=[];new={};offset=0
 for key,width in zip(ORDER,WIDTHS):
  s=mod['state'][key];assert s['end']-s['start']==width and s['original_key']=='observation.state'
  order.extend(range(s['start'],s['end']));new[key]=dict(start=offset,end=offset+width,original_key='observation.state');offset+=width
 assert len(set(order))==43 and type(info['total_episodes']) is int and info['total_episodes']>0
 names=info['features']['observation.state']['names'];assert not any(names[i].startswith('gravity') for i in order)
 info['features']['observation.state'].update(shape=[43],names=[names[i] for i in order]);mod['state']=new;proof=[];rows=[]
 action_columns=[('motion_token','action.motion_token'),('left_hand_joints','teleop.left_hand_joints'),('right_hand_joints','teleop.right_hand_joints')]
 for p in sorted((source/'data').rglob('*.parquet')):
  tab=pq.read_table(p);state=np.asarray(tab['observation.state'].to_pylist(),dtype=np.float32);assert state.shape[1]==46
  tab=tab.set_column(tab.schema.get_field_index('observation.state'),'observation.state',pa.array(state[:,order].tolist(),type=pa.list_(pa.float32(),43)))
  for key,col in action_columns:
   spec=mod['action'][key];a=np.asarray(tab[spec['original_key']].to_pylist(),dtype=np.float32)[:,spec['start']:spec['end']];width=spec['end']-spec['start']
   if col not in tab.column_names:tab=tab.append_column(col,pa.array(a.tolist(),type=pa.list_(pa.float32(),width)))
   info['features'][col]=dict(dtype='float32',shape=[width],names=[f'{key}_{i}' for i in range(width)])
  out=target/p.relative_to(source);out.parent.mkdir(parents=True,exist_ok=True);pq.write_table(tab,out)
  stats={}
  for key,f in info['features'].items():
   if f['dtype'] in ['video','image','string'] or key not in tab.column_names:continue
   x=np.asarray(tab[key].to_pylist(),dtype=np.float64).reshape(len(tab),-1);assert np.isfinite(x).all()
   stats[key]={k:v.tolist() for k,v in dict(min=x.min(0),max=x.max(0),mean=x.mean(0),std=x.std(0),count=np.array([len(tab)])).items()}
  rows.append(dict(episode_index=int(p.stem.split('_')[-1]),stats=stats));proof.append(dict(path=str(p.relative_to(source)),frames=len(tab),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),output_sha256=hashlib.sha256(out.read_bytes()).hexdigest()))
 (target/'meta/info.json').write_text(json.dumps(info));(target/'meta/modality.json').write_text(json.dumps(mod));(target/'meta/episodes_stats.jsonl').write_text('\n'.join(map(json.dumps,rows))+'\n')
 # Old aggregate state statistics have incompatible ordering. Native converters recompute on this view.
 for n in ['stats.json','stats.npz']:
  p=target/'meta'/n
  if p.exists():p.rename(p.with_name('source-'+n))
 (target.parent/'conversion.json').write_text(json.dumps(dict(dataset='Dataset.v4',task='H01',episodes=len(proof),frames=sum(p['frames'] for p in proof),fps=info['fps'],state_source_indices=order,state_order=ORDER,state_dim=43,action_dim=78,original_modified=False,files=proof),indent=2)+'\n')
 return target
