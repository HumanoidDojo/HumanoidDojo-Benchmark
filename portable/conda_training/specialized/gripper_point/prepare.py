"""Added point-recipe configuration and original per-field statistics algorithms."""
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from contracts import TASKS,read,sources,sha


def prepare(root,fps,output,template,model,resources):
    datasets,contract,frames=sources(root,fps);buffers={'observation.state':[],'action':[]};contacts=[]
    names=None
    for task,dataset in zip(TASKS,datasets):
        info=read(dataset/'meta/info.json');current=info['features']['observation.state']['names']
        if names is None:names=current
        if names!=current:raise ValueError('Native joint order differs between selected tasks')
        maximum=None;offset=0
        for line in (dataset/'meta/episodes.jsonl').read_text().splitlines():
            episode=json.loads(line);ep=episode['episode_index'];path=dataset/info['data_path'].format(episode_index=ep,episode_chunk=ep//info['chunks_size'])
            table=pq.read_table(path,columns=['observation.state','action','observation.tactile.tacmap','frame_index','timestamp'])
            if len(table)!=episode['length']:raise ValueError('Episode rows differ from metadata')
            np.testing.assert_array_equal(np.asarray(table['frame_index']),np.arange(len(table)))
            np.testing.assert_allclose(np.asarray(table['timestamp']),np.arange(len(table))/fps,atol=1e-5,rtol=0)
            for key,width in [('observation.state',46),('action',78)]:
                values=np.asarray(table[key].to_pylist(),dtype=np.float64)
                if values.shape!=(len(table),width) or not np.isfinite(values).all():raise ValueError('Invalid native state46/action78')
                buffers[key].append(values)
            touch=np.asarray(table['observation.tactile.tacmap'].to_pylist(),dtype=np.float32)
            if touch.shape!=(len(table),66) or not np.isfinite(touch).all() or (touch<0).any() or (touch>1).any():raise ValueError('Invalid actual point66 column')
            valid=np.asarray(read(contract)['valid_mask'],dtype=bool).reshape(66)
            if (touch[:,~valid]!=0).any():raise ValueError('Unavailable taxels contain invented depths')
            sums=touch.sum(1);at=int(sums.argmax());value=float(sums[at])
            if maximum is None or value>maximum['depth_sum']:
                maximum=dict(task=task,episode=ep,frame=at,index=offset+at,depth_sum=value,nonzero=int(np.count_nonzero(touch[at])))
            offset+=len(table)
        if maximum is None or maximum['depth_sum']<=0:raise ValueError('No actual recorded contact was found for '+task)
        contacts.append(maximum)
    result={}
    for key,parts in buffers.items():
        x=np.concatenate(parts)
        result[key]={name:value.tolist() for name,value in dict(min=x.min(0),max=x.max(0),mean=x.mean(0),
            std=np.maximum(x.std(0),1e-6),q01=np.quantile(x,.01,axis=0),q99=np.quantile(x,.99,axis=0),count=np.array([len(x)])).items()}
    stats=output/'stats.json';stats.write_text(json.dumps(result,indent=2)+'\n')
    cfg=read(template)
    if model=='XR1':
        cfg.update(name='xr1_added_point66_50hz',datasets=list(map(str,datasets)),stats=str(stats),tactile_contract=str(contract),
            state_dim=46,action_dim=78,expected_frames=frames,output_dir=str(output/'train'))
    else:
        # The original Main/Real Psi0 state contract is body29 followed by
        # thumb-first virtual7 for each hand. Select by explicit source names.
        body=names[:29];hand=('thumb_0','thumb_1','thumb_2','index_0','index_1','middle_0','middle_1')
        wanted=body+[f'{side}_hand_{joint}_joint' for side in ('left','right') for joint in hand]
        if len(names)!=46 or len(set(names))!=46 or names[-3:]!=['gravity_x','gravity_y','gravity_z']:raise ValueError('Unexpected original Dex3 state46 names')
        indices=[names.index(name) for name in wanted]
        keys=[f'observation.state[{index}:{index+1}]' for index in indices]
        cfg['exp']='psi0_added_point66_30hz';cfg['train']['output_dir']=str(output/'train');cfg['log']['report_to']=None
        cfg['data'].update(root_dir=str(root),train_repo_ids=[f'{task}/30hz' for task in TASKS],val_repo_ids=[f'{task}/30hz' for task in TASKS])
        repack=cfg['data']['transform']['repack'];repack.update(state_keys=['observation.state'],source_state_indices=indices,pad_state_dim=45,pad_action_dim=80,action_chunk_size=30,tactile_contract_path=str(contract))
        field=cfg['data']['transform']['field'];field.update(stat_path=str(stats),stat_state_keys=keys,pad_state_dim=45,pad_action_dim=80)
        cfg['model'].update(odim=45,action_dim=80,action_chunk_size=30,action_exec_horizon=30,
            model_name_or_path=str(resources['weights']),pretrained_action_header_path=str(resources['weights']),
            pooled_text_encoder_path=str(resources['clip']),pooled_cache_path=str(output/'clip.pt'),tactile_encoder_type='added_dex3_point66')
    cfg['added_recipe_provenance']=dict(original_complete_gripper_baseline=False,
        original_components=['native model/loss/optimizer/scheduler/save','zero-initialized post-DiT8token fusion'],
        added_components=['point66 taxel-ID MLP and four queries per hand','four-task Dex3 data reader/repack'],
        real_tactile_values=66,resampling=False,new_split=False)
    # Pydantic LaunchConfig rejects unknown outer keys; keep provenance in its
    # separate reviewable receipt for Psi0, retaining the native config schema.
    provenance=cfg.pop('added_recipe_provenance') if model=='Psi0' else cfg['added_recipe_provenance']
    (output/'native-config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    report=dict(passed=True,model=model,fps=fps,episodes=sum(read(p/'meta/info.json')['total_episodes']for p in datasets),frames=frames,datasets=list(map(str,datasets)),
        contract=str(contract),contract_sha256=sha(contract),contact_samples=contacts,provenance=provenance,
        state_dim=46 if model=='XR1' else 43,padded_state_dim=46 if model=='XR1' else 45,
        physical_action_dim=78,padded_action_dim=78 if model=='XR1' else 80,horizon=30)
    (output/'data-preparation.json').write_text(json.dumps(report,indent=2)+'\n')
    return cfg,report
