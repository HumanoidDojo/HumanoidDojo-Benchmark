"""Copy inference assets from the completed run, without re-encoding data."""
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(output,model,checkpoint,*,suite,variant,actual_step):
    output=Path(output);checkpoint=Path(checkpoint)
    config=json.loads((output/'native-config.json').read_text())
    target=config['steps'] if model=='XR1' else config['train']['max_training_steps']
    if target!=40000 or type(actual_step) is not int or not 0<actual_step<=target:
        raise ValueError('Native actual step and configured40000 target are required')
    expected=f'checkpoint-{actual_step}' if model=='XR1' else f'ckpt_{actual_step}'
    if checkpoint.name!=expected:raise ValueError('Checkpoint directory does not name its actual completed update')
    for name in ('integrity.json','progress.json'):
        path=checkpoint/name
        if path.is_file():
            receipt=json.loads(path.read_text());recorded=receipt.get('step',receipt.get('global_step'))
            if recorded is not None and recorded!=actual_step:raise ValueError('Native saved-step receipt differs')
    copied={}
    def copy(source,name):
        source=Path(source);destination=checkpoint/name
        if destination.exists():
            if sha(destination)!=sha(source):raise ValueError('Existing native checkpoint asset differs: '+name)
        else:shutil.copyfile(source,destination)
        copied[name]=sha(destination)
    copy(output/'native-config.json','native-config.json')
    if model=='Psi0':
        for name in ('stats.json','run_config.json'):
            if (checkpoint/name).is_file():copied[name]=sha(checkpoint/name)
            else:
                source=(output/'train/run_config.json') if name=='run_config.json' and (output/'train/run_config.json').is_file() else output/('native-config.json' if name=='run_config.json' else name)
                copy(source,name)
        cache=Path(config['model']['pooled_cache_path'])
        copy(cache,'clip.pt')
        data=config['data'];sources=[Path(data['root_dir'])/repo for repo in data['train_repo_ids']]
        tactile=config['model']['use_tactile'];horizon=config['model']['action_chunk_size']
        state=config['model']['odim'];action=config['model']['action_dim']
        contract=data['transform']['repack'].get('tactile_contract_path')
    else:
        # XR's native saver writes its own {state,action} normalization from
        # H01Dataset.metadata(). The preparation inventory has different keys
        # and additional statistics; retain the native inference asset bytes.
        native_stats=checkpoint/'stats.json'
        if not native_stats.is_file():raise ValueError('Original XR saver did not write its native normalization')
        statistics=json.loads(native_stats.read_text())
        if not {'state','action'}<=set(statistics):raise ValueError('Native XR normalization contract differs')
        copied['stats.json']=sha(native_stats)
        sources=list(map(Path,config['datasets']));tactile=config['use_tactile'];horizon=config['horizon']
        state=config.get('state_dim',72);action=config.get('action_dim',104);contract=config.get('tactile_contract')
    if tactile:copy(contract,'tactile_contract.json')
    aliases={'S01':'ODEN','S02':'S02','S03':'S03','S04':'COFFEE'} if variant=='fivefinger' else {}
    tasks={};metadata=[];input_info=None
    for source in sources:
        info_path=source/'meta/info.json';info=json.loads(info_path.read_text())
        names=info['features']['observation.state'].get('names')
        if input_info is None:
            input_info=info;copy(info_path,'input-info.json')
        elif names!=input_info['features']['observation.state'].get('names'):
            raise ValueError('Selected native input joint names/order differ')
        path=source/'meta/tasks.jsonl';rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows)!=1 or not isinstance(rows[0].get('task'),str):raise ValueError('One explicit unchanged prompt per selected source is required')
        task=source.parent.name;alias=aliases.get(task,task)
        if alias in tasks:raise ValueError('Duplicate selected training task')
        tasks[alias]=dict(prompt=rows[0]['task'],public_task=task)
        metadata.append(dict(public_task=task,bytes=path.stat().st_size,sha256=sha(path)))
    if len(tasks)!=4:raise ValueError('Four saved task prompts are required')
    prompts=checkpoint/'training-prompts.json'
    prompts.write_text(json.dumps(dict(tasks=tasks,source_metadata=metadata,
        cache_reencoded=False,scene_or_reset_configuration=False),indent=2)+'\n')
    copied[prompts.name]=sha(prompts)
    profile=dict(schema='humanoiddojo-selftrained-native-assets-v1',model=model,suite=suite,
        variant=variant,actual_completed_updates=actual_step,configured_target_updates=40000,
        state_dim=state,model_action_dim=action,physical_action_dim=78 if variant=='gripper' else 104,
        horizon=horizon,tactile=tactile,tactile_encoder='added_point66' if variant=='gripper' else 'original_wuji',
        state_order='Original input-info observation.state names; no runtime DDS reorder is implicit',
        inference_assets=copied,weights_modified=False,cache_reencoded=False,
        original_saver_used=True,evaluation_reload_validated=False)
    (checkpoint/'native-profile.json').write_text(json.dumps(profile,indent=2)+'\n')
    return profile
