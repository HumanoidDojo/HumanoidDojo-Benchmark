"""Office V2 adapters for the already installed GR00T and StarVLA runtimes."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys

from common import BASE,JOB_DIR,now,plan,read_json,sha256,write_json


def clone_view(model,group):
    spec=plan()['models'][model];target=JOB_DIR/'data'/spec['data_kind']/group
    if target.exists():return target
    source=JOB_DIR/'data/native'/group
    (target/'meta').mkdir(parents=True)
    for path in (source/'meta').iterdir():
        if path.is_file():shutil.copy2(path,target/'meta'/path.name)
    shutil.copytree(source/'data',target/'data')
    cache=JOB_DIR/'runtime_cache/video_intra_v1/state.json'
    originals={row['path']:row['original'] for row in read_json(cache)['links']} if cache.exists() else {}
    for path in source.glob('videos/**/*.mp4'):
        out=target/path.relative_to(source);out.parent.mkdir(parents=True,exist_ok=True)
        out.symlink_to(originals.get(str(path),str(path.resolve())))
    return target


def seal_view(model,group,report):
    spec=plan()['models'][model];view=JOB_DIR/'data'/spec['data_kind']/group
    base=read_json(JOB_DIR/'data/native'/group/'meta/view_manifest.json')
    validation=read_json(view/'meta/validation.json');validation.update(data_kind=spec['data_kind'],native_model=model)
    write_json(view/'meta/validation.json',validation);write_json(view/'meta/model_validation.json',dict(status='passed',model=model,group=group,checked_at=now(),**report))
    base['files_sha256']={str(p.relative_to(view)):sha256(p) for folder in ('meta','data') for p in (view/folder).rglob('*') if p.is_file() and p.name!='view_manifest.json' and '.cache' not in p.parts}
    base['data_kind']=spec['data_kind'];write_json(view/'meta/view_manifest.json',base)


def prepare_groot(group):
    import numpy as np
    from gr00t.configs.base_config import get_default_config
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.dataset.factory import DatasetFactory
    from gr00t.data.stats import generate_stats
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    view=clone_view('GR00T',group);tag='unitree_g1_sonic';root=Path(plan()['models']['GR00T']['pretrained'])
    generate_stats(view)
    config=get_default_config().load_dict({'data':{'datasets':[{'dataset_paths':[str(view)],'mix_ratio':1.,'embodiment_tag':tag}]}})
    config.data.episode_sampling_rate=1.;config.data.ds_weights_alpha=0.;config.data.override_pretraining_statistics=True
    processor=Gr00tN1d7Processor.from_pretrained(str(root),modality_configs={tag:MODALITY_CONFIGS[tag]})
    processor.clip_outliers=False;processor.state_action_processor.clip_outliers=False
    mixture,_=DatasetFactory(config).build(processor);processor.eval();dataset=mixture.datasets[0]
    episode=dataset.episode_loader[0]
    features=[dataset.get_datapoint(episode,i) for i in (0,max(0,len(episode)-40))]
    batch=processor.collator(features)
    assert tuple(batch['inputs']['state'].shape)==(2,1,132)
    assert tuple(batch['inputs']['action'].shape)==(2,40,132)
    import pyarrow.parquet as pq
    maximum=0.
    for parquet in sorted((view/'data').glob('*/*.parquet')):
        table=pq.read_table(parquet,columns=['action.motion_token','teleop.left_hand_joints','teleop.right_hand_joints'])
        actions={key:np.asarray(table[column].to_pylist(),dtype=np.float32) for key,column in zip(('motion_token','left_hand_joints','right_hand_joints'),table.column_names)}
        restored=processor.state_action_processor.unapply_action(processor.state_action_processor.apply_action(actions,tag),tag)
        for key in actions:
            np.testing.assert_allclose(restored[key],actions[key],atol=5e-7,rtol=1e-6)
            maximum=max(maximum,float(np.abs(restored[key]-actions[key]).max()))
    initial=JOB_DIR/'assets/gr00t'/group/'initial_model';initial.mkdir(parents=True,exist_ok=True)
    for path in root.iterdir():
        if path.is_file() and (path.suffix=='.safetensors' or path.name in ('config.json','model.safetensors.index.json')):
            target=initial/path.name
            if not target.exists():target.symlink_to(path)
    processor.save_pretrained(initial)
    seal_view('GR00T',group,dict(state_shape=list(batch['inputs']['state'].shape),action_shape=list(batch['inputs']['action'].shape),clip_outliers=False,max_action_roundtrip_error=maximum,initial_model=str(initial),asset_sha256={x.name:sha256(x) for x in initial.glob('*.json') if not x.is_symlink()}))
    print(json.dumps(dict(model='GR00T',group=group,status='prepared',training_started=False)),flush=True)


from cache_task_paths import data_home

def star_config(group,output,seed):
    from omegaconf import OmegaConf
    cfg=OmegaConf.load(BASE/'models/starvla/configs/H01_H08_80k.yaml')
    cfg.run_root_dir=str(Path(output).parent);cfg.run_id=Path(output).name;cfg.seed=seed;cfg.is_debug=False
    cfg.framework.qwenvl.base_vlm=str((BASE/'models/starvla/pretrained').resolve())
    cfg.datasets.vla_data.data_root_dir=str(data_home(JOB_DIR/'data/starvla'));cfg.datasets.vla_data.data_mix='apartment_v3_'+group
    cfg.datasets.vla_data.per_device_batch_size=16
    from runtime_settings import training_steps
    cfg.trainer.max_train_steps=training_steps();cfg.trainer.num_warmup_steps=2000;cfg.trainer.save_interval=40000
    cfg.trainer.is_resume=False;cfg.trainer.pretrained_checkpoint=None;cfg.trainer.resume_step=None;cfg.trainer.gradient_accumulation_steps=1
    cfg.trainer.freeze_modules='';cfg.trainer.save_format='pt';cfg.trainer.logging_frequency=10
    if 'continuation' in cfg:del cfg.continuation
    return cfg


def star_mixture(group):
    from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
    DATASET_NAMED_MIXTURES['apartment_v3_'+group]=[(group,1.,'unitree_g1_sonic')]


def prepare_star(group):
    from omegaconf import OmegaConf
    import numpy as np
    clone_view('StarVLA',group);star_mixture(group)
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset
    config=star_config(group,Path(plan()['models']['StarVLA']['output_root'])/group/'cpu_validation_only',plan()['seed'])
    dataset=get_vla_dataset(config.datasets.vla_data,seed=plan()['seed'])
    samples=[dataset[i] for i in (0,min(1,len(dataset)-1))]
    def shapes(value):
        if isinstance(value,dict):return {k:shapes(v) for k,v in value.items()}
        if hasattr(value,'shape'):return list(value.shape)
        if isinstance(value,(tuple,list)):return [shapes(x) for x in value[:2]]
        return type(value).__name__
    stats=JOB_DIR/'assets/starvla'/group;stats.mkdir(parents=True,exist_ok=True)
    dataset.save_dataset_statistics(stats/'dataset_statistics.json')
    OmegaConf.save(config,stats/'config.yaml')
    seal_view('StarVLA',group,dict(samples=shapes(samples),dataset_length=len(dataset),statistics=str(stats/'dataset_statistics.json'),statistics_sha256=sha256(stats/'dataset_statistics.json')))
    print(json.dumps(dict(model='StarVLA',group=group,status='prepared',training_started=False)),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['GR00T','StarVLA'],required=True);parser.add_argument('--group');args=parser.parse_args()
    for group in [args.group] if args.group else plan()['groups']:
        (prepare_groot if args.model=='GR00T' else prepare_star)(group)

if __name__=='__main__':main()
