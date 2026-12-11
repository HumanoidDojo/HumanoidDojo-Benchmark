"""Exercise the production dataloader on its host-local input without an optimizer."""
import argparse
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',WANDB_MODE='offline',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from pathlib import Path
import numpy as np
from common import JOB_DIR,local_node,now,plan,read_json,sha256,write_json
from ram_inputs import stage

def read_jsonl(path):
    import json
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def validate(model):
    import torch
    from launch import preflight
    group='real_robot'
    p=plan()
    check=preflight(group,model,check_resources=model=='GR00T')
    receipt=stage(model,group)
    view=Path(receipt['local_view'])
    episodes=read_jsonl(view/'meta/episodes.jsonl');mapping=read_jsonl(view/'meta/episode_provenance.jsonl')
    expected=p['groups'][group]['tasks']
    if [r['task_id'] for r in mapping]!=[name for name in expected for _ in range(40)]:raise ValueError('Incorrect task order')
    if len(episodes)!=160 or len(mapping)!=160:raise ValueError('Incomplete mixed dataset')
    boundaries=[(40*i,40*i+39) for i in range(4)]
    results={}
    if model=='Psi0':
        from psi.data.lerobot.compat import LeRobotDataset
        import runpy
        import joint_runtime
        dataset=LeRobotDataset(group,root=view,delta_timestamps={'action':[i/30 for i in range(30)]},video_backend='pyav')
        assert len(dataset)==158911
        for task,(lo,hi) in zip(expected,boundaries):
            a,b=episodes[lo],episodes[hi];first=dataset[a['dataset_from_index']];last=dataset[b['dataset_to_index']-1]
            assert first['task']==a['tasks'][0] and last['task']==b['tasks'][0]
            assert first['states'].shape==last['states'].shape==(43,) and first['action'].shape==last['action'].shape==(30,78)
            assert first['observation.images.egocentric'].shape==(3,480,640) and torch.isfinite(first['action']).all() and torch.isfinite(last['states']).all()
            assert not first['action_is_pad'].any() and not last['action_is_pad'][0] and last['action_is_pad'][1:].all()
            results[task]=[lo,hi]
        joint_runtime.apply()
        runpy.run_path(str(JOB_DIR/'train_entry.py'),run_name='__mp_main__')
    else:
        import setuptools
        import distutils.ccompiler
        from gr00t.configs.base_config import get_default_config
        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
        from gr00t.data.dataset.factory import DatasetFactory
        from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
        tag='unitree_g1_sonic'
        cfg=get_default_config().load_dict({'data':{'datasets':[{'dataset_paths':[str(view)],'mix_ratio':1.,'embodiment_tag':tag}]}})
        cfg.data.episode_sampling_rate=1.;cfg.data.ds_weights_alpha=0.;cfg.data.override_pretraining_statistics=True
        pr=Gr00tN1d7Processor.from_pretrained(str(JOB_DIR/'assets/gr00t'/group/'initial_model'),modality_configs={tag:MODALITY_CONFIGS[tag]})
        mixture,_=DatasetFactory(cfg).build(pr);pr.eval();ds=mixture.datasets[0]
        for task,(lo,hi) in zip(expected,boundaries):
            samples=[]
            for i in (lo,hi):
                ep=ds.episode_loader[i];assert len(ep)==episodes[i]['length']
                samples.append(ds.get_datapoint(ep,0 if i==lo else max(0,len(ep)-40)))
            batch=pr.collator(samples)['inputs']
            assert tuple(batch['state'].shape)==(2,1,132) and tuple(batch['action'].shape)==(2,40,132)
            assert torch.isfinite(batch['state']).all() and torch.isfinite(batch['action']).all()
            results[task]=[lo,hi]
    assert not torch.cuda.is_initialized() and receipt['files']==160
    proof=dict(status='passed',checked_at=now(),source=p['source_dataset'],model=model,group=group,port=local_node()['ssh_port'],
        native_samples=results,frames=158911,episodes=160,fps=30,batch=check['models'][model]['global_batch'],steps=p['steps'],optimizer_updates=0,
        cache=receipt,package_sha256=sha256(JOB_DIR/'package_sha256.json'),cuda_initialized=False)
    write_json(JOB_DIR/'validation'/f'{model}_host.json',proof)
    print('NATIVE_INPUTS_PASSED',model,proof['port'],receipt['files'],proof['frames'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('model',choices=['Psi0','GR00T']);validate(parser.parse_args().model)
