"""Compare old Real GR metadata through its original default normalizer on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def child(run, prepared):
    import importlib.util
    import inspect
    import numpy as np
    plan=json.loads((run/'launch-plan.json').read_text())
    job=Path(plan['job']);sys.path.insert(0,str(job/'groot'))
    module_spec=importlib.util.spec_from_file_location('original_real_normalization',job/'groot/train.py')
    entry=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(entry)
    specification=json.loads((run/'specification.json').read_text())
    config=entry.build_config(specification,prepared.parent/'normalization-config-unused-output')
    from gr00t.data.state_action.state_action_processor import StateActionProcessor
    from inputs import Frames
    reference=Path(specification['view'])
    modalities=json.loads((prepared/'meta/modality.json').read_text())
    configs=config.data.modality_configs
    assert config.model.use_percentiles is True
    assert configs['new_embodiment']['state'].mean_std_embedding_keys is None
    assert configs['new_embodiment']['action'].mean_std_embedding_keys is None
    def nested(path):
        raw=json.loads((path/'meta/stats.json').read_text());out={}
        for group,field in [('state','observation.state'),('action','action')]:
            out[group]={key:{stat:raw[field][stat][bounds['start']:bounds['end']]
                        for stat in ('min','max','mean','std','q01','q99')}
                        for key,bounds in modalities[group].items()}
        return {'new_embodiment':out}
    checks=[];frames=Frames(prepared)
    for clipping in (False,True):
        kwargs=dict(use_percentiles=config.model.use_percentiles,clip_outliers=clipping,
                    apply_sincos_state_encoding=config.model.apply_sincos_state_encoding,
                    use_relative_action=config.model.use_relative_action)
        a=StateActionProcessor(configs,nested(reference),**kwargs)
        b=StateActionProcessor(configs,nested(prepared),**kwargs)
        count=0;maximum=0
        for i,record in enumerate(frames.episodes):
            state=frames.array(i,'state');action=frames.array(i,'action')
            sv={k:state[:,v['start']:v['end']] for k,v in modalities['state'].items()}
            av={k:action[:,v['start']:v['end']] for k,v in modalities['action'].items()}
            outputs=[(a.apply_state(sv,'new_embodiment'),b.apply_state(sv,'new_embodiment')),
                     (a.apply_action(av,'new_embodiment'),b.apply_action(av,'new_embodiment'))]
            for x,y in outputs:
                for key in x:
                    if not np.array_equal(x[key],y[key]):raise ValueError('Original normalized values differ: '+key)
                    maximum=max(maximum,float(abs(x[key]-y[key]).max()))
            count+=record['length']
        checks.append(dict(clip_outliers=clipping,frames=count,episodes=len(frames.episodes),
                           normalized_state_action_exact=True,max_abs=maximum))
    assert count==158911
    import torch
    assert not torch.cuda.is_initialized()
    normalizer=Path(inspect.getfile(StateActionProcessor))
    return dict(schema='humanoiddojo-old-gr-real-default-normalization-v1',passed=True,
        original_build_config_used=True,use_percentiles=config.model.use_percentiles,
        mean_std_embedding_keys=None,checks=checks,live_metadata_byte_comparison_passed=False,
        metadata_stats_rewritten=False,model_constructed=False,neural_forward=False,optimizer_updates=0,
        cuda_initialized=False,original_train_source=entry.__file__,normalizer_source=str(normalizer),
        normalizer_sha256=hashlib.sha256(normalizer.read_bytes()).hexdigest(),
        scope='All rows through the original default state/action normalization; no model forward, pixel or long-training conclusion.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-directory',type=Path,required=True)
    p.add_argument('--prepared-data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--child',action='store_true')
    a=p.parse_args()
    if a.output.exists():raise ValueError('Use a fresh report file')
    if a.child:
        report=child(a.run_directory,a.prepared_data)
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(passed=True,report=str(a.output))))
    else:
        plan=json.loads((a.run_directory/'launch-plan.json').read_text())
        if plan['model']!='GR00T' or plan['job_key']!='real_groot_job':raise ValueError('Select the original160-episode Real GR run')
        env=json.loads((a.run_directory/'environment.json').read_text());env['CUDA_VISIBLE_DEVICES']=''
        subprocess.run([plan['python'],'-B',str(Path(__file__).resolve()),*sys.argv[1:],'--child'],env=env,check=True)
