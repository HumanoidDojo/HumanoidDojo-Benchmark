"""Added Real XR1 recipe using the original XR1 model/loss/optimizer/save code."""
import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import textwrap


def seed_bound_train(module):
    original=textwrap.dedent(inspect.getsource(module.train));tree=ast.parse(original);count=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='set_seed':
            if len(node.args)!=1 or not isinstance(node.args[0],ast.Constant) or node.args[0].value!=42:
                raise ValueError('Frozen XR1 seed call differs')
            node.args[0]=ast.Subscript(value=ast.Name(id='config',ctx=ast.Load()),slice=ast.Constant('seed'),ctx=ast.Load());count+=1
    if count!=1:raise ValueError('Expected exactly one frozen XR1 startup seed call')
    namespace={}
    exec(compile(ast.fix_missing_locations(tree),str(Path(module.__file__)),'exec'),module.__dict__,namespace)
    module.train=namespace['train']
    return dict(original_train_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
                changed_startup_seed='42 -> explicitly recorded config[seed]',changes=1,
                loss_optimizer_scheduler_checkpoint_bodies_changed=False)


def bootstrap(root,weights,tokenizer,horizon):
    os.environ['REAL_XR1_FROZEN']=str(root)
    sys.path[:0]=[str(Path(__file__).resolve().parent),str(root/'source'),str(root)]
    import h01_data
    if h01_data.STATE_DIM!=43 or h01_data.ACTION_DIM!=78:raise ValueError('Added Real reader was not selected')
    spec=importlib.util.spec_from_file_location('added_real_xr1_original_training',root/'h01_training.py')
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    original.ROOT=root;original.PRETRAINED=weights;original.TOKENIZER=tokenizer
    original_build=original.build_policy
    def build(checkpoint=weights,load_weights=True):
        model,report=original_build(checkpoint,load_weights=load_weights)
        model.config.n_action_steps=horizon;model.config.action_chunk_size=horizon
        model.stage2_model.config.n_action_steps=horizon;model.stage2_model.config.action_chunk_size=horizon
        report.update(added_real_support=True,no_same_state43_recipe_baseline=True,
                      action_horizon=horizon,weight_initialization='Original strict pretrained matching and zero-expanded projections')
        return model,report
    original.build_policy=build
    binding=seed_bound_train(original)
    return original,h01_data,binding


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--frozen',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--mode',choices=['cpu','train'],required=True)
    a=p.parse_args();cfg=json.loads(a.config.read_text())
    original,data,binding=bootstrap(a.frozen,a.weights,a.tokenizer,30)
    if cfg['steps']!=40000 or cfg['seed']!=292285 or cfg['effective_batch_size']!=128:
        raise ValueError('Added Real XR1 recipe must retain its explicit40000/seed292285/batch128 configuration')
    if a.mode=='train':
        original.train(cfg)
        return
    import torch
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU validation must hide all GPUs')
    origins={}
    prefix=Path(sys.prefix).resolve()
    for name in ('torch','pyarrow','transformers','safetensors','accelerate','torchcodec'):
        module=__import__(name);path=Path(module.__file__).resolve()
        if not path.is_relative_to(prefix) or '/.venv' in str(path):
            raise ValueError('Critical dependency is outside the selected XR1 Conda: '+name+' '+str(path))
        origins[name]=str(path)
    torch.set_num_threads(2)
    ds=data.H01Dataset(tuple(row['dataset_path'] for row in cfg['data']['datasets']),horizon=30)
    if len(ds.episodes)!=200:raise ValueError('Added official Real recipe selects four tasks of50episodes')
    metadata=ds.metadata();cfg['data']=metadata;cfg['preserve_normalization']=True
    original.write_json(a.config,cfg)
    model,weights=original.build_policy(a.weights,load_weights=False)
    if model.config.max_state_dim!=43 or model.config.max_action_dim!=78 or model.config.n_action_steps!=30:
        raise ValueError('Original XR1 network did not accept Real43/action78/horizon30')
    checks=[];offset=0
    for source in ds.sources:
        end=offset+source['frames'];first,last=ds[offset],ds[end-1]
        for sample in (first,last):
            assert sample['observation.state'].shape==(43,) and sample['action'].shape==(30,78)
            assert sample[data.IMAGE_KEY].shape==(3,480,640)
            assert all(torch.isfinite(sample[key]).all() for key in ('observation.state','action',data.IMAGE_KEY))
            tokens=model.language_tokenizer(sample['task']+'\n',return_tensors='pt')['input_ids']
            assert tokens.max()<model.stage2_model.paligemma_with_expert.paligemma.config.text_config.vocab_size
        assert not first['action_is_pad'].any() and not last['action_is_pad'][0] and last['action_is_pad'][1:].all()
        checks.append(dict(dataset_path=source['dataset_path'],frames=source['frames'],first_last_validated=True,
            first_state_sha256=hashlib.sha256(first['observation.state'].numpy().tobytes()).hexdigest(),
            first_action_sha256=hashlib.sha256(first['action'].numpy().tobytes()).hexdigest()))
        offset=end
    serialized=a.config.parent/'cpu-model-configuration';model.config.save_pretrained(serialized)
    saved=json.loads((serialized/'config.json').read_text())
    assert saved['max_state_dim']==43 and saved['max_action_dim']==78 and saved['n_action_steps']==30
    assert not torch.cuda.is_initialized()
    report=dict(passed=True,added_support=True,same_state43_recipe_baseline=False,original_native_v4_real46_baseline_exists=True,metadata=metadata,
        weights=weights,startup_binding=binding,cases=checks,model_architecture_constructed_on_meta=True,
        critical_dependency_origins=origins,critical_dependencies_in_selected_conda=True,
        pretrained_weights_loaded=False,neural_forward=False,optimizer_updates=0,cuda_initialized=False,
        config_serialization_passed=True,checkpoint_layout=dict(
            expected='train/checkpoint-40000/pretrained_model/model.safetensors',
            full_optimizer_rng_state_retained=True,weights_written=False,actual_save_reload_validated=False),
        source_evidence=['runtime/suites/real/GR00T-WholeBodyControl/psi_rtc_sonic_client.py:body_q+virtual hands',
                         'benchmark/sources/models/Psi0/scripts/data/raw_sonic_to_psi_lerobot.py:pack_psi_state thumb-first hand layout'],
        hardware_connected=False,scoring=False)
    original.write_json(a.config.parent/'cpu-validation.json',report)
    print(json.dumps(dict(passed=True,state_dim=43,action_dim=78,horizon=30,frames=len(ds),pretrained_weights_loaded=False)))


if __name__=='__main__':main()
