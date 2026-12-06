"""Container-only pi0.5 native conversion, short training, save and reload."""
import argparse
import dataclasses
import functools
import importlib.metadata
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare import prepare,sha,snapshot,write
from data import convert

def isolation(mode):
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:raise RuntimeError('Python -I -B required')
    mounts={x.split()[4]:x.split()[5].split(',') for x in Path('/proc/self/mountinfo').read_text().splitlines()}
    required=['/','/repo']+([] if mode=='probe' else ['/data','/binding','/tokenizer'])
    for path in required+['/weights','/checkpoint','/dojo-driver']:
        if (path in required or Path(path).exists()) and 'ro' not in mounts.get(path,[]):raise RuntimeError('Read-only mount required: '+path)
    if 'rw' not in mounts.get('/output',[]):raise RuntimeError('Separate writable output required')
    if sorted(p.name for p in Path('/sys/class/net').iterdir())!=['lo']:raise RuntimeError('Offline network required')
    if any(Path(p).exists() for p in ['/gaozt-test1','/home/wbc','/pfs']):raise RuntimeError('Broad host path exposed')
    return dict(isolated=True,network='none',inputs_readonly=True,image=os.environ['DOJO_IMAGE'],python=sys.version)

def identity():
    root=Path('/repo/portable/pi05')
    return {n:sha(root/n) for n in ['prepare.py','data.py','run.py','entry.py']}

def activate(source):
    paths=[source/'external/openpi/src',source/'external/openpi/packages/openpi-client/src',source/'external/lerobot']
    sys.path[:0]=list(map(str,paths))
    import openpi,lerobot
    for module in [openpi,lerobot]:
        if not Path(module.__file__).resolve().is_relative_to(source):raise RuntimeError('Unexpected model import')

def config(steps):
    from openpi.training import config as c
    from openpi.training import weight_loaders
    template=c.get_config('pi05_office_o01_o10_50hz')
    data=dataclasses.replace(template.data,repo_id='H01',assets=c.AssetsConfig(assets_dir='/output/assets',asset_id='H01'))
    return dataclasses.replace(template,name='H01_v4',exp_name=f'diagnostic{steps}' if steps<40000 else 'train40000',seed=292285,
        checkpoint_base_dir='/output/checkpoints',assets_base_dir='/output/assets',data=data,
        model=dataclasses.replace(template.model,max_token_len=256),weight_loader=weight_loaders.PartialCheckpointWeightLoader('/weights'),
        num_train_steps=steps,save_interval=steps,keep_period=None,batch_size=8 if steps<40000 else 128,fsdp_devices=8,num_workers=0,
        wandb_enabled=False,resume=False,overwrite=False,log_interval=10)

def validate_data(c,report):
    import numpy as np
    from openpi.training import data_loader
    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi import transforms
    dc=c.data.create(c.assets_dirs,c.model)
    raw=data_loader.create_torch_dataset(dc,c.model.action_horizon,c.model)
    transformed=data_loader.transform_dataset(raw,dc)
    if len(raw)!=34322:raise ValueError('Native loader frame count differs')
    checks=[];offset=0
    norm=transforms.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm)
    unnorm=transforms.Unnormalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm)
    maximum=0.0
    for ep in report['episode_checks']:
        for index in [offset,offset+ep['frames']-1]:
            x=transformed[index]
            if x['state'].shape!=(80,) or x['actions'].shape!=(16,80):raise ValueError('Native padded shape mismatch')
            if not np.isfinite(x['state']).all() or not np.isfinite(x['actions']).all():raise ValueError('Nonfinite model input')
            if np.any(x['state'][43:]) or np.any(x['actions'][:,78:]):raise ValueError('Nonzero model padding')
            if x['tokenized_prompt'].shape!=(256,):raise ValueError('Tokenizer shape mismatch')
            if index==offset+ep['frames']-1 and not np.array_equal(x['actions'],np.repeat(x['actions'][:1],16,axis=0)):raise ValueError('Action chunk crossed episode')
            original=raw[index];repacked=dc.repack_transforms.inputs[0](original);packed=dc.data_transforms.inputs[0](repacked)
            restored=unnorm(norm({'state':packed['state'].copy(),'actions':packed['actions'].copy()}))
            for key in ['state','actions']:
                np.testing.assert_allclose(restored[key],packed[key],atol=2e-6,rtol=1e-5)
                maximum=max(maximum,float(np.max(np.abs(restored[key]-packed[key]))))
            checks.append(dict(index=index,prompt_tokens=int(x['tokenized_prompt_mask'].sum())))
        offset+=ep['frames']
    # Detect truncation over every training state, not only padded output shapes.
    import pyarrow.parquet as pq
    tokenizer=PaligemmaTokenizer(256);task=json.loads(Path('/output/datasets/H01/meta/tasks.jsonl').read_text().strip())['task']
    cleaned=task.strip().replace('_',' ').replace('\n',' ');maximum_tokens=0
    for p in sorted(Path('/output/datasets/H01/data').rglob('*.parquet')):
        states=np.asarray(pq.read_table(p,columns=['observation.state'])['observation.state'].to_pylist(),dtype=np.float32)
        normalized=norm({'state':states})['state']
        discrete=np.digitize(normalized,bins=np.linspace(-1,1,257)[:-1])-1
        for row in discrete:
            full=f'Task: {cleaned}, State: '+ ' '.join(map(str,row))+';\nAction: '
            maximum_tokens=max(maximum_tokens,len(tokenizer._tokenizer.encode(full,add_bos=True)))
    if maximum_tokens>256:raise ValueError('Training prompt would be truncated')
    write('/output/native-validation.json',dict(status='passed',samples=checks,max_prompt_tokens_all_frames=maximum_tokens,max_roundtrip_error=maximum,state_shape=[80],action_shape=[16,80],state_valid_dim=43,action_valid_dim=78,frames=34322,episodes=50,scope='native data/model transforms; no model weights loaded'))
    return raw,transformed

def strict_loader():
    import flax.traverse_util as ft
    import numpy as np
    import jax
    from openpi.models import model
    class Loader:
        def load(self,reference):
            loaded=model.restore_params('/weights',restore_type=np.ndarray)
            target=ft.flatten_dict(reference,sep='/');actual=ft.flatten_dict(loaded,sep='/')
            if target.keys()!=actual.keys():raise ValueError('Unexpected missing or extra base parameter keys')
            changed=[];result={}
            for k,v in actual.items():
                if tuple(v.shape)!=tuple(target[k].shape):
                    if not any(x in k.split('/') for x in ['action_in_proj','action_out_proj']):raise ValueError('Unexpected base shape mismatch: '+k)
                    changed.append(dict(key=k,base_shape=list(v.shape),target_shape=list(target[k].shape)));result[k]=target[k]
                else:result[k]=v.astype(target[k].dtype)
            if len(changed)!=3:raise ValueError('Expected exactly three action projection leaves to change shape')
            write('/output/base-loading.json',dict(status='passed',matched_leaves=len(actual)-len(changed),reinitialized=changed))
            return ft.unflatten_dict(result,sep='/')
    return Loader()

def train(c,source):
    import flax.nnx as nnx
    import flax.traverse_util as ft
    import jax
    import numpy as np
    from openpi.training import checkpoints,data_loader,sharding
    spec=importlib.util.spec_from_file_location('dojo_native_train',source/'external/openpi/scripts/train.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    if jax.device_count()!=8 or jax.process_count()!=1:raise RuntimeError('Eight isolated JAX GPU devices required')
    c=dataclasses.replace(c,weight_loader=strict_loader())
    rng=jax.random.key(c.seed);train_rng,init_rng=jax.random.split(rng)
    mesh=sharding.make_mesh(8);data_sharding=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS));replicated=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    loader=data_loader.create_data_loader(c,sharding=data_sharding,shuffle=True);iterator=iter(loader);batch=next(iterator)
    state,state_sharding=native.init_train_state(c,init_rng,mesh,resume=False);jax.block_until_ready(state)
    def projections(s):return {k:np.asarray(jax.device_get(v)).copy() for k,v in ft.flatten_dict(s.params.to_pure_dict(),sep='/').items() if any(t in k.split('/') for t in ['action_in_proj','action_out_proj'])}
    before=projections(state)
    step_fn=jax.jit(functools.partial(native.train_step,c),in_shardings=(replicated,state_sharding,data_sharding),out_shardings=(state_sharding,replicated),donate_argnums=(1,))
    history=[];started=time.monotonic()
    for step in range(c.num_train_steps):
        with sharding.set_mesh(mesh):state,metrics=step_fn(train_rng,state,batch)
        if (step+1)%10==0 or step+1==c.num_train_steps:
            metrics=jax.device_get(metrics);row=dict(step=step+1,**{k:float(v) for k,v in metrics.items()})
            if not all(np.isfinite(v) for v in row.values()):raise FloatingPointError('Nonfinite training metrics')
            history.append(row);print('TRAIN_PROGRESS '+json.dumps(row),flush=True)
        if step+1<c.num_train_steps:batch=next(iterator)
    jax.block_until_ready(state);after=projections(state);changed=[k for k in before if not np.array_equal(before[k],after[k])]
    if not changed or int(state.step)!=c.num_train_steps:raise RuntimeError('Optimizer update not proven')
    manager,_=checkpoints.initialize_checkpoint_dir(c.checkpoint_dir,keep_period=None,overwrite=False,resume=False)
    try:checkpoints.save_state(manager,state,loader,c.num_train_steps);manager.wait_until_finished()
    finally:manager.close()
    checkpoint=Path(c.checkpoint_dir)/str(c.num_train_steps)
    if not all((checkpoint/key).is_dir() for key in ['params','train_state','assets']):raise ValueError('Incomplete native checkpoint')
    write(checkpoint/'run_state.json',dict(seed=c.seed,train_rng=jax.random.key_data(train_rng).tolist(),completed_steps=int(state.step),resume_entry='not exposed; native optimizer and EMA saved'))
    integrity=dict(schema='humanoiddojo-pi05-checkpoint-v1',steps=c.num_train_steps,image=os.environ['DOJO_IMAGE'],adapter=identity(),source_binding_sha256=sha('/binding/data.json'),base_binding_sha256=sha('/binding/weights.json'),tokenizer_binding_sha256=sha('/binding/tokenizer.json'),normalization_sha256=sha('/output/assets/H01/norm_stats.json'),overlay_sha256=sha('/output/overlay/overlay.json'),config_sha256=sha('/output/train-config.json'),files=snapshot(checkpoint))
    write(checkpoint/'integrity.json',integrity)
    write('/output/training.json',dict(status='passed',steps=int(state.step),history=history,changed_projection_leaves=changed,elapsed_seconds=time.monotonic()-started,checkpoint=str(checkpoint.relative_to('/output')),checkpoint_integrity_sha256=sha(checkpoint/'integrity.json'),formal_baseline=False))

def reload_model(c,raw):
    import numpy as np
    from openpi.policies.policy_config import create_trained_policy
    root=Path('/checkpoint');integrity=json.loads((root/'integrity.json').read_text())
    if integrity['adapter']!=identity() or integrity['image']!=os.environ['DOJO_IMAGE'] or integrity['source_binding_sha256']!=sha('/binding/data.json') or integrity['tokenizer_binding_sha256']!=sha('/binding/tokenizer.json') or integrity['normalization_sha256']!=sha('/output/assets/H01/norm_stats.json') or integrity['overlay_sha256']!=sha('/output/overlay/overlay.json'):raise ValueError('Checkpoint provenance mismatch')
    if [r for r in snapshot(root) if r['path']!='integrity.json']!=integrity['files']:raise ValueError('Checkpoint payload identity differs')
    dc=c.data.create(c.assets_dirs,c.model)
    policy=create_trained_policy(c,root,sample_kwargs={'num_steps':10})
    checks=[]
    for index in [0,len(raw)-1]:
        data=dc.repack_transforms.inputs[0](raw[index]);data.pop('actions',None)
        result=policy.infer(data)
        for key,width in [('motion_token',64),('left_hand_joints',7),('right_hand_joints',7)]:
            if result[key].shape!=(16,width) or not np.isfinite(result[key]).all():raise ValueError('Invalid reloaded action')
        checks.append(dict(index=index,shape=[16,78],finite=True))
    write('/output/reload.json',dict(status='passed',samples=checks,checkpoint_integrity_sha256=sha(root/'integrity.json'),closed_loop='not_run'))

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['probe','convert','train','reload']);p.add_argument('--steps',type=int,choices=[1,50,40000],default=50);a=p.parse_args()
    logging.basicConfig(level=logging.INFO)
    write('/output/isolation.json',isolation(a.mode));write('/output/environment.json',{d.metadata['Name']:d.version for d in importlib.metadata.distributions()})
    if a.mode=='probe':
        import jax,jax.numpy as jnp
        devices=jax.devices();assert len(devices)==8 and all(d.platform=='gpu' for d in devices)
        results=[]
        for device in devices:
            with jax.default_device(device):x=jnp.eye(128);value=float(jnp.sum(jax.jit(lambda v:v@v)(x)));assert value==128;results.append(dict(device=str(device),sum=value))
        write('/output/probe.json',dict(status='passed',devices=results,scope='JAX GPU runtime only; no model training'));return
    binding=json.loads(Path('/binding/data.json').read_text())
    if snapshot('/tokenizer')!=json.loads(Path('/binding/tokenizer.json').read_text())['files']:raise ValueError('Tokenizer input mismatch')
    source=prepare('/repo',Path('/output/overlay'));activate(source)
    _,_,report=convert('/data',Path('/output'),binding)
    c=config(a.steps);raw,_=validate_data(c,report)
    write('/output/train-config.json',json.loads(json.dumps(dataclasses.asdict(c),default=str)))
    if a.mode=='train':
        if snapshot('/weights')!=json.loads(Path('/binding/weights.json').read_text())['files']:raise ValueError('Base input identity mismatch')
        train(c,source)
    elif a.mode=='reload':reload_model(c,raw)

if __name__=='__main__':main()
