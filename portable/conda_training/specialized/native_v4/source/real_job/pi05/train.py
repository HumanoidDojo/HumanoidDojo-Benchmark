"""Native pi0.5 FSDP updates with full-dimensional synchronized v3 observations."""
from pathlib import Path
import argparse,dataclasses,functools,math,os,sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from common import BASE,JOB,specification,read,write
from inputs import Frames
from progress import Progress
from sampling import BalancedSampler,DeterministicDataset

class Dataset:
    def __init__(self,spec):self.spec=spec;self.frames=Frames(spec["view"])
    def __len__(self):return len(self.frames)
    def __getitem__(self,index):
        d=self.frames.sample(index,16)
        result={"image":d["image"],"state":d["state"],"actions":d["actions"],"prompt":d["prompt"]}
        if self.spec["tactile"]:result["tactile"]=d["tactile"]
        return result

@dataclasses.dataclass(frozen=True)
class CurrentInputs:
    tactile:bool
    shape:tuple|None
    def __call__(self,data):
        image=np.asarray(data["image"]);zeros=np.zeros_like(image)
        result={"state":np.asarray(data["state"],np.float32),"actions":np.asarray(data["actions"],np.float32),"prompt":data["prompt"],"image":{"base_0_rgb":image,"left_wrist_0_rgb":zeros,"right_wrist_0_rgb":zeros},"image_mask":{"base_0_rgb":np.True_,"left_wrist_0_rgb":np.False_,"right_wrist_0_rgb":np.False_}}
        if self.tactile:
            touch=np.asarray(data["tactile"],np.float32)
            assert touch.shape==self.shape and np.isfinite(touch).all() and touch.min()>=0 and touch.max()<=1
            result.update(tactile=touch,tactile_mask=np.ones(2,np.bool_))
        return result

def main():
    import jax,jax.numpy as jnp,flax.nnx as nnx
    from flax import traverse_util
    from etils import epath
    import orbax.checkpoint as ocp
    from openpi import transforms
    from openpi.models import pi0_config
    from openpi.shared import normalize
    from openpi.training import config as cfg,data_loader,sharding,weight_loaders
    from openpi.training.checkpoints import CallbackHandler
    from openpi.training import checkpoints as native_checkpoints
    import scripts.train as native
    p=argparse.ArgumentParser();p.add_argument("--group",required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--steps",type=int,required=True);p.add_argument("--resume");p.add_argument("--checkpoint-every",type=int,default=5000);a=p.parse_args()
    spec=specification("pi05",a.group);assert jax.device_count()==8 and jax.process_count()==1
    if spec["tactile"]:
        from openpi.models import model as model_lib
        assert Path(model_lib.__file__).is_relative_to(JOB/"reference"/spec["category"]/"pi05/overlay")
    stats=read(Path(spec["view"])/"meta/stats.json")
    norms={k:normalize.NormStats(mean=np.asarray(stats[col]["mean"]),std=np.asarray(stats[col]["std"]),q01=np.asarray(stats[col]["q01"]),q99=np.asarray(stats[col]["q99"])) for k,col in [("state","observation.state"),("actions","action")]}
    normalize.save(a.output/"assets"/a.group,norms)
    data=cfg.SimpleDataConfig(repo_id=spec["view"],assets=cfg.AssetsConfig(assets_dir=str(a.output/"assets"),asset_id=a.group),base_config=cfg.DataConfig(prompt_from_task=True,action_sequence_keys=("action",)),data_transforms=lambda model:transforms.Group(inputs=[CurrentInputs(spec["tactile"],tuple(spec["shape"]) if spec["shape"] else None)]))
    class AuditedLoader(weight_loaders.PartialCheckpointWeightLoader):
        def load(self,params):
            values=super().load(params);flat=traverse_util.flatten_dict(values,sep="/")
            fresh=[k for k,v in flat.items() if isinstance(v,jax.ShapeDtypeStruct)]
            assert all(k.startswith("tactile_encoder/") or k.startswith("tactile_fusion/") or k.startswith("action_in_proj/") or k.startswith("action_out_proj/") for k in fresh),fresh
            write(a.output/"weight_load_audit.json",{"passed":True,"loaded_parameter_elements":sum(int(np.prod(v.shape)) for v in flat.values() if not isinstance(v,jax.ShapeDtypeStruct)),"new_initialized_leaves":fresh})
            return values
    config=dataclasses.replace(cfg.get_config("pi05_g1_sonic"),name="dex_bench2dex_v4_"+a.group,exp_name=a.output.name,seed=spec["seed"],
        model=pi0_config.Pi0Config(pi05=True,action_dim=spec["action"],action_horizon=16,max_token_len=384 if spec["state"]==72 else 256),data=data,
        weight_loader=AuditedLoader(str(BASE/"models/pi05/cache/openpi-assets/checkpoints/pi05_base/params")),
        batch_size=128,fsdp_devices=8,num_workers=4,num_train_steps=40000,wandb_enabled=False,overwrite=False,resume=False,log_interval=10)
    (a.output/"effective_config.txt").write_text(repr(config))
    jax.config.update("jax_compilation_cache_dir",str(JOB/"cache/jax"/a.group))
    mesh=sharding.make_mesh(8);data_sharding=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS));rep=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    data_config=config.data.create(config.assets_dirs,config.model)
    transformed=DeterministicDataset(data_loader.transform_dataset(Dataset(spec),data_config),spec["seed"])
    resume_step=int(Path(a.resume).name) if a.resume else 0
    sampler=BalancedSampler(transformed,spec["seed"],global_batch=128,auto_epoch=True);sampler.set_step(resume_step)
    torch_loader=data_loader.TorchDataLoader(transformed,128,sharding=data_sharding,sampler=sampler,shuffle=False,num_workers=4,seed=spec["seed"])
    loader=data_loader.DataLoaderImpl(data_config,torch_loader);iterator=iter(loader);batch=next(iterator)
    train_rng,init_rng=jax.random.split(jax.random.key(spec["seed"]))
    state,state_sharding=native.init_train_state(config,init_rng,mesh,resume=bool(a.resume))
    manager=ocp.CheckpointManager(a.output/"checkpoints",item_handlers={"assets":CallbackHandler(),"train_state":ocp.PyTreeCheckpointHandler(),"params":ocp.PyTreeCheckpointHandler()},options=ocp.CheckpointManagerOptions(max_to_keep=None,create=True,async_options=ocp.AsyncOptions(timeout_secs=7200)));resuming=bool(a.resume)
    if a.resume:
        state=native_checkpoints.restore_state(manager,state,loader,step=resume_step)
        assert int(state.step)==resume_step
        write(a.output/"resume_verified.json",{"passed":True,"step":resume_step,"native_full_train_state_restored":True})
    jax.block_until_ready(state)
    before=traverse_util.flatten_dict(state.params.to_pure_dict().get("tactile_encoder",{}),sep="/")
    before={k:np.asarray(v) for k,v in before.items()}
    assert bool(before)==spec["tactile"]
    compiled=jax.jit(functools.partial(native.train_step,config),in_shardings=(rep,state_sharding,data_sharding),out_shardings=(state_sharding,rep),donate_argnums=(1,))
    monitor=Progress(a.output,a.steps,"pi05",a.group);last_loss=None
    for step in range(resume_step+1,a.steps+1):
        with sharding.set_mesh(mesh):state,metrics=compiled(train_rng,state,batch)
        if step%10==0 or step==a.steps:
            values={k:float(v) for k,v in jax.device_get(metrics).items()};assert all(math.isfinite(v) for v in values.values())
            last_loss=values["loss"];monitor.update(step,last_loss)
        if step%a.checkpoint_every==0 or step==a.steps:
            jax.block_until_ready(state)
            native_checkpoints.save_state(manager,state,loader,step)
            manager.wait_until_finished()
            from checkpoint_support import publish_checkpoint
            publish_checkpoint(a.output/"checkpoints"/str(step),step,spec)
        if step<a.steps:batch=next(iterator)
    jax.block_until_ready(state);assert int(state.step)==a.steps
    details={"passed":True,"step":a.steps,"global_batch":128,"devices":8,"state_dim":spec["state"],"physical_action_dim":spec["action"],"loss":last_loss,"tactile":spec["tactile"]}
    if spec["tactile"]:
        after=traverse_util.flatten_dict(state.params.to_pure_dict()["tactile_encoder"],sep="/")
        changes={k:float(np.max(np.abs(np.asarray(v)-before[k]))) for k,v in after.items()}
        assert max(v for k,v in changes.items() if k.startswith("conv"))>0;details["encoder_updates"]=changes
        if a.steps<=100:
            from openpi.models import model as model_lib
            def evaluate(params,observation):
                model=nnx.merge(state.model_def,params);model.eval()
                return jnp.mean(model.compute_loss(jax.random.key(92731),observation,batch[1],train=False))
            evaluate=jax.jit(evaluate,in_shardings=(state_sharding.params,data_sharding))
            observation=batch[0];tests={}
            variants={"real":observation,"repeat":observation,"zero":dataclasses.replace(observation,tactile=jnp.zeros_like(observation.tactile)),"masked":dataclasses.replace(observation,tactile_mask=jnp.zeros_like(observation.tactile_mask)),"masked_zero":dataclasses.replace(observation,tactile=jnp.zeros_like(observation.tactile),tactile_mask=jnp.zeros_like(observation.tactile_mask))}
            for kind,value in variants.items():tests[kind]=float(evaluate(state.params,value))
            assert tests["real"]==tests["repeat"] and tests["masked"]==tests["masked_zero"] and tests["real"]!=tests["zero"]
            details["tactile_ablation"]=tests
    manager.wait_until_finished();manager.close()
    checkpoint=a.output/"checkpoints"/str(a.steps)
    exported=state.ema_params if state.ema_params is not None else state.params
    write(checkpoint/"adapter_config.json",spec)
    write(checkpoint/"integrity.json",{"step":a.steps,"ema_parameters":state.ema_params is not None,"resume_state_saved":True,"checkpoint_interval":a.checkpoint_every})
    if a.steps<=100:
        loaded=ocp.PyTreeCheckpointer().restore(str(checkpoint/"params"))
        actual=traverse_util.flatten_dict(loaded["params"],sep="/")
        # Orbax serializes nnx.VariableState with an explicit terminal value key.
        actual={key.removesuffix("/value"):value for key,value in actual.items()}
        expected=traverse_util.flatten_dict(exported.to_pure_dict(),sep="/")
        assert actual.keys()==expected.keys()
        for key,value in expected.items():np.testing.assert_array_equal(np.asarray(value),np.asarray(actual[key]))
        details["full_parameter_roundtrip"]=True
    write(a.output/"result.json",details)
    print("PI05_FINISHED",a.steps,flush=True)
if __name__=="__main__":main()
