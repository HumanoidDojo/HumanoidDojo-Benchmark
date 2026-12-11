"""Native Xiaomi Lightning/ZeRO-2 full-model fine-tuning on an allocated host."""
from pathlib import Path
import argparse,copy,json,math,os,random,shutil,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from common import BASE,JOB,specification,read,write,sha
from progress import Progress
OLD=BASE/"jobs/xiaomi_xr1_oden50_40k_20261130/code/xr1"
sys.path[:0]=[str(Path(__file__).resolve().parent),str(OLD),str(OLD/"scripts/data")]
import torch,numpy as np
from deepspeed.ops.op_builder import FusedAdamBuilder
binary=BASE/"models/Xiaomi-Robotics-1/prebuilt_adam/fused_adam.so"
assert sha(binary)=="68d7804878f0d07877e2e8bf76c5f39d8333a25fd7837ace6c56d0fa4b1278a4"
sys.path.insert(0,str(binary.parent));import fused_adam
FusedAdamBuilder.load=lambda self,verbose=True:fused_adam
from lightning import Trainer,seed_everything
from lightning.pytorch.callbacks import Callback
from mmengine import Config
from omegaconf import OmegaConf
from mibot.models import MIMODEL
from mibot.models.runner.base_runner import BaseRunner
from mibot.utils.cfg_utils import strategy_helper
sys.path.insert(0,str(JOB/"reference"/("gripper" if os.environ["DEX_GROUP"].startswith("gripper") else "five-finger")/"xiaomi"))
import tactile_extension
from data import Module
from recovery_support import AtomicRecovery,resolve_resume

@MIMODEL.register_module()
class FormalRunner(BaseRunner):
    def configure_optimizers(self):
        result=super().configure_optimizers();optimizer=result["optimizer"]
        ids={id(p) for group in optimizer.param_groups for p in group["params"]}
        trainable=[(name,param) for name,param in self.named_parameters() if param.requires_grad]
        assert all(id(param) in ids for name,param in trainable)
        if int(os.environ["RANK"])==0:
            write(Path(os.environ["RUN_OUTPUT"])/"optimizer_coverage.json",{"passed":True,"trainable_parameter_elements":sum(p.numel() for n,p in trainable),"all_trainable_covered":True})
        return result
    def configure_model(self):
        self.model=MIMODEL.build(self._model)
        source=torch.load(self._pretrained,map_location="cpu",mmap=True,weights_only=False)["module"]
        target=self.state_dict();adaptations={}
        for key,value in list(source.items()):
            if key in target and value.shape!=target[key].shape:
                assert "action" in key or "state" in key,(key,list(value.shape),list(target[key].shape))
                fresh=target[key].detach().cpu().clone()
                if "action" in key:
                    slices=tuple(slice(0,min(a,b,64) if a!=b else a) for a,b in zip(value.shape,fresh.shape))
                    fresh[slices]=value[slices]
                source[key]=fresh
                adaptations[key]={"source_shape":list(value.shape),"target_shape":list(fresh.shape),"policy":"reuse common motion-token coordinates; initialize changed embodiment projections"}
        result=self.load_state_dict(source,strict=False)
        assert not result.unexpected_keys
        assert all(k.startswith(("model.tactile_encoder.","model.tactile_fusion.")) for k in result.missing_keys)
        frozen=[name for name,param in self.named_parameters() if not param.requires_grad]
        print("NATIVE_FIXED_PARAMETERS",frozen,flush=True)
        assert sum(p.numel() for p in self.parameters() if p.requires_grad)>4_000_000_000
        if int(os.environ["RANK"])==0:write(Path(os.environ["RUN_OUTPUT"])/"weight_adaptation.json",{"foundation":self._pretrained,"adaptations":adaptations,"new_keys":list(result.missing_keys),"trainable_parameters":sum(p.numel() for p in self.parameters())})

def main():
    p=argparse.ArgumentParser();p.add_argument("--group",required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--steps",type=int,required=True);p.add_argument("--resume");p.add_argument("--checkpoint-every",type=int,default=5000);a=p.parse_args()
    spec=specification("XiaomiXR1",a.group);os.environ["RUN_OUTPUT"]=str(a.output)
    resume=resolve_resume(a.output,a.resume)
    binding={"model":"XiaomiXR1","group":a.group,"global_batch":64,"seed":spec["seed"],"source_sha256":sha(JOB/"source/input_manifest.json"),"code_sha256":{n:sha(Path(__file__).parent/n) for n in ["train.py","data.py","recovery_support.py"]}}
    rank=int(os.environ["RANK"]);torch.cuda.set_device(int(os.environ["LOCAL_RANK"]));torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.94)
    cfg=OmegaConf.merge(OmegaConf.load(OLD/"configs/trainer/deepspeed.yaml"),OmegaConf.load(OLD/"configs/model/posttrain_sonic.yaml"))
    cfg.model.type="FormalRunner";cfg.model.params.pretrained=str(BASE/"models/Xiaomi-Robotics-1/weights/model_states_sonic80.pt")
    cfg.model.params.model.update(type="TactileXR1" if spec["tactile"] else "xr1",state_dim=spec["state"],action_dim=spec["action"],action_length=30,ffn_gradient_checkpointing=False)
    cfg.trainer.update(max_steps=a.steps,accumulate_grad_batches=2,num_nodes=1,seed=spec["seed"],default_root_dir=str(a.output))
    cfg.trainer.strategy.params.stage=2
    cfg.trainer.strategy.params.logging_batch_size_per_gpu=4
    cfg.trainer.scheduler.params.num_training_steps=40000
    resolved=Config(OmegaConf.to_container(cfg,resolve=True));strategy_helper(resolved)
    resolved.model.params.optimizer=resolved.trainer.pop("optimizer");resolved.model.params.scheduler=resolved.trainer.pop("scheduler")
    for key in ["seed","save_interval","project","exp_name","ckpt_path"]:resolved.trainer.pop(key,None)
    seed_everything(spec["seed"]+rank,workers=True);os.environ["_max_steps"]="40000"
    module=MIMODEL.build(resolved.model);monitor=Progress(a.output,a.steps,"XiaomiXR1",a.group)
    details={"passed":False,"global_batch":64,"world_size":8,"micro_batch":4,"gradient_accumulation":2,"tactile":spec["tactile"]};gradients=[]
    class Health(Callback):
        def on_train_start(self,trainer,module):
            engine=trainer.strategy.model
            assert (engine.train_batch_size(),engine.train_micro_batch_size_per_gpu(),engine.gradient_accumulation_steps())==(64,4,2)
            self.encoder=getattr(module.model,"tactile_encoder",None);assert bool(self.encoder)==spec["tactile"]
            self.seen=0;self.batch=None
            ids={id(p) for g in engine.optimizer.param_groups for p in g["params"]}
            if self.encoder:
                self.before={n:v.detach().float().cpu().clone() for n,v in self.encoder.state_dict().items()}
                def hook(g):
                    value=float(g.detach().float().norm());assert math.isfinite(value);gradients.append(value);return g
                self.encoder.shared_cnn[0].weight.register_hook(hook)
            details["native_fixed_parameter_names"]=[name for name,param in module.named_parameters() if not param.requires_grad]
        def on_train_batch_start(self,trainer,module,batch,batch_idx):
            assert batch["action"].shape==(4,30,spec["action"]) and batch["state"].shape==(4,1,spec["state"])
            if a.steps<=100 and self.batch is None:self.batch={k:v.detach().clone() if torch.is_tensor(v) else v for k,v in batch.items()}
        def on_train_batch_end(self,trainer,module,outputs,batch,batch_idx):
            step=trainer.global_step
            if step<=self.seen:return
            self.seen=step
            if step%10 and step!=a.steps:return
            scalar=outputs["loss"].detach().float().mean().clone();torch.distributed.all_reduce(scalar)
            value=float(scalar)/8
            if not math.isfinite(value):raise FloatingPointError("Nonfinite Xiaomi loss")
            if trainer.is_global_zero:monitor.update(step,value)
        def on_train_end(self,trainer,module):
            assert trainer.global_step==a.steps
            if self.encoder:
                changes={n:float((v.detach().float().cpu()-self.before[n]).abs().max()) for n,v in self.encoder.state_dict().items()}
                assert max(changes.values())>0 and max(gradients)>0
                details["encoder_updates"]=changes
                if a.steps<=100:
                    from inputs import contact_positions
                    from data import Data
                    source=Data(spec);positions=contact_positions(source.frames,tail=29)
                    examples=[source[positions[i%len(positions)]] for i in range(4)]
                    self.batch=trainer.strategy.batch_to_device(trainer.datamodule.collate_fn(examples),torch.device("cuda",torch.cuda.current_device()))
                    assert float(self.batch["tactile"].abs().sum())>0
                    module.model.train()
                    predictions={}
                    for mode in ["real","repeat","zero","masked","masked_zero"]:
                        torch.manual_seed(92731);torch.cuda.manual_seed_all(92731);random.seed(92731);np.random.seed(92731)
                        batch={k:v.clone() if torch.is_tensor(v) else v for k,v in self.batch.items()}
                        if mode in ["zero","masked_zero"]:batch["tactile"].zero_()
                        if mode in ["masked","masked_zero"]:batch["tactile_enabled"]=torch.zeros(4,dtype=torch.bool,device=batch["tactile"].device)
                        with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):module.model(batch,return_loss=True)
                        predictions[mode]=module.model.last_prediction.detach().float().cpu().clone()
                    distance=lambda x,y:float((predictions[x]-predictions[y]).abs().max())
                    assert distance("real","repeat")==0 and distance("masked","masked_zero")==0 and distance("real","zero")>0
                    details["tactile_ablation"]={"same_input_difference":distance("real","repeat"),"masked_values_difference":distance("masked","masked_zero"),"real_zero_difference":distance("real","zero")}
            details.update(passed=True,step=trainer.global_step)
    resolved.trainer.update(devices=8,accelerator="gpu",logger=False,enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,callbacks=[Health(),AtomicRecovery(a.output,a.checkpoint_every,resume,binding)],use_distributed_sampler=False)
    if rank==0:OmegaConf.save(cfg,a.output/"effective_config.yaml")
    trainer=Trainer(**dict(resolved.trainer));trainer.fit(model=module,datamodule=Module(spec,resume),ckpt_path=str(resume) if resume else None)
    assert trainer.global_step==a.steps
    if rank==0:
        final=a.output/"final_model";final.mkdir(exist_ok=False)
        state={k:v.detach().cpu().clone() for k,v in module.state_dict().items()};temporary=final/"model_states.partial"
        torch.save({"module":state},temporary);loaded=torch.load(temporary,map_location="cpu",mmap=True,weights_only=True)["module"]
        assert state.keys()==loaded.keys() and all(torch.equal(v,loaded[k]) for k,v in state.items())
        temporary.replace(final/"model_states.pt")
        shutil.copy2(Path(spec["view"])/"xiaomi_stats.json",final/"normalization.json")
        write(final/"model_config.json",spec);write(final/"integrity.json",{"step":a.steps,"global_batch":64,"tensors":len(state),"resume_state_saved":True,"checkpoint_interval":a.checkpoint_every})
        details["full_model_checkpoint_roundtrip"]=True;write(a.output/"result.json",details)
    torch.distributed.barrier()
if __name__=="__main__":main()
