"""Native FastWAM 40k recipe with full-data tactile inputs and bounded preflight."""
from pathlib import Path
import argparse,fcntl,hashlib,json,math,os,runpy,shutil,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from common import BASE,JOB,specification,read,write,sha
from progress import Progress
from sampling import BalancedSampler,DeterministicDataset

def config(spec,output):
    from hydra import compose,initialize_config_dir
    from omegaconf import open_dict
    from fastwam.utils.config_resolvers import register_default_resolvers
    register_default_resolvers()
    root=BASE/"models/FastWAM"
    overrides=["task=custom_1cam_1e-4","output_dir="+str(output),"wandb.enabled=false",
        "model.model_id=/gaozt-test1/projects/Wan2.2-TI2V-5B","model.tokenizer_model_id=/gaozt-test1/projects/Wan2.2-TI2V-5B","model.redirect_common_files=false",
        "model.action_dit_pretrained_path="+str(root/"checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt"),
        "max_steps=40000","batch_size=16","gradient_accumulation_steps=1","save_every=5000","+save_training_state=true",
        "eval_every=0","log_every=10","num_workers=4","+persistent_workers=true","resume="+str(getattr(config,"resume_path",None) or "null"),
        "data.train._target_=tactile_extension.AlignedTactileDataset","+data.train.use_tactile="+str(spec["tactile"]).lower(),
        "+data.train.optimize_input_pipeline=true","+data.train.video_backend=pyav","data.train.val_set_proportion=0.0",
        "data.train.global_sample_stride=5","data.train.dataset_dirs=["+spec["view"]+"]",
        "data.train.text_embedding_cache_dir="+str(JOB/"assets/fastwam_text"),
        "data.train.processor.action_output_dim="+str(spec["action"]),"data.train.processor.proprio_output_dim="+str(spec["state"]),
        "seed="+str(spec["seed"])]
    if spec["tactile"]:overrides.append("model._target_=tactile_extension.create_tactile_fastwam")
    with initialize_config_dir(version_base="1.3",config_dir=str(root/"configs")):
        cfg=compose(config_name="train",overrides=overrides)
    with open_dict(cfg):
        cfg.data.train.shape_meta.action=[dict(key="default",lerobot_key="action",raw_shape=spec["action"],shape=spec["action"])]
        cfg.data.train.shape_meta.state=[dict(key="default",lerobot_key="observation.state",raw_shape=spec["state"],shape=spec["state"])]
    return cfg

def text_assets(spec,cfg):
    root=JOB/"assets/fastwam_text";root.mkdir(exist_ok=True)
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    tasks=[json.loads(line) for line in (Path(spec["view"])/"meta/tasks.jsonl").read_text().splitlines() if line.strip()]
    prompts=[DEFAULT_PROMPT.format(task=row["task"]) for row in tasks]
    with (root/"prepare.lock").open("a+") as lock:
        fcntl.lockf(lock,fcntl.LOCK_EX)
        missing=[]
        for text in prompts:
            name=hashlib.sha256(text.encode()).hexdigest()+".t5_len128.wan22ti2v5b.pt"
            target=root/name
            if target.exists():continue
            paths=[BASE/"models/FastWAM/cache_t5",BASE/"jobs/dex_tactile_fourmodels_20261204/fastwam/cache_t5",BASE/"jobs/v4_dex_sixmodel_smoke_20261204/gripper/fastwam/cache_t5",BASE/"jobs/v4_dex_sixmodel_smoke_20261204/five-finger/fastwam/cache_t5"]
            paths.extend((BASE/"jobs").glob("*v3*/assets/fastwam/cache_t5"))
            source=next((p/name for p in paths if (p/name).is_file()),None)
            if source:shutil.copy2(source,target)
            else:missing.append(target)
        if missing:
            from omegaconf import open_dict
            with open_dict(cfg):cfg.overwrite=False
            runpy.run_path(str(BASE/"models/FastWAM/scripts/precompute_text_embeds.py"))["main"].__wrapped__(cfg)
        assert all((root/(hashlib.sha256(s.encode()).hexdigest()+".t5_len128.wan22ti2v5b.pt")).exists() for s in prompts)

def main():
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from fastwam.trainer import Wan22Trainer
    from fastwam.utils.misc import register_work_dir
    from fastwam.utils.logging_config import setup_logging
    from fastwam.utils.pytorch_utils import set_global_seed
    p=argparse.ArgumentParser();p.add_argument("--group",required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--steps",type=int,required=True);p.add_argument("--text-only",action="store_true");p.add_argument("--resume");p.add_argument("--checkpoint-every",type=int,default=5000);a=p.parse_args()
    config.resume_path=a.resume
    spec=specification("FastWAM",a.group);cfg=config(spec,a.output)
    cfg.save_every=a.checkpoint_every
    if a.text_only:text_assets(spec,cfg);return
    rank=int(os.environ.get("RANK",0));local=int(os.environ.get("LOCAL_RANK",0))
    set_global_seed(spec["seed"]);torch.cuda.set_device(local);register_work_dir(a.output);setup_logging()
    if rank==0:OmegaConf.save(cfg,a.output/"effective_config.yaml")
    dataset=instantiate(cfg.data.train);assert len(dataset)==read(Path(spec["view"])/"prepared.json")["frames"]
    model=instantiate(cfg.model,model_dtype=torch.bfloat16,device="cuda:"+str(local))
    encoder=getattr(model.dit,"tactile_encoder",None)
    assert (encoder is not None)==spec["tactile"]
    monitor=Progress(a.output,a.steps,"FastWAM",a.group)
    gradients=[];before=None
    if encoder:
        def hook(g):
            norm=float(g.detach().float().norm())
            if not math.isfinite(norm):raise FloatingPointError("Tactile gradient is nonfinite")
            gradients.append(norm);return g
        encoder.shared_cnn[0].weight.register_hook(hook)
    class Recorded(Wan22Trainer):
        def _build_loader(self,dataset,worker_init_fn=None):
            self.train_sampler=BalancedSampler(dataset,self.seed,global_batch=128,micro_batch=16)
            return torch.utils.data.DataLoader(DeterministicDataset(dataset,self.seed),batch_size=16,sampler=self.train_sampler,num_workers=4,pin_memory=True,worker_init_fn=worker_init_fn,persistent_workers=True,generator=torch.Generator().manual_seed(self.seed))

        def _wandb_log(self,payload):
            if self.accelerator.is_main_process and "train/loss" in payload:monitor.update(self.global_step,payload["train/loss"])
            return super()._wandb_log(payload)
        def save_checkpoint(self):
            if self.global_step in getattr(self,"saved_steps",set()):return {"weights_path":None,"state_path":None}
            if not hasattr(self,"saved_steps"):self.saved_steps=set()
            self.saved_steps.add(self.global_step)
            result=super().save_checkpoint()
            if self.accelerator.is_main_process:
                from checkpoint_support import publish_checkpoint
                publish_checkpoint(Path(result["state_path"]),self.global_step,spec)
            self.accelerator.wait_for_everyone()
            return result
    native_adamw=torch.optim.AdamW
    class AuditedAdamW(native_adamw):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            ids={id(p) for group in self.param_groups for p in group["params"]}
            trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
            assert all(id(p) in ids for n,p in trainable)
            if rank==0:write(a.output/"optimizer_coverage.json",{"passed":True,"trainable_parameter_elements":sum(p.numel() for n,p in trainable),"all_trainable_covered":True})
    torch.optim.AdamW=AuditedAdamW
    try:trainer=Recorded(model=model,train_dataset=dataset,val_dataset=None,cfg=cfg)
    finally:torch.optim.AdamW=native_adamw
    assert trainer.accelerator.num_processes==8 and trainer.batch_size==16 and trainer.gradient_accumulation_steps==1
    if a.resume and hasattr(trainer.train_loader,"iteration"):trainer.train_loader.iteration=trainer.epoch
    trainer.max_steps=a.steps
    if encoder:before={k:v.detach().float().cpu().clone() for k,v in encoder.state_dict().items()}
    trainer.train()
    assert trainer.global_step==a.steps
    trainer.accelerator.wait_for_everyone()
    ablation=None
    if encoder and a.steps<=100:
        import random,numpy as np
        from inputs import contact_positions
        position=contact_positions(dataset.frames,tail=160)[0];raw=dataset._get(position)
        assert float(raw["tactile"].abs().sum())>0
        batch={k:v.unsqueeze(0).to(model.device) if torch.is_tensor(v) else [v] for k,v in raw.items()}
        native_model=trainer.accelerator.unwrap_model(trainer.model);native_model.eval()
        holder={};original=native_model.action_expert.post_dit
        def capture(*args,**kwargs):
            result=original(*args,**kwargs);holder["prediction"]=result.detach().float().cpu().clone();return result
        native_model.action_expert.post_dit=capture;predictions={}
        try:
            for mode in ["real","repeat","zero","masked","masked_zero"]:
                sample=dict(batch)
                if mode in ["zero","masked_zero"]:sample["tactile"]=torch.zeros_like(batch["tactile"])
                if mode in ["masked","masked_zero"]:sample["tactile_present"]=torch.zeros_like(batch["tactile_present"])
                torch.manual_seed(92731);torch.cuda.manual_seed_all(92731);random.seed(92731);np.random.seed(92731)
                with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                    loss,_=native_model.training_loss(sample)
                assert math.isfinite(float(loss));predictions[mode]=holder.pop("prediction")
        finally:native_model.action_expert.post_dit=original
        distance=lambda x,y:float((predictions[x]-predictions[y]).abs().max())
        ablation={"same_input_difference":distance("real","repeat"),"masked_values_difference":distance("masked","masked_zero"),"real_zero_difference":distance("real","zero"),"prediction_shape":list(predictions["real"].shape)}
        assert ablation["same_input_difference"]==0 and ablation["masked_values_difference"]==0 and ablation["real_zero_difference"]>0,ablation
    if rank==0:
        proof={"passed":True,"step":a.steps,"global_batch":128,"world_size":8,"tactile":spec["tactile"],"state_dim":spec["state"],"action_dim":spec["action"]}
        if encoder:
            updates={k:float((v.detach().float().cpu()-before[k]).abs().max()) for k,v in encoder.state_dict().items()}
            assert max(gradients)>0 and max(updates.values())>0
            state={k:v.detach().cpu().clone() for k,v in encoder.state_dict().items()};torch.save(state,a.output/"tactile_encoder.pt")
            loaded=torch.load(a.output/"tactile_encoder.pt",weights_only=True);encoder.load_state_dict(loaded,strict=True)
            proof.update(encoder_updates=updates,encoder_roundtrip=True,tactile_ablation=ablation)
        weight=a.output/("checkpoints/weights/step_%06d.pt"%a.steps);assert weight.is_file()
        proof.update(weight=str(weight),weight_bytes=weight.stat().st_size);write(a.output/"result.json",proof)
    trainer.accelerator.wait_for_everyone()
if __name__=="__main__":main()
