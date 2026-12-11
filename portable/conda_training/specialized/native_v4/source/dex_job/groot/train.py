"""Native GR00T N1.7 full tuning with indexed all-task current-frame inputs."""
from pathlib import Path
from collections import OrderedDict
import argparse,copy,json,math,os,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from common import BASE,JOB,specification,read,write
from inputs import Frames
from progress import Progress
from sampling import BalancedSampler,DeterministicDataset
OLD=BASE/"jobs/oden_wuji104_newstore50_groot17_40k_20261129_8gpu"
sys.path[:0]=[str(Path(__file__).resolve().parent),str(OLD/"code")]
os.environ["SETUPTOOLS_USE_DISTUTILS"]="local"
import setuptools
import numpy as np,torch
from PIL import Image
from transformers import TrainerCallback,TrainingArguments,set_seed
from gr00t.configs.base_config import get_default_config
from gr00t.model import MODEL_REGISTRY
from gr00t.experiment.trainer import Gr00tTrainer
from gr00t.data.types import ActionConfig,ActionFormat,ActionRepresentation,ActionType,ModalityConfig
from gr00t.data.dataset.lerobot_episode_loader import LANG_KEYS
from tactile_extension import install_tactile_head

class Dataset(torch.utils.data.Dataset):
    def __init__(self,single,spec):
        self.single=single;self.spec=spec;self.frames=Frames(spec["view"]);self.cache=OrderedDict();self.processor=single.processor
        self.valid_lengths=np.asarray([single.get_effective_episode_length(i) for i in range(len(self.frames.episodes))],dtype=np.int64)
        self.valid_ends=np.cumsum(self.valid_lengths);self.valid_starts=self.valid_ends-self.valid_lengths
        assert np.all(self.valid_lengths>0)
    def __len__(self):return int(self.valid_ends[-1])
    def locate(self,index):
        ep=int(np.searchsorted(self.valid_ends,index,side="right"));return ep,int(index-self.valid_starts[ep])
    def index_for_raw(self,index):
        ep,frame=self.frames.locate(index);assert frame<self.valid_lengths[ep]
        return int(self.valid_starts[ep]+frame)
    def episode(self,index):
        if index not in self.cache:
            loader=self.single.episode_loader;df=loader._load_parquet_data(index)
            for key in self.single.modality_configs["language"].modality_keys:
                if key in LANG_KEYS:df["language."+key]=loader.create_language_from_meta(loader.episodes_metadata[index],len(df),key)
            df["video.ego_view"]=[None]*len(df);self.cache[index]=df
            while len(self.cache)>8:self.cache.popitem(last=False)
        self.cache.move_to_end(index);return self.cache[index]
    def __getitem__(self,index):
        ep,frame=self.locate(index);df=self.episode(ep)
        df.at[frame,"video.ego_view"]=Image.fromarray(self.frames.image(ep,frame))
        try:native=self.single.get_datapoint(df,frame)
        finally:df.at[frame,"video.ego_view"]=None
        tactile=np.array(self.frames.array(ep,"tactile")[frame],copy=True) if self.spec["tactile"] else None
        return native,tactile
    def __getstate__(self):
        value=self.__dict__.copy();value["cache"]=OrderedDict();return value

class Collator:
    def __init__(self,native,tactile):self.native=native;self.tactile=tactile
    def __call__(self,examples):
        batch=self.native([x[0] for x in examples])
        if self.tactile:
            batch["inputs"]["tactile"]=torch.from_numpy(np.stack([x[1] for x in examples]))
            batch["inputs"]["tactile_present"]=torch.ones((len(examples),2),dtype=torch.bool)
        return batch

def build_config(spec,output):
    c=get_default_config().load_dict({"data":{"download_cache":False,"datasets":[{"dataset_paths":[spec["view"]],"mix_ratio":1.0,"embodiment_tag":"new_embodiment"}]}})
    c.load_config_path=None;m=c.model
    m.tune_llm=False;m.tune_visual=False;m.tune_projector=True;m.tune_diffusion_model=True;m.tune_vlln=True;m.tune_top_llm_layers=0
    m.action_horizon=64;m.max_state_dim=m.max_action_dim=132
    c.training.output_dir=str(output);c.training.start_from_checkpoint=str(BASE/"models/GR00T-N1.7-3B")
    c.training.num_gpus=8;c.training.global_batch_size=32;c.training.max_steps=40000
    c.training.learning_rate=1e-4;c.training.warmup_ratio=.05;c.training.weight_decay=1e-5
    c.training.transformers_local_files_only=True;c.training.transformers_trust_remote_code=False;c.training.use_wandb=False
    c.data.seed=spec["seed"];c.data.shard_size=1024;c.data.episode_sampling_rate=1.0;c.data.override_pretraining_statistics=True
    mod=read(Path(spec["view"])/"meta/modality.json")
    modalities={"video":ModalityConfig(delta_indices=[0],modality_keys=["ego_view"]),"state":ModalityConfig(delta_indices=[0],modality_keys=list(mod["state"])),"action":ModalityConfig(delta_indices=list(range(64)),modality_keys=list(mod["action"]),action_configs=[ActionConfig(rep=ActionRepresentation.ABSOLUTE,type=ActionType.NON_EEF,format=ActionFormat.DEFAULT) for _ in mod["action"]]),"language":ModalityConfig(delta_indices=[0],modality_keys=["annotation.human.task_description"])}
    from gr00t.configs.data.embodiment_configs import register_modality_config
    from gr00t.data.embodiment_tags import EmbodimentTag
    register_modality_config(modalities,embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
    c.data.modality_configs={"new_embodiment":modalities};return c

def main():
    p=argparse.ArgumentParser();p.add_argument("--group",required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--steps",type=int,required=True);p.add_argument("--resume");p.add_argument("--checkpoint-every",type=int,default=5000);a=p.parse_args()
    spec=specification("GR00T",a.group);set_seed(spec["seed"]);torch.set_num_threads(2)
    rank=int(os.environ.get("RANK",0));torch.cuda.set_device(int(os.environ.get("LOCAL_RANK",0)))
    torch.distributed.init_process_group("nccl")
    import shutil
    private_view=a.output/"input_view"
    if rank==0:
        private_view.mkdir(exist_ok=True)
        shutil.copytree(Path(spec["view"])/"meta",private_view/"meta",dirs_exist_ok=True)
        for name in ["data","videos"]:
            if not (private_view/name).exists():(private_view/name).symlink_to(Path(spec["view"])/name,target_is_directory=True)
    torch.distributed.barrier()
    c=build_config(spec,a.output)
    c.data.datasets[0].dataset_paths=[str(private_view)]
    if rank==0:c.save(a.output/"effective_config.yaml")
    pipeline_dir=a.output/"pipeline";pipeline_dir.mkdir(exist_ok=True)
    pipeline=MODEL_REGISTRY.get(type(c.model))(c,pipeline_dir);pipeline.setup()
    model=pipeline.return_model();encoder=install_tactile_head(model) if spec["tactile"] else None
    native,_=pipeline.return_dataset();single=native.datasets[0]
    dataset=Dataset(single,spec);collator=Collator(pipeline.return_collator(),spec["tactile"])
    monitor=Progress(a.output,a.steps,"GR00T",a.group);grads=[]
    details={"passed":False,"global_batch":128,"world_size":8,"micro_batch":4,"gradient_accumulation":4,"scope":"frozen_visual_llm_train_action_encoder_fusion","horizon":64,"tactile":spec["tactile"]}
    class Health(TrainerCallback):
        def on_train_begin(self,args,state,control,model=None,optimizer=None,**kw):
            assert args.world_size==8 and args.per_device_train_batch_size*args.gradient_accumulation_steps*args.world_size==128
            assert not any(p.requires_grad for p in model.backbone.parameters())
            if encoder:
                self.before={k:v.detach().float().cpu().clone() for k,v in encoder.state_dict().items()}
                from deepspeed.utils import safe_get_full_fp32_param
                master=safe_get_full_fp32_param(encoder.shared_cnn[0].weight)
                self.master_before=master.detach().float().cpu().clone() if master is not None else None
                def hook(g):
                    value=float(g.detach().float().norm());assert math.isfinite(value);grads.append(value);return g
                encoder.shared_cnn[0].weight.register_hook(hook)
        def on_log(self,args,state,control,logs=None,**kw):
            if state.is_world_process_zero and logs and "loss" in logs:monitor.update(state.global_step,logs["loss"])
        def on_step_end(self,args,state,control,**kw):
            if state.global_step>=a.steps:control.should_training_stop=True
        def on_save(self,args,state,control,**kw):
            torch.distributed.barrier()
            if state.is_world_process_zero:
                from checkpoint_support import publish_checkpoint
                publish_checkpoint(a.output/("checkpoint-%d"%state.global_step),state.global_step,spec)
            torch.distributed.barrier()
        def on_train_end(self,args,state,control,**kw):
            assert state.global_step==a.steps
            if encoder:
                changes={k:float((v.detach().float().cpu()-self.before[k]).abs().max()) for k,v in encoder.state_dict().items()}
                from deepspeed.utils import safe_get_full_fp32_param
                master=safe_get_full_fp32_param(encoder.shared_cnn[0].weight)
                master_change=float((master.detach().float().cpu()-self.master_before).abs().max()) if master is not None and self.master_before is not None else None
                details["encoder_gradient_norm_max"]=max(grads)
                details["first_cnn_fp32_master_change"]=master_change
                write(a.output/("tactile_numeric_audit_rank%d.json"%rank),{"bf16_visible_updates":changes,"first_cnn_fp32_master_change":master_change,"first_cnn_gradient_norm_max":max(grads),"native_precision_preserved":True})
                assert max(grads)>0 and max(changes.values())>0
                details["encoder_updates"]=changes
            details.update(passed=True,step=state.global_step)
    ds={"train_batch_size":128,"train_micro_batch_size_per_gpu":4,"gradient_accumulation_steps":4,"bf16":{"enabled":True},"fp16":{"enabled":False},"zero_optimization":{"stage":2,"overlap_comm":True,"contiguous_gradients":True},"gradient_clipping":c.training.max_grad_norm,"zero_allow_untested_optimizer":True}
    args=TrainingArguments(output_dir=str(a.output),max_steps=40000,per_device_train_batch_size=4,gradient_accumulation_steps=4,learning_rate=1e-4,lr_scheduler_type="cosine",weight_decay=1e-5,warmup_ratio=.05,max_grad_norm=c.training.max_grad_norm,logging_steps=10,save_strategy="steps",save_steps=a.checkpoint_every,save_total_limit=None,save_only_model=False,bf16=True,tf32=True,gradient_checkpointing=False,optim="adamw_torch",dataloader_num_workers=4,dataloader_prefetch_factor=2,dataloader_persistent_workers=True,report_to="none",seed=spec["seed"],remove_unused_columns=False,deepspeed=ds,disable_tqdm=True)
    class AuditedTrainer(Gr00tTrainer):
        def get_train_dataloader(self):
            if self.state.global_step == 0:
                return super().get_train_dataloader()
            # The v4 map dataset resumes by the saved batch cursor, not the
            # upstream iterable-buffer reseeding API. Keep native loader options.
            self.args.ignore_data_skip = False
            collator = self._get_collator_with_removed_columns(self.data_collator, description="training")
            options = dict(batch_size=self._train_batch_size, collate_fn=collator,
                           num_workers=self.args.dataloader_num_workers,
                           pin_memory=self.args.dataloader_pin_memory,
                           persistent_workers=self.args.dataloader_num_workers > 0)
            if self.args.dataloader_num_workers > 0:
                options["multiprocessing_context"] = self.multiprocessing_context
            return torch.utils.data.DataLoader(self.train_dataset, **options)

        def _get_train_sampler(self,train_dataset=None):
            return BalancedSampler(dataset,spec["seed"],global_batch=128,micro_batch=4)

        def create_optimizer(self):
            result=super().create_optimizer()
            ids={id(p) for group in self.optimizer.param_groups for p in group["params"]}
            trainable=[(n,p) for n,p in self.model.named_parameters() if p.requires_grad]
            assert all(id(param) in ids for name,param in trainable)
            if self.is_world_process_zero():
                write(a.output/"optimizer_coverage.json",{"passed":True,"trainable_parameters":sum(p.numel() for n,p in trainable),"tactile_parameters_in_optimizer":all(id(p) in ids for p in encoder.parameters()) if encoder else None})
            return result
    trainer=AuditedTrainer(model=model,args=args,train_dataset=DeterministicDataset(dataset,spec["seed"]),data_collator=collator,callbacks=[Health()])
    trainer.train(resume_from_checkpoint=a.resume)
    if spec["tactile"] and a.steps<=100:
        examples=[]
        from inputs import contact_positions
        positions=[dataset.index_for_raw(i) for i in contact_positions(dataset.frames,tail=63)]
        for i in range(4):examples.append(dataset[positions[i%len(positions)]])
        batch=trainer._prepare_inputs(collator(examples))["inputs"]
        model.eval();predictions={}
        for mode in ["real","repeat","zero","masked","masked_zero"]:
            inp=copy.deepcopy(batch)
            if mode in ["zero","masked_zero"]:inp["tactile"].zero_()
            if mode in ["masked","masked_zero"]:inp["tactile_present"].zero_()
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                torch.manual_seed(92731);out=model(inputs=inp)
            predictions[mode]=out["loss"].detach().float()
        assert torch.equal(predictions["real"],predictions["repeat"])
        assert torch.equal(predictions["masked"],predictions["masked_zero"])
        assert float((predictions["real"]-predictions["zero"]).abs())>0
        details["tactile_ablation"]={k:float(v) for k,v in predictions.items()}
    target=a.output/"final_model";trainer.save_model(str(target))
    if trainer.is_world_process_zero():
        pipeline.return_processor().save_pretrained(target)
        if encoder:
            state={k:v.detach().cpu().clone() for k,v in encoder.state_dict().items()};torch.save(state,target/"tactile_encoder.pt")
            encoder.load_state_dict(torch.load(target/"tactile_encoder.pt",weights_only=True),strict=True)
            details["encoder_roundtrip"]=True
        write(target/"adapter_config.json",spec);write(a.output/"result.json",details)
    torch.distributed.barrier()
if __name__=="__main__":main()
