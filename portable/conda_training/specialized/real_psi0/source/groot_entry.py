"""Fresh native GR00T-N1.7 full tuning, effective global batch128, final export only."""
import argparse
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time

from cache_task_paths import video_view

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--group',required=True);parser.add_argument('--output',required=True,type=Path);parser.add_argument('--seed',type=int,required=True);args=parser.parse_args()
    job=Path(__file__).resolve().parent
    # PYTHONPATH does not execute the shared SDK's setuptools .pth hook.
    os.environ['SETUPTOOLS_USE_DISTUTILS']='local'
    import setuptools
    import distutils.ccompiler
    from runtime_settings import benchmark_only,training_steps
    steps=training_steps()
    import torch
    from transformers import TrainerCallback
    import gr00t.experiment.experiment as experiment
    out=args.output;started=time.monotonic()
    class Progress(TrainerCallback):
        def on_log(self,training_args,state,control,logs=None,**kwargs):
            if state.is_world_process_zero and logs and 'loss' in logs:
                loss=float(logs['loss'])
                if not math.isfinite(loss):raise FloatingPointError('Nonfinite GR00T loss')
                from datetime import datetime,timezone
                print('TRAIN_PROGRESS '+json.dumps(dict(step=state.global_step,loss=loss,time=datetime.now(timezone.utc).isoformat(),elapsed_training_seconds=time.monotonic()-started)),flush=True)
    class FinalTrainer(experiment.Gr00tTrainer):
        def add_callback(self,callback):
            if getattr(callback,'__name__',type(callback).__name__)=='CheckpointFormatCallback':return
            return super().add_callback(callback)
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            assert self.args.per_device_train_batch_size*self.args.gradient_accumulation_steps*self.args.world_size==128
            assert self.args.dataloader_num_workers==4 and self.args.max_steps==steps
            self.add_callback(Progress())
        def _save_checkpoint(self,*a,**kw):return
        def save_model(self,*a,**kw):
            if benchmark_only() or self.state.global_step!=40000:return
            target=out/'final_model';super().save_model(str(target))
            if self.args.should_save:
                self.train_dataset.processor.save_pretrained(target)
                (target/'integrity.json').write_text(json.dumps(dict(step=40000,global_batch=128,resume_state_saved=False))+'\n')
    experiment.Gr00tTrainer=FinalTrainer
    native=experiment.run
    def configured(config):
        assert all(getattr(config.model,key) for key in ('tune_llm','tune_visual','tune_projector','tune_diffusion_model'))
        config.data.seed=args.seed;config.data.override_pretraining_statistics=True
        config.data.modality_configs={'unitree_g1_sonic':config.data.modality_configs['unitree_g1_sonic']}
        config.training.logging_steps=10;config.training.lr_scheduler_type='cosine';config.training.save_only_model=True
        config.training.resume_from_checkpoint=False;config.training.bf16=True;config.training.fp16=False;config.training.use_ddp=False
        return native(config)
    experiment.run=configured
    launch=Path('/gaozt-test1/guoerxin/guobench/Isaac-GR00T/gr00t/experiment/launch_finetune.py')
    sys.argv=[str(launch),'--base-model-path',str(job/'assets/gr00t'/args.group/'initial_model'),'--dataset-path',str(video_view(job/'data/gr00t'/args.group)),
        '--embodiment-tag','UNITREE_G1_SONIC','--num-gpus','8','--tune-llm','--tune-visual','--tune-projector','--tune-diffusion-model',
        '--global-batch-size','32','--gradient-accumulation-steps','4','--learning-rate','1e-4','--warmup-ratio','0.05','--weight-decay','1e-5',
        '--max-steps',str(steps),'--save-steps','40000','--save-total-limit','1','--episode-sampling-rate','1.0','--ds-weights-alpha','0',
        '--dataloader-num-workers','4','--no-use-wandb','--output-dir',str(out)]
    runpy.run_path(str(launch),run_name='__main__')
if __name__=='__main__':main()
