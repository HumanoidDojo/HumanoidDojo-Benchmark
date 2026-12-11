"""Native FastWAM action-only inference; no network or robot control interface."""
from pathlib import Path
import hashlib,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent


class FastWAMPolicy:
    horizon=32
    def __init__(self):
        import torch
        from omegaconf import OmegaConf
        from torchvision.transforms import Resize
        sys.path.insert(0,str(ROOT/'source/src'))
        from fastwam.models.wan22.fastwam import FastWAM
        from fastwam.datasets.lerobot.utils.normalizer import LinearNormalizer,load_dataset_stats_from_json
        self.torch=torch;torch.set_num_threads(4)
        cfg=OmegaConf.load(ROOT/'model/effective_config.yaml')
        m=OmegaConf.to_container(cfg.model,resolve=True)
        original=torch.nn.Module.load_state_dict
        def strict_load(module,state_dict,strict=True,**kwargs):
            return original(module,state_dict,strict=True,**kwargs)
        # Require the native VAE converter to account for every saved tensor too.
        torch.nn.Module.load_state_dict=strict_load
        try:
            self.model=FastWAM.from_wan22_pretrained(device='cuda',torch_dtype=torch.bfloat16,model_id=str(ROOT.parent/'realrobot_fastwam_machingV2_40000_20261206/assets'),tokenizer_model_id=str(ROOT.parent/'realrobot_fastwam_machingV2_40000_20261206/assets'),load_text_encoder=False,redirect_common_files=False,tokenizer_max_len=128,proprio_dim=46,video_dit_config=m['video_dit_config'],action_dit_config=m['action_dit_config'],skip_dit_load_from_pretrain=True,mot_checkpoint_mixed_attn=False,video_train_shift=5.,video_infer_shift=5.,video_num_train_timesteps=1000,action_train_shift=5.,action_infer_shift=5.,action_num_train_timesteps=1000,loss_lambda_video=1.,loss_lambda_action=1.)
        finally:torch.nn.Module.load_state_dict=original
        if cfg.data.train.use_tactile is not True:raise ValueError('Expected tactile training recipe')
        # Install the exact saved training encoder and post-DiT residual before
        # strict loading. Native cached action inference passes through this head.
        sys.path.insert(0,str(ROOT/'model/runtime_contract/common'))
        from tactile_token_encoder import TactileTokenEncoder
        from bench2dex_fusion import Bench2DexPostFusion
        width=self.model.action_expert.hidden_dim
        self.model.dit.add_module('tactile_encoder',TactileTokenEncoder(num_sites=2,output_dim=width,grid_size=2).to(device='cuda',dtype=torch.bfloat16))
        self.model.dit.add_module('tactile_fusion',Bench2DexPostFusion(width,width).to(device='cuda',dtype=torch.bfloat16))
        self.tactile_context=None
        def fuse(module,args):
            if self.tactile_context is None:raise RuntimeError('Missing synchronized tactile context')
            return (self.model.dit.tactile_fusion(args[0],*self.tactile_context),*args[1:])
        self.model.action_expert.head.register_forward_pre_hook(fuse)
        payload=torch.load(ROOT/'model/checkpoints/weights/step_040000.pt',map_location='cpu',mmap=True,weights_only=True)
        assert payload['step']==40000
        self.model.mot.load_state_dict(payload['mot'],strict=True)
        self.model.proprio_encoder.load_state_dict(payload['proprio_encoder'],strict=True)
        del payload
        self.model.eval()
        stats=load_dataset_stats_from_json(str(ROOT/'model/dataset_stats.json'))
        self.norm=LinearNormalizer(shape_meta=OmegaConf.to_container(cfg.data.train.shape_meta,resolve=True),use_stepwise_action_norm=False,default_mode='min/max',exception_mode=None,stats=stats)
        self.resize=Resize((224,224),antialias=True)
        prompts=[json.loads(s)['task'] for s in (ROOT/'model/input_meta/tasks.jsonl').read_text().splitlines() if s.strip()]
        assert prompts[3]==json.loads((ROOT/'tasks.json').read_text())['R06']['prompt']
        self.contexts=[]
        for prompt in prompts:
            native_prompt="A video recorded from a robot's point of view executing the following instruction: "+prompt
            filename=hashlib.sha256(native_prompt.encode()).hexdigest()+'.t5_len128.wan22ti2v5b.pt'
            text=torch.load(ROOT/'text'/filename,map_location='cpu',weights_only=True)
            context=text['context'].clone();mask=text['mask'].bool()
            context[~mask]=0.;mask=torch.ones_like(mask)
            self.contexts.append((context.to('cuda',dtype=torch.bfloat16),mask.to('cuda')))
        self.steps=int(cfg.eval_num_inference_steps)
        self.metadata=dict(model='FastWAM Dex3 with TAC',step=40000,state_dim=46,action_dim=78,horizon=32,precision='bfloat16',flow_steps=self.steps,mode='native_infer_action',video_generation=False,text_context='server training cache, zero padded and full mask as in training',attention='torch_sdpa',compile=False,strict_weight_load=True)
        self.metadata.update(tactile_shape=[2,1,3,11],tactile_tokens=8,tactile_fusion='Bench2Dex post-DiT residual',tactile_normalization='already normalized FP32; no additional scaling')

    def infer(self,rgb,state,task,tactile):
        torch=self.torch
        tactile=np.asarray(tactile)
        if tactile.shape!=(2,1,3,11) or tactile.dtype!=np.float32 or not np.isfinite(tactile).all() or tactile.min()<0 or tactile.max()>1:
            raise ValueError('Expected synchronized normalized FP32 tactile [2,1,3,11]')
        image=self.resize(torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float()/255.)*2.-1.
        proprio=self.norm.normalizers['state']['default'].forward(torch.from_numpy(state))
        context,mask=self.contexts[task]
        with torch.inference_mode():
            touch=torch.from_numpy(tactile[None]).to('cuda')
            self.tactile_context=(self.model.dit.tactile_encoder(touch),torch.ones((1,2),dtype=torch.bool,device='cuda'))
            before=self.model.dit.tactile_fusion.calls
            try:
                out=self.model.infer_action(prompt=None,input_image=image,action_horizon=32,proprio=proprio,context=context,context_mask=mask,num_inference_steps=self.steps,seed=None,rand_device='cpu',tiled=False)['action']
                if self.model.dit.tactile_fusion.calls-before!=self.steps:raise RuntimeError('Tactile fusion was not applied in every denoising step')
            finally:self.tactile_context=None
        return self.norm.normalizers['action']['default'].backward(out).numpy().astype(np.float32)


def main():
    import argparse,time
    from common import atomic_npz,write_json,validate_observation
    from trial_plan import seed_generators
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    args=p.parse_args()
    start=time.monotonic();policy=FastWAMPolicy()
    write_json(args.run/'policy_ready.json',dict(**policy.metadata,load_seconds=time.monotonic()-start,tactile=True))
    last=None;stamp=None;seeded_epoch=None
    while not (args.run/'stop').exists():
        path=args.run/'observation.npz'
        if not path.exists():time.sleep(.01);continue
        current=path.stat().st_mtime_ns
        if stamp==current:time.sleep(.002);continue
        with np.load(path,allow_pickle=False) as z:
            epoch=str(z['epoch']);ident=int(z['request_id']);frame=int(z['frame'])
            rgb=z['rgb'].copy();state=z['state'].copy()
            tactile=z['tactile'].copy()
            seed=int(z['seed']) if 'seed' in z else None
            camera_s=float(z['camera_s']) if 'camera_s' in z else 0.
        stamp=current
        if (epoch,ident)==last:continue
        validate_observation(rgb,state)
        if ident<0:
            policy.infer(rgb,state,3,tactile)
            last=(epoch,ident);continue
        if epoch!=seeded_epoch:
            if seed is None:raise ValueError('Explicit trial seed required')
            seed_generators(seed,policy.torch);seeded_epoch=epoch
        started=time.monotonic();action=policy.infer(rgb,state,3,tactile)
        elapsed=time.monotonic()-started
        if action.shape!=(32,78) or not np.isfinite(action).all():raise ValueError('Invalid native prediction')
        atomic_npz(args.run/'prediction.npz',epoch=epoch,request_id=ident,frame=frame,action=action,inference_s=elapsed,camera_s=camera_s)
        print(json.dumps(dict(epoch=epoch,request_id=ident,frame=frame,inference_s=elapsed,tactile_input=True,tactile_max=float(tactile.max()),tactile_nonzero=int(np.count_nonzero(tactile)))),flush=True)
        last=(epoch,ident)


if __name__=='__main__':main()
