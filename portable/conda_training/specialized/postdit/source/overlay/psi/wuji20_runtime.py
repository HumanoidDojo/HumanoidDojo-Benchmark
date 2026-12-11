"""Isolated Psi0/Wuji20 warm start, finite-gradient checks, and progress reports."""
from pathlib import Path
import json,math,inspect,textwrap,os,time
import torch
JOB=Path(__file__).resolve().parent
REPORT_ROOT=Path(os.environ.get('DEX_RUN_STATUS_DIR',str(JOB)))
_APPLIED=False

def report(rank, **updates):
    p=REPORT_ROOT/'reports'/f'rank_{rank}.json';p.parent.mkdir(exist_ok=True,parents=True)
    d=json.loads(p.read_text()) if p.exists() else {}
    d.update(updates,rank=rank,updated_unix=time.time())
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));t.replace(p)

def worker_init(worker_id):
    apply()
    from psi.trainers.trainer import worker_init_fn
    worker_init_fn(worker_id)

def apply():
    global _APPLIED
    if _APPLIED:return
    from psi.trainers.finetune import FinetuneTrainer
    import psi.trainers.finetune as ft
    import psi.trainers.trainer as tr
    import psi.config.transform as transforms
    from safetensors.torch import load_file
    tr.should_save_training_checkpoint=lambda step,interval,total:step==5 or step%interval==0 or step==total
    source=textwrap.dedent(inspect.getsource(transforms.Psi0ModelTransform.__call__))
    needle='self.color_jitter() if do_img_aug else v2.Identity(),'
    assert source.count(needle)==1
    source=source.replace(needle,needle+'\n        self.gaussian_noise if do_img_aug else v2.Identity(),')
    ns={};exec(compile(source,'<wuji20_image_augmentation>','exec'),transforms.__dict__,ns)
    transforms.Psi0ModelTransform.__call__=ns['__call__']
    source=textwrap.dedent(inspect.getsource(FinetuneTrainer.create_dataloaders))
    assert 'else 12' in source and 'else 4' in source
    source=source.replace('else 12','else self.train_cfg.num_workers').replace('else 4','else 2')
    ns={};exec(compile(source,'<wuji20_workers>','exec'),ft.__dict__,ns)
    FinetuneTrainer.create_dataloaders=ns['create_dataloaders'];ft.worker_init_fn=worker_init
    original_init=FinetuneTrainer.init_models
    def init_models(self):
        path=self.model_cfg.pretrained_action_header_path
        assert path and self.model_cfg.action_dim==104 and self.model_cfg.odim==72
        assert self.model_cfg.action_chunk_size==64
        self.model_cfg.pretrained_action_header_path=None
        try:original_init(self)
        finally:self.model_cfg.pretrained_action_header_path=path
        old=load_file(str(Path(path)/'action_header.safetensors'))
        current=self.model.action_header.state_dict()
        adapted={};methods={}
        reset={'obs_proj._obs_proc.1.weight','obs_proj._obs_proc.1.bias'}
        for key,new in current.items():
            if key in reset:
                adapted[key]=new;methods[key]='fresh 72D state projection: legacy state order differs';continue
            if key not in old:
                assert key=='state_null' or key.startswith('tactile_encoder.'),key
                adapted[key]=new;methods[key]='new tactile encoder or optional state-null parameter';continue
            prev=old[key]
            if prev.shape==new.shape:
                adapted[key]=prev;continue
            value=new.clone()
            if key=='action_proj_in.ac_proj.0.weight':
                assert tuple(prev.shape)==(80,80) and tuple(new.shape)==(104,104)
                value[:80,:64]=prev[:,:64]
            elif key=='action_proj_in.ac_proj.0.bias':value[:80]=prev
            elif key=='action_proj_in.ac_proj.2.weight':value[:,:80]=prev
            elif key in ('action_proj_out.linear.weight','action_proj_out.linear.bias'):value[:64]=prev[:64]
            elif key=='action_proj_in.dec_pos':
                value=torch.nn.functional.interpolate(prev.T[None].float(),size=64,mode='linear',align_corners=True)[0].T.to(new.dtype)
            elif key.endswith(('norm1_obs.linear.weight','norm1_obs.linear.bias')) and prev.shape[0]==3*new.shape[0]:
                d=new.shape[0]//2;value=torch.cat([prev[d:2*d],prev[:d]],0)
            else:raise RuntimeError(f'Unreviewed weight mismatch: {key}: {prev.shape} -> {new.shape}')
            adapted[key]=value;methods[key]=f'adapted {list(prev.shape)} -> {list(new.shape)}'
        assert set(old)-set(current)==set(),set(old)-set(current)
        self.model.action_header.load_state_dict(adapted,strict=True)
        assert torch.equal(self.model.action_header.action_proj_out.linear.weight[:64].cpu(),old['action_proj_out.linear.weight'][:64])
        assert all(not p.requires_grad for p in self.model.vlm_model.parameters())
        if os.environ.get("PSI_SMOKE")!="1":
            assert self.global_train_batch_size==128 and self.world_size==8
        assert self.gradient_accumulation_steps==1
        trainable=[(n,p) for n,p in self.model.named_parameters() if p.requires_grad]
        assert all(n.startswith('action_header.') for n,p in trainable)
        audit=dict(base=str(path),trainable_parameters=sum(p.numel() for _,p in trainable),trainable_scope='action_header',world_size=self.world_size,global_batch=self.global_train_batch_size,state_dim=72,action_dim=104,horizon=64,adaptations=methods,exact_tensors=len(current)-len(methods),total_tensors=len(current),sonic_output_rows_equal=True)
        report(int(os.environ.get('RANK','0')),status='initialized',error=None,latest_step=0,target_steps=40000,model=audit)
        if int(os.environ.get('RANK','0'))==0:(REPORT_ROOT/'adaptation_audit.json').write_text(json.dumps(audit,indent=2))
    FinetuneTrainer.init_models=init_models
    original_opt=FinetuneTrainer.create_optimizers
    def optimizer(self):
        opt=original_opt(self)
        assert not opt.state and len(opt.param_groups)==1 and opt.param_groups[0]['group_name']=='action_header'
        return opt
    FinetuneTrainer.create_optimizers=optimizer
    original_train=FinetuneTrainer.set_train
    def set_train(self):
        original_train(self);self.unwrap_model().vlm_model.eval()
    FinetuneTrainer.set_train=set_train
    def skip(self,norm):
        if norm is not None and not math.isfinite(float(norm)):raise FloatingPointError(f'Nonfinite gradient at {self.global_step}')
        return False
    FinetuneTrainer.should_skip_step=skip
    original_clip=FinetuneTrainer.clip_grad_norms
    def clip(self):
        if self.global_step<3:
            head=self.unwrap_model().action_header
            grads={}
            for label,g in [('body',head.action_proj_out.linear.weight.grad[:64]),('left_wuji20',head.action_proj_out.linear.weight.grad[64:84]),('right_wuji20',head.action_proj_out.linear.weight.grad[84:104]),('state',head.obs_proj._obs_proc[1].weight.grad),*([('tactile',head.tactile_encoder.shared_cnn[0].weight.grad)] if head.use_tactile else [])]:
                assert torch.isfinite(g).all(),label
                norm=float(g.float().norm())
                # The zero post-DiT projection gates encoder gradients until a nonzero-LR update.
                first_postdit_tactile = label=='tactile' and hasattr(head,'tactile_fusion') and not bool(torch.count_nonzero(head.tactile_fusion.cross_attn.out_proj.weight))
                if first_postdit_tactile:
                    assert norm==0,label
                    fusion_grad=head.tactile_fusion.cross_attn.out_proj.weight.grad
                    assert fusion_grad is not None and torch.isfinite(fusion_grad).all()
                    assert float(fusion_grad.float().norm())>0,'post_dit_fusion'
                else:
                    assert norm>0,label
                grads[label]=norm
            report(int(os.environ.get('RANK','0')),gradients=grads)
        return original_clip(self)
    FinetuneTrainer.clip_grad_norms=clip
    original_step=FinetuneTrainer.training_step
    def step(self,batch):
        assert batch['actions'].shape[-2:]==(64,104)
        result=original_step(self,batch)
        completed=self.global_step+1
        if completed<=5 or completed%10==0:
            metrics={k:float(v) for k,v in result[1].items() if isinstance(v,(float,int)) or torch.is_tensor(v) and v.numel()==1}
            assert all(math.isfinite(v) for v in metrics.values()),metrics
            report(int(os.environ.get('RANK','0')),status='training',latest_step=completed,metrics=metrics,peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
        return result
    FinetuneTrainer.training_step=step
    _APPLIED=True
