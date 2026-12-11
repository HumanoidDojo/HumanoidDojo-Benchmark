"""Added point66 actual warm start/native loss/actions/backward, zero updates."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec)
    sys.modules[name]=value;spec.loader.exec_module(value);return value


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gradients(model):
    import torch
    rows={};missing=[]
    for name,value in model.named_parameters():
        if not value.requires_grad:continue
        if value.grad is None:missing.append(name);continue
        if not torch.isfinite(value.grad).all():raise ValueError('Nonfinite gradient: '+name)
        if 'tactile_' in name:rows[name]=float(value.grad.float().norm())
    return dict(new_module_gradients=rows,missing_trainable_gradients=missing,
        encoder_zero_gradient_expected_at_original_zero_gate=True,optimizer_created=False,optimizer_updates=0)


def setup_xr(a,worker,cfg,data):
    import torch
    entry,binding=worker.xr_setup(a.cpu_run,a.cpu_run/'source')
    import h01_data,h01_training
    dataset=h01_data.H01Dataset(cfg['datasets'],horizon=30,tactile=True,contract=cfg['tactile_contract'])
    samples=[];offset=0
    for contact,record in zip(data['contact_samples'],dataset.sources):
        samples.append(dataset[offset+contact['index']]);offset+=record['frames']
    model,loaded=entry.build(cfg)
    view=SimpleNamespace(state_dict=lambda:{key:value for key,value in model.state_dict().items()
        if not key.startswith(('stage2_model.tactile_encoder.','stage2_model.tactile_fusion.'))})
    verifier=module('original_point_xr_weight_audit',a.xr_audit)
    weights=Path(json.loads((a.cpu_run/'launch.json').read_text())['resources']['weights'])
    loading=verifier.audit_loaded_weights(view,h01_training,weights)
    model.float().to('cuda:0');head=model.stage2_model
    def batch(number):return {key:([value] if key=='task' else value.unsqueeze(0).to('cuda:0')) for key,value in samples[number].items()}
    def loss(number):
        model.train()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            value,parts=model(batch(number),noise=torch.randn((1,30,78),device='cuda:0'),time=torch.tensor([.5],device='cuda:0'))
        return value,parts
    def predict(number,mode):
        model.eval();b=batch(number);touch=b['tactile'].clone();present=b['tactile_present'].clone()
        if mode=='zero':touch.zero_()
        if mode=='masked':present.zero_()
        use,enabled=head.use_tactile,head.tactile_fusion.enabled
        head.use_tactile=mode!='no_tactile_base';head.tactile_fusion.enabled=mode!='zero_modulation'
        try:
            inference={key:value for key,value in b.items() if key not in ('action','action_mask','action_is_pad','tactile','tactile_present')}
            extra=dict(tactile=touch,tactile_present=present) if head.use_tactile else {}
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                images,masks=model.prepare_images(inference);tokens,tm=model.prepare_language(inference);state=model.prepare_state(inference)
                normalized=head.sample_actions_no_latent_token(images,masks,tokens,tm,state,noise=torch.randn((1,30,78),device='cuda:0'),**extra)
                return (normalized[0].float()*dataset.stats['action']['std'].to('cuda:0')+dataset.stats['action']['mean'].to('cuda:0')).cpu().numpy()
        finally:head.use_tactile=use;head.tactile_fusion.enabled=enabled
    return model,head,loss,predict,dict(base=loading,original_loading=loaded,binding=binding)


def setup_psi(a,worker,cfg,data):
    import numpy as np
    import torch
    from safetensors import safe_open
    Config,Trainer=worker.psi_setup(a.output,a.cpu_run/'source')
    cfg=copy.deepcopy(cfg);cfg['train']['output_dir']=str(a.output/'native');cfg['model']['pooled_cache_path']=str(a.output/'clip.pt')
    typed=Config.model_validate(cfg);trainer=Trainer(typed,torch.device('cuda:0'));trainer.init_models()
    if isinstance(getattr(trainer,'optimizer',None),torch.optim.Optimizer):raise ValueError('Optimizer created during no-update admission')
    model=trainer.model;weights=Path(json.loads((a.cpu_run/'launch.json').read_text())['resources']['weights'])
    with safe_open(str(weights/'model.safetensors'),framework='pt',device='cpu') as source:saved=set(source.keys())
    actual=model.vlm_model.state_dict();aliases=[]
    if 'lm_head.weight' not in saved and 'lm_head.weight' in actual:
        if model.vlm_model.lm_head.weight is not model.vlm_model.get_input_embeddings().weight:raise ValueError('Unrecorded independent VLM output tensor')
        aliases=['lm_head.weight']
    proxy=SimpleNamespace(model=SimpleNamespace(state_dict=lambda:{name:value for name,value in actual.items() if name not in aliases}))
    audit=module('original_foundation_tensor_audit',a.weight_audit).audit_weights(proxy,weights/'model.safetensors')
    audit['original_tied_output_aliases']=aliases
    model.to('cuda:0');head=model.action_header
    # Match the original from_pretrained inference tail; its scheduler is
    # separate from the training scheduler used by forward_and_loss.
    model.vlm_processor=trainer.vlm_processor;model.noise_scheduler=copy.deepcopy(trainer.noise_scheduler)
    model.action_horizon=30;model.action_dim=80;model.device='cuda:0'
    from psi.data.lerobot.compat import LeRobotDataset
    from psi.trainers.qwen3vl_mixin import PaddedCollatorForTogether
    from torchvision.transforms import v2
    collate=PaddedCollatorForTogether(trainer.tokenizer.model_max_length,trainer.tokenizer.pad_token_id)
    fields=[];samples=[]
    for contact,repo in zip(data['contact_samples'],typed.data.train_repo_ids):
        ds=LeRobotDataset(repo,root=Path(typed.data.root_dir)/repo,delta_timestamps=typed.data.transform.repack.delta_timestamps(30),video_backend='pyav')
        field=typed.data.transform.field(typed.data.transform.repack(ds[contact['index']],no_aug=True),no_aug=True)
        fields.append(field);samples.append(typed.data.transform.model(field,vlm_processor=trainer.vlm_processor,no_aug=True))
    def batch(number):
        value=collate([samples[number]]);value['instruction']=[samples[number]['instruction']]
        return {key:item.to('cuda:0') if torch.is_tensor(item) else item for key,item in value.items()}
    def loss(number):
        model.train();model.vlm_model.eval()
        with torch.autocast('cuda',dtype=torch.bfloat16):parts=trainer.forward_and_loss(model,batch(number))
        return parts['loss'],{key:float(value.detach()) if torch.is_tensor(value) and value.numel()==1 else value for key,value in parts.items()}
    transform=v2.Compose([typed.data.transform.model.resize(),typed.data.transform.model.center_crop()])
    def predict(number,mode):
        model.eval();field=fields[number];touch=torch.from_numpy(field['tactile'].copy())[None].to('cuda:0');present=torch.ones((1,2),dtype=torch.bool,device='cuda:0')
        if mode=='zero':touch.zero_()
        if mode=='masked':present.zero_()
        use,enabled=head.use_tactile,head.tactile_fusion.enabled
        head.use_tactile=mode!='no_tactile_base';head.tactile_fusion.enabled=mode!='zero_modulation'
        try:
            extra=dict(tactile=touch,tactile_present=present) if head.use_tactile else {}
            with torch.no_grad():normalized=model.predict_action(observations=[[transform(field['observations'][0])]],
                states=torch.from_numpy(field['states'])[None].to('cuda:0'),instructions=[field['instruction']],
                num_inference_steps=typed.model.eval_diffusion_steps,traj2ds=None,
                pooled_projections=trainer.compute_pooled_projections(batch(number)),**extra)
            complete=typed.data.transform.field.reverse_call(normalized.float().cpu().numpy()[0])
            if complete.shape!=(30,80):raise ValueError('Native head dimension changed')
            return np.asarray(complete[:,:78],np.float32) # Only the two declared masked padding coordinates.
        finally:head.use_tactile=use;head.tactile_fusion.enabled=enabled
    return model,head,loss,predict,dict(backbone=audit,head=json.loads((a.output/'pretrained-head-audit.json').read_text()),
        original_bf16_backbone_cast_preserved=True,inference_tail_fields_bound=True)


def child(a):
    import numpy as np
    import torch
    torch.set_num_threads(2);torch.cuda.set_device(0)
    cfg=json.loads((a.cpu_run/'native-config.json').read_text());data=json.loads((a.cpu_run/'data-preparation.json').read_text())
    accepted=json.loads((a.cpu_run/'cpu-validation.json').read_text())
    if not accepted['passed'] or accepted['optimizer_updates']!=0:raise ValueError('Successful prior CPU admission required')
    os.environ['RANK']='0';os.environ['DEX_RUN_STATUS_DIR']=str(a.output)
    sys.path.insert(0,str(a.cpu_run/'runtime'));worker=module('accepted_added_point_worker',a.cpu_run/'runtime/worker.py')
    torch.manual_seed(292285);torch.cuda.manual_seed_all(292285);random.seed(292285);np.random.seed(292285);started=time.monotonic()
    def forbidden(*args,**kwargs):raise ValueError('Optimizer construction forbidden in zero-update diagnostic')
    with patch.object(torch.optim.Optimizer,'__init__',forbidden):
        model,head,loss,predict,loading=setup_xr(a,worker,cfg,data) if a.model=='XR1' else setup_psi(a,worker,cfg,data)
    (a.output/'actual-pretrained-load.json').write_text(json.dumps(loading,indent=2)+'\n')
    print(json.dumps(dict(stage='actual_foundation_loaded',model=a.model)),flush=True)
    gate=head.tactile_fusion.cross_attn.out_proj
    if torch.count_nonzero(gate.weight) or torch.count_nonzero(gate.bias):raise ValueError('Original zero gate changed')
    versions={name:value._version for name,value in model.named_parameters()};enc=[];fusion=[]
    def encoder_hook(module,args):
        value=args[0].detach().float();enc.append(dict(shape=list(value.shape),sum=float(value.sum()),nonzero=int(value.count_nonzero()),sha256=hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()))
    def fusion_hook(module,args):fusion.append(dict(action_shape=list(args[0].shape),tokens_shape=list(args[1].shape),presence=args[2].detach().cpu().tolist(),enabled=module.enabled))
    head.tactile_encoder.register_forward_pre_hook(encoder_hook);head.tactile_fusion.register_forward_pre_hook(fusion_hook)
    rows=[];backward=None
    for index,contact in enumerate(data['contact_samples']):
        torch.manual_seed(292285+index);torch.cuda.manual_seed_all(292285+index);start_enc=len(enc);start_fusion=len(fusion)
        if index==0:
            value,parts=loss(index)
            if not torch.isfinite(value):raise ValueError('Nonfinite native loss')
            value.backward();backward=gradients(model);model.zero_grad(set_to_none=True)
        else:
            with torch.no_grad():value,parts=loss(index)
        if not torch.isfinite(value):raise ValueError('Nonfinite native loss')
        predictions={};details={}
        for mode in ('real','repeat','zero','masked','zero_modulation','no_tactile_base'):
            torch.manual_seed(92731);torch.cuda.manual_seed_all(92731);random.seed(92731);np.random.seed(92731)
            before_enc=len(enc);before_fusion=len(fusion);action=predict(index,mode)
            if action.shape!=(30,78) or not np.isfinite(action).all():raise ValueError('Invalid native physicalaction78')
            predictions[mode]=action;details[mode]=dict(shape=list(action.shape),finite=True,sha256=hashlib.sha256(action.tobytes()).hexdigest(),encoder_inputs=enc[before_enc:],fusion_inputs=fusion[before_fusion:])
        np.savez(a.output/(contact['task']+'-actions.npz'),**predictions)
        rows.append(dict(contact=contact,native_loss=float(value.detach()),loss_encoder_inputs=enc[start_enc:start_enc+1],loss_fusion_inputs=fusion[start_fusion:start_fusion+1],
            modes=details,real_mode_max_abs={mode:float(np.abs(predictions['real']-action).max()) for mode,action in predictions.items()},
            initial_zero_gate_no_tactile_value_effect_expected=True))
        print(json.dumps(dict(stage='native_loss_action_passed',model=a.model,task=contact['task'],loss=float(value.detach()))),flush=True)
    if versions!={name:value._version for name,value in model.named_parameters()}:raise ValueError('Model parameters changed without optimizer')
    if torch.count_nonzero(gate.weight):raise ValueError('Zero gate mutated')
    foreign={name:str(value.__file__) for name,value in sys.modules.items() if getattr(value,'__file__',None) and '/.venv' in str(value.__file__)}
    if foreign:raise ValueError('Foreign virtualenv imported')
    report=dict(passed=True,added_support=True,original_complete_gripper_baseline=False,model=a.model,loading=loading,cases=rows,backward=backward,
        parameter_versions_unchanged=True,original_zero_gate_remains_zero=True,optimizer_created=False,optimizer_updates=0,
        parameter_dtypes=sorted({str(value.dtype) for value in model.parameters()}),
        original_buffers={name:dict(dtype=str(value.dtype),shape=list(value.shape)) for name,value in model.named_buffers()},
        accepted_cpu_report_sha256=sha(a.cpu_run/'cpu-validation.json'),source_worker_sha256=sha(a.cpu_run/'runtime/worker.py'),verifier_sha256=sha(Path(__file__)),
        physical_gpu='3',cuda_device_count=torch.cuda.device_count(),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,elapsed_seconds=time.monotonic()-started,
        fresh_formal_training_passed=False,checkpoint_saved=False,checkpoint_reload_validated=False,scoring=False,hardware_connected=False,
        scope='Added point66 recipe: actual warmstart, four diagnostic native losses/actions and one native backward; no formal first batch or optimizer update, and no learned tactile-effect claim.')
    (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=['XR1','Psi0'],required=True)
    for name in ('cpu-run','output','xr-audit','weight-audit'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--child',action='store_true');p.add_argument('--plan-only',action='store_true');a=p.parse_args()
    launch=json.loads((a.cpu_run/'launch.json').read_text())
    if a.plan_only:
        print(json.dumps(dict(model=a.model,physical_gpu=3,cpu_admission=json.loads((a.cpu_run/'cpu-validation.json').read_text())['passed'],resources=launch['resources'],optimizer_updates=0)));raise SystemExit(0)
    if a.child:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='3':raise ValueError('Only assigned GPU3 may be visible')
        child(a)
    else:
        if a.output.exists():raise ValueError('Use a fresh independent output')
        used=subprocess.check_output(['nvidia-smi','--id=3','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if int(used.strip())>1024:raise ValueError('GPU3 occupied; no process stopped')
        a.output.mkdir(parents=True);prefix=Path(launch['env_prefix']);env=dict(os.environ)
        for key in list(env):
            if key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','LD_PRELOAD','RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT') or key.startswith('TORCHELASTIC_'):env.pop(key,None)
        env.update(CUDA_VISIBLE_DEVICES='3',CONDA_PREFIX=str(prefix),PATH=str(prefix/'bin')+':'+env.get('PATH',''),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',TORCH_HOME=str(a.output/'cache/torch'))
        command=[str(prefix/'bin/python'),'-B',str(Path(__file__).resolve()),*sys.argv[1:],'--child']
        with (a.output/'neural.log').open('w') as log:code=subprocess.call(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        (a.output/'exit.json').write_text(json.dumps(dict(returncode=code))+'\n');raise SystemExit(code)
