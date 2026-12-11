"""Native FastWAM run loader: complete MoT/proprio weights and real actual step."""
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent


def _module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def strict_weights(model,payload):
    """Every saved/expected native trainable tensor must be accounted for."""
    import torch
    if set(payload)!={'mot','proprio_encoder','step','torch_dtype'}:raise ValueError('Complete native MoT/proprio checkpoint is required')
    count=elements=casts=0
    for section,module in [('mot',model.mot),('proprio_encoder',model.proprio_encoder)]:
        saved=payload[section];current=module.state_dict()
        if set(saved)!=set(current):raise ValueError('Native '+section+' keys differ')
        for name,value in saved.items():
            if value.shape!=current[name].shape or not torch.isfinite(value).all():raise ValueError('Native saved tensor invalid: '+section+'.'+name)
        module.load_state_dict(saved,strict=True);current=module.state_dict()
        for name,value in saved.items():
            if not torch.equal(current[name].cpu(),value.to(current[name].dtype)):raise ValueError('Native saved tensor values differ: '+name)
            count+=1;elements+=value.numel();casts+=int(current[name].dtype!=value.dtype)
    return dict(strict=True,all_expected_keys_loaded=True,all_saved_values_after_original_cast_exact=True,
        tensors=count,parameter_elements=elements,original_constructor_cast_tensors=casts,
        missing_keys=[],unexpected_keys=[],optimizer_updates=0)


def load_native(run,device='cuda:0',*,foundation=None):
    assets_module=_module('_fast_native_assets',HERE/'inference_assets.py')
    run,native,spec,result,assets,manifest=assets_module.admit(run,'FastWAM')
    _module('_fast_native_source_verify',HERE/'materialize.py').verified(HERE)
    job=HERE/'source/dex_job';code=HERE/'source/dependencies/fastwam'
    sys.path[:0]=[str(job/'fastwam'),str(job/'common'),str(job),str(code/'src'),str(code)]
    import numpy as np
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf,open_dict
    from torchvision.transforms import Resize
    from fastwam.models.wan22.fastwam import FastWAM
    from fastwam.datasets.lerobot.utils.normalizer import LinearNormalizer,load_dataset_stats_from_json
    core=Path(inspect.getfile(FastWAM));pin=code/'src/fastwam/models/wan22/fastwam.py'
    if assets_module.sha(core)!=assets_module.sha(pin):raise ValueError('Different FastWAM core already imported')
    cfg=OmegaConf.load(assets/'effective_config.yaml')
    if (spec['horizon'],spec['fps'])!=(32,50) or cfg.max_steps!=40000:raise ValueError('Original FastWAM native horizon/frequency/scheduler differs')
    with open_dict(cfg):
        # Same native inference factory options used by the original policy:
        # all trained MoT weights follow below, and the frozen VAE stays native.
        cfg.model.load_text_encoder=False;cfg.model.skip_dit_load_from_pretrain=True
        cfg.model.action_dit_pretrained_path=None
        if foundation is not None:
            cfg.model.model_id=str(Path(foundation).resolve(strict=True));cfg.model.tokenizer_model_id=cfg.model.model_id
    if bool(cfg.data.train.use_tactile)!=bool(spec['tactile']):raise ValueError('Saved tactile branch differs')
    native_load=torch.nn.Module.load_state_dict
    def require_complete(module,state_dict,strict=True,**kwargs):
        return native_load(module,state_dict,strict=True,**kwargs)
    # Original deployment enforces complete frozen VAE conversion as well.
    with patch.object(torch.nn.Module,'load_state_dict',require_complete):
        model=instantiate(cfg.model,model_dtype=torch.bfloat16,device=device)
    payload=torch.load(native/f"checkpoints/weights/step_{result['step']:06d}.pt",map_location='cpu',mmap=True,weights_only=True)
    if payload['step']!=result['step']:raise ValueError('Native saved weight step differs')
    receipt=strict_weights(model,payload);del payload
    has_tactile=any(name.startswith('tactile_encoder.') for name in model.mot.state_dict())
    if has_tactile!=bool(spec['tactile']):raise ValueError('Native tactile keys absent or unexpected')
    model.eval()
    processor=cfg.data.train.processor
    normalizer=LinearNormalizer(shape_meta=OmegaConf.to_container(cfg.data.train.shape_meta,resolve=True),
        use_stepwise_action_norm=processor.use_stepwise_action_norm,default_mode=processor.norm_default_mode,
        exception_mode=OmegaConf.to_container(processor.norm_exception_mode,resolve=True) if processor.norm_exception_mode is not None else None,
        stats=load_dataset_stats_from_json(str(assets/'dataset_stats.json')))
    tasks=[json.loads(line) for line in (assets/'input_meta/tasks.jsonl').read_text().splitlines() if line.strip()];contexts={}
    for row in tasks:
        text=assets_module.PROMPT.format(task=row['task']);name=hashlib.sha256(text.encode()).hexdigest()+'.t5_len128.wan22ti2v5b.pt'
        cached=torch.load(assets/'text'/name,map_location='cpu',weights_only=True)
        context=cached['context'].clone();mask=cached['mask'].bool();context[~mask]=0.;mask=torch.ones_like(mask)
        if context.shape!=(128,4096) or not torch.isfinite(context).all():raise ValueError('Native saved text context differs')
        contexts[row['task']]=(context.to(device,dtype=torch.bfloat16),mask.to(device))
    receipt.update(actual_completed_updates=result['step'],configured_target_updates=40000,
        state_dim=spec['state'],physical_action_dim=spec['action'],horizon=32,tactile=spec['tactile'],
        original_core_sha256=assets_module.sha(core),cache_reencoded=False,
        frozen_vae_constructor_loads_strict=True,
        precision='Original native inference BF16 constructor and infer_action; no attention override')
    return dict(model=model,spec=spec,receipt=receipt,normalizer=normalizer,contexts=contexts,
        resize=Resize((224,224),antialias=True),steps=int(cfg.eval_num_inference_steps),device=device)


def predict_raw(policy,*,state,rgb,prompt,tactile=None,presence=None,seed=None):
    import numpy as np
    import torch
    spec=policy['spec'];state=np.asarray(state);rgb=np.asarray(rgb)
    if state.shape!=(spec['state'],) or state.dtype!=np.float32 or not np.isfinite(state).all():raise ValueError('Complete original native state is required')
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:raise ValueError('Native uint8 RGB480x640 is required')
    model=policy['model'];image=policy['resize'](torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float()/255.)*2.-1.
    proprio=policy['normalizer'].normalizers['state']['default'].forward(torch.from_numpy(state))
    context,mask=policy['contexts'][prompt];extra={}
    if spec['tactile']:
        touch=np.asarray(tactile);present=np.ones(2,np.bool_) if presence is None else np.asarray(presence)
        if touch.shape!=tuple(spec['shape']) or touch.dtype!=np.float32 or not np.isfinite(touch).all() or touch.min()<0 or touch.max()>1:raise ValueError('Real synchronized native tactile input is required')
        if present.shape!=(2,) or present.dtype!=np.bool_:raise ValueError('Native per-hand presence must be bool[2]')
        extra=dict(tactile=torch.from_numpy(touch[None]).to(policy['device']),tactile_present=torch.from_numpy(present[None]).to(policy['device']))
    with torch.inference_mode():
        output=model.infer_action(prompt=None,input_image=image,action_horizon=32,proprio=proprio,context=context,
            context_mask=mask,num_inference_steps=policy['steps'],seed=seed,rand_device='cpu',tiled=False,**extra)['action']
    action=policy['normalizer'].normalizers['action']['default'].backward(output).numpy().astype(np.float32)
    if action.shape!=(32,spec['action']) or not np.isfinite(action).all():raise ValueError('Native complete physical action shape/values differ')
    return action
