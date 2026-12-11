"""Original Beijing/Open-X XR1 Real46 loading and native physical action sampler."""
from collections import Counter
import json
import os
from pathlib import Path


def load_native(checkpoint,device):
    import torch
    from safetensors import safe_open
    from native import h01_training as original
    checkpoint=Path(checkpoint)
    spec=json.loads((checkpoint/'input_contract.json').read_text())
    result=json.loads((checkpoint.parent/'result.json').read_text())
    if spec['model']!='BeijingXR1' or (spec['state'],spec['action'],spec['horizon'],spec['fps'])!=(46,78,30,30) or result['step']!=40000 or not result['passed']:
        raise ValueError('Expected actual original Beijing XR1 Real46/78/h30/30Hz/40000 export')
    previous=Path.cwd()
    try:
        os.chdir(original.ROOT/'source')
        model,report=original.build_policy(checkpoint,load_weights=True)
    finally:os.chdir(previous)
    if report['expanded_projections'] or report['unused_stage1_and_latent_supervision_tensors']:
        raise ValueError('A trained native export must load its complete architecture without new expansions or ignored keys')
    state=model.state_dict();dtypes=Counter()
    with safe_open(str(checkpoint/'model.safetensors'),framework='pt',device='cpu') as file:
        if set(file.keys())!=set(state):raise ValueError('Trained checkpoint keys differ from complete native architecture')
        for name,tensor in state.items():
            saved=file.get_tensor(name)
            if tensor.dtype!=saved.dtype or not torch.equal(tensor,saved) or not torch.isfinite(tensor).all():
                raise ValueError('Native reload changed a saved parameter or dtype: '+name)
            dtypes[str(tensor.dtype)]+=1
    raw=json.loads((checkpoint/'config.json').read_text())
    for key in ('max_state_dim','max_action_dim','n_action_steps','action_chunk_size','n_obs_steps','num_steps','stage1_supervised'):
        if getattr(model.config,key)!=raw[key]:raise ValueError('Saved native architecture differs: '+key)
    if any(value.is_meta for value in (*model.parameters(),*model.buffers())):raise ValueError('Uninitialized meta tensor remains')
    model.eval().requires_grad_(False).to(device)
    receipt=dict(passed=True,tensors=len(state),all_saved_tensors_exact=True,all_saved_dtypes_retained=True,
        dtype_counts=dict(dtypes),ignored_keys=0,new_expansions=0,architecture_saved_config_matches=True,
        actual_existing_step=result['step'],native_builder=str(original.__file__),
        nonpersistent_buffers={name:dict(dtype=str(value.dtype),shape=list(value.shape)) for name,value in model.named_buffers() if name not in state},
        global_bf16_module_cast=False,original_parameter_dtypes_preserved=True,source_loading_report=report)
    normalization=json.loads((checkpoint/'normalization.json').read_text())
    return model,normalization,spec,receipt


def predict_raw(model,normalization,state,rgb,prompt,*,noise):
    import numpy as np
    import torch
    state=np.asarray(state,dtype=np.float32);rgb=np.asarray(rgb)
    if state.shape!=(46,) or rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:raise ValueError('Original full Real46 state and640x480 RGB required')
    device=next(model.parameters()).device
    stats={key:{name:torch.tensor(values[name],dtype=torch.float32,device=device) for name in ('mean','std')}
        for key,values in normalization.items() if key in ('observation.state','action')}
    for values in stats.values():values['std'].clamp_min_(1e-6)  # Original native Data reader.
    batch={'observation.state':((torch.from_numpy(state.copy()).to(device)-stats['observation.state']['mean'])/stats['observation.state']['std'])[None],
        'observation.images.image_0':torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to(device).float()/255,
        'task':[prompt]}
    model.reset(action_horizon=30,ensemble=False)
    # Same original native XR 40k sampler policy: preserve saved parameter and
    # rotary-buffer dtypes, BF16 AMP arithmetic, no global model.to(BF16).
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        queue=model.select_action(batch,action_horizon=30,noise=noise.clone())
        normalized=torch.stack(list(queue)).transpose(0,1).float()
    physical=normalized*stats['action']['std']+stats['action']['mean']
    if physical.shape!=(1,30,78) or not torch.isfinite(physical).all():raise ValueError('Invalid full physical native Real78 actions')
    return physical.cpu().numpy()[0]
