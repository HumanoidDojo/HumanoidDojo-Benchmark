"""Strict native OLD GR00T loading and original processor/action prediction.

This is a path adapter for saved native-v4 exports. It retains the saved
processor, full state/action groups, original post-DiT tactile hook and BF16
inference. Checkpoints from a short diagnostic run are not formal40k models.
The caller must select the original OLD source and matching Conda environment.
"""
import hashlib
import inspect
import json
from pathlib import Path


def strict_sharded_load(model, directory):
    import torch
    from safetensors.torch import load_file
    index = directory / 'model.safetensors.index.json'
    if index.exists():
        weight_map = json.loads(index.read_text())['weight_map']
    else:
        from safetensors import safe_open
        with safe_open(directory / 'model.safetensors', framework='pt', device='cpu') as file:
            weight_map = {key: 'model.safetensors' for key in file.keys()}
    expected = set(model.state_dict())
    if expected != set(weight_map):
        raise ValueError('Complete checkpoint keys differ: ' + repr(dict(
            missing=sorted(expected - set(weight_map)), unexpected=sorted(set(weight_map) - expected))))
    count = elements = 0
    dtypes = {}
    for name in sorted(set(weight_map.values())):
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Checkpoint shard escapes the export directory')
        tensors = load_file(directory / relative, device='cpu')
        if set(tensors) != {key for key, shard in weight_map.items() if shard == name}:
            raise ValueError('Shard key inventory differs from index')
        current = model.state_dict()
        for key, tensor in tensors.items():
            if current[key].shape != tensor.shape or not torch.isfinite(tensor).all():
                raise ValueError('Nonfinite or mismatched saved tensor: ' + key)
        # assign=True retains each saved tensor's dtype, including mixed dtypes.
        result = model.load_state_dict(tensors, strict=False, assign=True)
        if result.unexpected_keys:
            raise ValueError('Unexpected shard keys')
        current = model.state_dict()
        for key, tensor in tensors.items():
            if current[key].dtype != tensor.dtype or not torch.equal(current[key], tensor):
                raise ValueError('Reload changed a saved tensor or dtype: ' + key)
            count += 1
            elements += tensor.numel()
            dtypes[str(tensor.dtype)] = dtypes.get(str(tensor.dtype), 0) + 1
        del tensors, current
    if count != len(expected):
        raise ValueError('Not every expected tensor was reloaded')
    return dict(tensors=count, elements=elements, dtype_counts=dtypes,
                all_expected_keys_loaded=True, all_saved_tensors_exact=True,
                all_saved_dtypes_retained=True, all_finite=True)



def load_native(checkpoint, device):
    import torch
    from transformers import AutoConfig, AutoModel, AutoProcessor
    from transformers.modeling_utils import no_init_weights
    import gr00t.model
    from tactile_extension import install_tactile_head
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    checkpoint=Path(checkpoint)
    spec=json.loads((checkpoint/'adapter_config.json').read_text())
    if spec['model']!='GR00T':raise ValueError('Expected original native GR00T export')
    loading=dict(local_files_only=True,trust_remote_code=False)
    config=AutoConfig.from_pretrained(checkpoint,**loading)
    with no_init_weights():
        model=AutoModel.from_config(config,transformers_loading_kwargs=loading)
    if spec['tactile']:install_tactile_head(model)
    receipt=strict_sharded_load(model,checkpoint)
    source=inspect.getsource(Gr00tPolicy.__init__)
    if 'model.to(device=device, dtype=torch.bfloat16)' not in source:
        raise ValueError('Original OLD inference precision path changed; review before casting buffers')
    persistent=set(model.state_dict())
    before={name:str(value.dtype) for name,value in model.named_buffers() if name not in persistent}
    model.eval().to(device=device,dtype=torch.bfloat16)
    receipt['precision_contract']=dict(original_policy_module=inspect.getfile(Gr00tPolicy),
        original_policy_constructor_sha256=hashlib.sha256(source.encode()).hexdigest(),
        original_statement='model.eval(); model.to(device=device, dtype=torch.bfloat16)',
        full_model_cast_includes_nonpersistent_buffers=True,
        nonpersistent_buffers_before=before,
        nonpersistent_buffers_after={name:str(value.dtype) for name,value in model.named_buffers() if name not in persistent},
        training_autocast_equivalence_claim=False)
    processor=AutoProcessor.from_pretrained(checkpoint,transformers_loading_kwargs=loading,**loading)
    processor.eval()
    processor.validate_strict_action_padding_mask(model.config)
    return model,processor,spec,receipt


def predict_raw(model,processor,spec,modality,state,rgb,prompt,*,tactile=None,presence=None,initial_noise=None):
    """Predict h64 native physical actions from one actual current observation.

    The state and action groups follow the saved prepared modality slices. No
    ground-truth future actions enter inference. Presence is an explicit two-hand
    bool mask; tactile values keep their native dataset numerical meaning.
    """
    import numpy as np
    import torch
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import MessageType, VLAStepData
    from gr00t.policy.gr00t_policy import _rec_to_dtype
    embodiment=EmbodimentTag.NEW_EMBODIMENT
    configs=processor.get_modality_configs()[embodiment.value]
    state=np.asarray(state,dtype=np.float32)
    rgb=np.asarray(rgb)
    if state.shape!=(spec['state'],) or rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
        raise ValueError('Expected one complete native state and RGB uint8 image')
    states={key:np.ascontiguousarray(state[modality['state'][key]['start']:modality['state'][key]['end']][None])
            for key in configs['state'].modality_keys}
    sample=VLAStepData(images={'ego_view':[rgb]},states=states,actions={},text=prompt,embodiment=embodiment)
    processed=processor([dict(type=MessageType.EPISODE_STEP.value,content=sample)])
    batch=processor.collator([processed])
    if 'action' in batch['inputs'] and batch['inputs']['action'] is not None:
        raise ValueError('Future ground-truth actions must not enter inference')
    if spec['tactile']:
        values=np.asarray(tactile,dtype=np.float32)
        if values.shape!=tuple(spec['shape']) or not np.isfinite(values).all():
            raise ValueError('Complete finite native tactile observation is required')
        mask=np.ones((2,),dtype=bool) if presence is None else np.asarray(presence,dtype=bool)
        if mask.shape!=(2,):raise ValueError('Expected two-hand tactile presence mask')
        batch['inputs']['tactile']=torch.from_numpy(values.copy()[None])
        batch['inputs']['tactile_present']=torch.from_numpy(mask.copy()[None])
    batch=_rec_to_dtype(batch,dtype=torch.bfloat16)
    options={} if initial_noise is None else {'initial_noise':initial_noise}
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        normalized=model.get_action(**batch,options=options)['action_pred'].float()
    if not torch.isfinite(normalized).all():raise ValueError('Nonfinite native action prediction')
    decoded=processor.decode_action(normalized.cpu().numpy(),embodiment,{key:value[None] for key,value in states.items()})
    physical=np.concatenate([np.asarray(decoded[key],dtype=np.float32) for key in configs['action'].modality_keys],axis=-1)
    if physical.shape!=(1,spec['horizon'],spec['action']) or not np.isfinite(physical).all():
        raise ValueError('Native decoded action groups do not match full physical action space')
    return physical,dict(normalized_shape=list(normalized.shape),physical_shape=list(physical.shape),
        processor_training=processor.training,future_action_input=False,
        action_keys=list(configs['action'].modality_keys),state_keys=list(states))
