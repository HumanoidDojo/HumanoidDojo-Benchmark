"""Native pi0.5 actual-step Orbax loading; complete saved EMA/parameter tree."""
import importlib.util
import inspect
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def _module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def load_native(run,device='cuda:0'):
    # JAX selects the physical device through CUDA_VISIBLE_DEVICES at process
    # startup. Never reinterpret an ordinal or allocate extra devices here.
    if device not in ('cuda','cuda:0'):raise ValueError('Select one CUDA-visible device before starting native JAX inference')
    assets_module=_module('_pi_native_assets',HERE/'inference_assets.py')
    run,native,spec,result,assets,manifest=assets_module.admit(run,'pi05')
    _module('_pi_native_source_verify',HERE/'materialize.py').verified(HERE)
    code=HERE/'source/dependencies/pi05';overlay=HERE/'source/dex_job/reference'/spec['category']/'pi05/overlay'
    paths=[str(code/'src'),str(code/'packages/openpi-client/src')]
    if spec['tactile']:paths.insert(0,str(overlay))
    sys.path[:0]=paths
    import numpy as np
    import jax
    import jax.numpy as jnp
    import flax.nnx as nnx
    from flax import traverse_util
    import sentencepiece
    from openpi.models import model,pi0_config,tokenizer
    from openpi.policies.policy import Policy
    from openpi import transforms
    from openpi.shared import normalize
    if len(jax.devices())!=1 or jax.devices()[0].platform!='gpu':raise ValueError('Native inference requires exactly one explicitly visible CUDA device')
    imported=Path(inspect.getfile(model));pin=(overlay/'openpi/models/model.py') if spec['tactile'] else code/'src/openpi/models/model.py'
    if assets_module.sha(imported)!=assets_module.sha(pin):raise ValueError('Different original pi0.5 embodiment source already imported')
    if (spec['horizon'],spec['fps'])!=(16,50):raise ValueError('Native pi0.5 horizon/frequency differs')
    checkpoint=native/'checkpoints'/str(result['step']);saved=json.loads((checkpoint/'adapter_config.json').read_text());integrity=json.loads((checkpoint/'integrity.json').read_text())
    if saved!=spec or integrity['step']!=result['step']:raise ValueError('Actual pi0.5 saved spec/step differs')
    length=384 if spec['state']==72 else 256
    config=pi0_config.Pi0Config(pi05=True,action_dim=spec['action'],action_horizon=16,max_token_len=length)
    params=model.restore_params(checkpoint/'params',dtype=jnp.bfloat16)
    flat=traverse_util.flatten_dict(params,sep='/')
    has_encoder=any(name.startswith('tactile_encoder/') for name in flat);has_fusion=any(name.startswith('tactile_fusion/') for name in flat)
    if (has_encoder,has_fusion)!=(bool(spec['tactile']),bool(spec['tactile'])):raise ValueError('Complete native tactile keys absent or unexpected')
    # The native loader checks complete shape/key equality when intersection is
    # disabled. It cannot discard additional encoder/fusion parameters.
    network=config.load(params,remove_extra_params=False);network.eval()
    _,restored=nnx.split(network);actual=traverse_util.flatten_dict(restored.to_pure_dict(),sep='/')
    if set(flat)!=set(actual):raise ValueError('Native model graph did not retain every saved parameter')
    count=elements=0
    for name,value in flat.items():
        original=np.asarray(jax.device_get(value));loaded=np.asarray(jax.device_get(actual[name]))
        if original.shape!=loaded.shape or original.dtype!=loaded.dtype or not np.isfinite(original).all() or not np.array_equal(original,loaded):raise ValueError('Native restored parameter differs: '+name)
        count+=1;elements+=original.size
    norm=normalize.load(checkpoint/'assets'/spec['group'])
    if np.asarray(norm['state'].q01).shape!=(spec['state'],) or np.asarray(norm['actions'].q01).shape!=(spec['action'],):raise ValueError('Complete native quantile normalization differs')
    tok=tokenizer.PaligemmaTokenizer.__new__(tokenizer.PaligemmaTokenizer);tok._max_len=length
    tok._tokenizer=sentencepiece.SentencePieceProcessor(model_file=str(assets/'paligemma_tokenizer.model'))
    policy=Policy(network,transforms=[transforms.Normalize(norm,use_quantiles=True),transforms.ResizeImages(224,224),
        transforms.TokenizePrompt(tok,discrete_state_input=True),transforms.PadStatesAndActions(spec['action'])],
        output_transforms=[transforms.Unnormalize({'actions':norm['actions']},use_quantiles=True)],sample_kwargs={'num_steps':10})
    receipt=dict(strict=True,all_expected_keys_loaded=True,all_native_restored_values_dtypes_exact=True,
        tensors=count,parameter_elements=elements,missing_keys=[],unexpected_keys=[],optimizer_updates=0,
        actual_completed_updates=result['step'],configured_target_updates=40000,ema_parameters=integrity['ema_parameters'],
        state_dim=spec['state'],physical_action_dim=spec['action'],horizon=16,tactile=spec['tactile'],
        original_model_source_sha256=assets_module.sha(imported),precision='Original native Orbax dtype=BF16 inference restore',
        extra_params_removed=False,cache_reencoded=False,state_tokenization_before_padding=True)
    return dict(policy=policy,spec=spec,receipt=receipt)


def reseed(policy,seed):
    import jax
    key=jax.random.key(seed&0xffffffff);policy['policy']._rng=jax.random.fold_in(key,(seed>>32)&0xffffffff)


def predict_raw(policy,*,state,rgb,prompt,tactile=None,presence=None,seed=None):
    import numpy as np
    spec=policy['spec'];state=np.asarray(state);rgb=np.asarray(rgb)
    if state.shape!=(spec['state'],) or state.dtype!=np.float32 or not np.isfinite(state).all():raise ValueError('Complete original native state is required')
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:raise ValueError('Native uint8 RGB480x640 is required')
    zeros=np.zeros_like(rgb);observation=dict(state=state,prompt=prompt,
        image={'base_0_rgb':rgb,'left_wrist_0_rgb':zeros,'right_wrist_0_rgb':zeros},
        image_mask={'base_0_rgb':np.True_,'left_wrist_0_rgb':np.False_,'right_wrist_0_rgb':np.False_})
    if spec['tactile']:
        touch=np.asarray(tactile);present=np.ones(2,np.bool_) if presence is None else np.asarray(presence)
        if touch.shape!=tuple(spec['shape']) or touch.dtype!=np.float32 or not np.isfinite(touch).all() or touch.min()<0 or touch.max()>1:raise ValueError('Real synchronized native tactile input is required')
        if present.shape!=(2,) or present.dtype!=np.bool_:raise ValueError('Native per-hand presence must be bool[2]')
        observation.update(tactile=touch,tactile_mask=present)
    if seed is not None:reseed(policy,int(seed))
    action=np.asarray(policy['policy'].infer(observation)['actions'],np.float32)
    if action.shape!=(16,spec['action']) or not np.isfinite(action).all():raise ValueError('Complete physical action shape/values differ')
    return action
