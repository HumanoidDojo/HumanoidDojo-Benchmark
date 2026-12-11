"""Added point66 native checkpoint loading; complete saved weights, actual step.

Input state46 follows the exact recorded index-first names in input-info.json.
Psi's saved explicit body29/thumb-first14 selection is then performed internally.
This adapter adds support; it is not an old gripper-equivalence claim.
"""
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent


def _module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def admit(checkpoint):
    checkpoint=Path(checkpoint).resolve(strict=True);profile=json.loads((checkpoint/'native-profile.json').read_text());model=profile['model']
    expected=(46,78) if model=='XR1' else (45,80)
    if model not in ('XR1','Psi0') or profile['variant']!='gripper' or profile['tactile_encoder']!='added_point66' or not profile['tactile'] or (profile['state_dim'],profile['model_action_dim'])!=expected or profile['horizon']!=30:
        raise ValueError('Select the explicit added point66 gripper native checkpoint')
    step=profile['actual_completed_updates']
    if type(step) is not int or not 0<step<=40000 or profile['configured_target_updates']!=40000:raise ValueError('Actual-step/target identity differs')
    if checkpoint.name!=(f'checkpoint-{step}' if model=='XR1' else f'ckpt_{step}'):raise ValueError('Native checkpoint directory is not its actual update')
    for name,expected_sha in profile['inference_assets'].items():
        if Path(name).name!=name or _sha(checkpoint/name)!=expected_sha:raise ValueError('Saved point inference asset differs: '+name)
    cfg=json.loads((checkpoint/('native-config.json' if model=='XR1' else 'run_config.json')).read_text())
    run=checkpoint.parents[1 if model=='XR1' else 2]
    if not (run/'runtime/worker.py').is_file() or not (run/'source').is_dir():raise ValueError('Keep the complete native run source/runtime with its checkpoint')
    for name in ('point_encoder.py','psi_config.py','contracts.py','worker.py'):
        if _sha(run/'runtime'/name)!=_sha(HERE/name):raise ValueError('Added point training implementation differs: '+name)
    info=json.loads((checkpoint/'input-info.json').read_text());names=info['features']['observation.state']['names']
    if len(names)!=46 or len(set(names))!=46:raise ValueError('Exact native46 input joint names/order are required')
    return checkpoint,profile,cfg,run,names


def _xr(checkpoint,profile,cfg,run,resources,device):
    import torch
    import draccus
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoTokenizer,PaliGemmaConfig,PaliGemmaForConditionalGeneration
    sys.path[:0]=[str(run/'runtime'),str(run/'source'),str(run/'source/overlay/xr1/source')]
    from lerobot.common.policies.xr1.configuration_xr1_stage2 import Xr1Stage2Config
    from lerobot.common.policies.xr1.modeling_xr1_stage2 import Xr1Stage2Policy
    original=HERE.parent/'postdit/source/overlay/xr1/source/lerobot/common/policies/xr1/modeling_xr1_stage2.py'
    if _sha(inspect.getfile(Xr1Stage2Policy))!=_sha(original):raise ValueError('Different original XR post-DiT model core imported')
    from bench2dex_fusion import install
    point=_module('_saved_point_xr_encoder',HERE/'point_encoder.py')
    raw=json.loads((checkpoint/'pretrained_model/config.json').read_text());raw.pop('type',None);config=draccus.decode(Xr1Stage2Config,raw)
    if (config.max_state_dim,config.max_action_dim,config.n_action_steps)!=(46,78,30):raise ValueError('Saved added XR native architecture differs')
    processor=Path(resources['tokenizer']).resolve(strict=True)
    tokenizer=AutoTokenizer.from_pretrained(processor,local_files_only=True);backbone=PaliGemmaConfig.from_pretrained(processor,local_files_only=True)
    torch.manual_seed(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    with init_empty_weights(),patch.object(AutoTokenizer,'from_pretrained',return_value=tokenizer),patch.object(PaliGemmaForConditionalGeneration,'from_pretrained',side_effect=lambda *a,**k:PaliGemmaForConditionalGeneration(backbone)):
        model=Xr1Stage2Policy(config);model.stage2_model.use_tactile=True
        model.stage2_model.tactile_encoder=point.PointTactileTokenEncoder(num_sites=2,output_dim=2048,grid_size=2)
        install(model,'xr1')
    model.stage2_model.paligemma_with_expert.paligemma.tie_weights();target=model.state_dict();tensors={};mapping={}
    with safe_open(str(checkpoint/'pretrained_model/model.safetensors'),framework='pt',device='cpu') as source:
        keys=set(source.keys())
        for name,value in target.items():
            saved=name
            if saved not in keys and name.endswith('.model.embed_tokens.weight'):saved=name.replace('.model.embed_tokens.weight','.lm_head.weight')
            if saved not in keys and name.endswith('.lm_head.weight'):saved=name.replace('.lm_head.weight','.model.embed_tokens.weight')
            if saved not in keys:raise ValueError('Missing complete saved point XR tensor: '+name)
            tensor=source.get_tensor(saved)
            if tensor.shape!=value.shape or tensor.dtype!=torch.float32 or not torch.isfinite(tensor).all():raise ValueError('Invalid native saved point XR tensor: '+name)
            tensors[name]=tensor;mapping[name]=saved
        if keys!=set(mapping.values()):raise ValueError('Unexpected saved point XR tensor')
    model.load_state_dict(tensors,strict=True,assign=True)
    if not all(torch.equal(value,model.state_dict()[name]) for name,value in tensors.items()):raise ValueError('Point XR saved values differ')
    model.stage2_model.paligemma_with_expert.paligemma.tie_weights()
    if any(value.is_meta for value in (*model.parameters(),*model.buffers())):raise ValueError('Unloaded point XR meta tensor')
    model.eval().requires_grad_(False).to(device)
    stats={key:{name:torch.tensor(value,dtype=torch.float32,device=device) for name,value in fields.items()} for key,fields in json.loads((checkpoint/'stats.json').read_text()).items()}
    return dict(model=model,stats=stats),dict(strict=True,all_expected_keys_loaded=True,all_saved_values_dtypes_exact=True,saved_tensors=len(keys),
        missing_keys=[],unexpected_keys=[],foundation_weights_used_to_fill_missing=False,original_fp32_parameters_bf16_amp=True)


def _psi(checkpoint,profile,cfg,run,resources,device):
    import torch
    sys.path[:0]=[str(run/'runtime'),str(run/'source'),str(run/'source/overlay/psi/code'),str(run/'source/overlay/psi')]
    point=_module('psi.models.tactile_token_encoder',HERE/'point_encoder.py')
    import psi_config
    from psi.models.psi0 import Psi0Model
    if _sha(inspect.getfile(Psi0Model))!=_sha(HERE.parent/'postdit/source/overlay/psi/code/psi/models/psi0.py'):
        raise ValueError('Different original Psi0 post-DiT model core imported')
    from bench2dex_fusion import install
    from torchvision.transforms import v2
    cfg=json.loads(json.dumps(cfg));cfg['model']['model_name_or_path']=str(Path(resources['weights']).resolve(strict=True))
    cfg['data']['transform']['field']['stat_path']=str(checkpoint/'stats.json')
    cfg['data']['transform']['repack']['tactile_contract_path']=str(checkpoint/'tactile_contract.json')
    typed=psi_config.DynamicLaunchConfig.model_validate(cfg);initialize=Psi0Model.__init__
    def with_fusion(self,*args,**kwargs):initialize(self,*args,**kwargs);install(self,'psi0')
    with patch.object(Psi0Model,'__init__',with_fusion):
        model=Psi0Model.from_pretrained(run/'train',profile['actual_completed_updates'],typed,device)
    auditor=_module('_point_psi_complete_saved_weights',HERE.parent/'postdit/inference_source/weights.py')
    receipt=auditor.audit_weights(SimpleNamespace(model=model),checkpoint/'model.safetensors')
    receipt.update(foundation_weights_used_to_fill_missing=False,original_from_pretrained_constructor_preserved=True,
        original_nonpersistent_buffers={name:str(value.dtype) for name,value in model.named_buffers()})
    model.to(device).eval().requires_grad_(False)
    cache=torch.load(checkpoint/'clip.pt',map_location='cpu',weights_only=True)
    return dict(model=model,typed=typed,cache=cache,transform=v2.Compose([typed.data.transform.model.resize(),typed.data.transform.model.center_crop()])),receipt


def load_native(checkpoint,resources,device='cuda:0'):
    checkpoint,profile,cfg,run,names=admit(checkpoint)
    _module('_point_original_source_verify',HERE.parent/'postdit/run.py').verified_sources()
    state,receipt=(_xr if profile['model']=='XR1' else _psi)(checkpoint,profile,cfg,run,resources,device)
    contracts=_module('_point_inference_contract',HERE/'contracts.py');contract=contracts.tactile_contract(checkpoint/'tactile_contract.json',50 if profile['model']=='XR1' else 30)
    receipt.update(model=profile['model'],added_support=True,original_complete_gripper_baseline=False,
        actual_completed_updates=profile['actual_completed_updates'],configured_target_updates=40000,
        native_input_state46_names=names,physical_action_dim=78,horizon=30,optimizer_updates=0,
        original_training_source_files_modified=False,cache_reencoded=False)
    return dict(**state,profile=profile,receipt=receipt,device=device,contract=contract,contracts=contracts,
        prompts=json.loads((checkpoint/'training-prompts.json').read_text())['tasks'])


def predict_raw(policy,*,state,rgb,tactile,presence=None,prompt,noise=None):
    import numpy as np
    import torch
    from PIL import Image
    state=np.asarray(state);rgb=np.asarray(rgb);present=np.ones(2,np.bool_) if presence is None else np.asarray(presence)
    if state.shape!=(46,) or state.dtype!=np.float32 or not np.isfinite(state).all():raise ValueError('Original recorded native-index-first state46 required')
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:raise ValueError('Original uint8 RGB480x640 required')
    if present.shape!=(2,) or present.dtype!=np.bool_:raise ValueError('Explicit per-hand presence bool[2] required')
    touch=policy['contracts'].validate_touch(np.asarray(tactile),policy['contract']);device=policy['device'];model=policy['model']
    extra=dict(tactile=torch.from_numpy(touch[None]).to(device),tactile_present=torch.from_numpy(present[None]).to(device))
    if policy['profile']['model']=='XR1':
        stats=policy['stats'];s=torch.from_numpy(state.copy()).to(device)
        batch={'observation.state':((s-stats['state']['mean'])/stats['state']['std'])[None],
            'observation.images.image_0':torch.from_numpy(rgb.copy()).to(device).permute(2,0,1)[None].float()/255.,'task':[prompt]}
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            images,masks=model.prepare_images(batch);tokens,token_mask=model.prepare_language(batch);s=model.prepare_state(batch)
            normalized=model.stage2_model.sample_actions_no_latent_token(images,masks,tokens,token_mask,s,noise=noise,**extra)
            action=(normalized[0].float()*stats['action']['std']+stats['action']['mean']).cpu().numpy()
    else:
        typed=policy['typed'];repack=typed.data.transform.repack
        # Use the exact native repack/normalization and saved input-name mapping.
        # Dummy future actions only exercise that transform; they never enter
        # the neural inference API.
        data={'observation.state':state[None],'action':np.zeros((30,78),np.float32),
            repack.instruction_key:prompt,'observation.tactile.tacmap':touch.reshape(66)}
        for key in repack.image_keys:data[key]=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255.
        field=typed.data.transform.field(repack(data,no_aug=True),no_aug=True)
        pooled=policy['cache'][field['instruction'].lower()].reshape(1,768).to(device)
        with torch.no_grad():
            normalized=model.predict_action(observations=[[policy['transform'](field['observations'][0])]],
                states=torch.from_numpy(field['states'])[None].to(device),instructions=[field['instruction']],
                num_inference_steps=typed.model.eval_diffusion_steps,traj2ds=None,pooled_projections=pooled,**extra)
        complete=typed.data.transform.field.reverse_call(normalized.float().cpu().numpy()[0])
        if complete.shape!=(30,80):raise ValueError('Original padded Psi0 head80 changed')
        action=complete[:,:78] # Only the two declared masked training padding coordinates.
    action=np.asarray(action,np.float32)
    if action.shape!=(30,78) or not np.isfinite(action).all():raise ValueError('Complete native physical action78 differs')
    return action
