"""Original 979-tensor Psi0 Wuji post-DiT policy, separate from legacy concat.

Original model, fusion, preprocessing, normal sampler and test-time RTC remain
in their pinned source files. This module binds those versions and saved assets.
"""
import ast
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import textwrap
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
TASKS={'S01':'ODEN','S02':'S02','S03':'S03','S04':'COFFEE'}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def validate_source(resources):
    helper=_module('_psi_postdit_source_preparation',HERE/'prepare.py')
    _,rows=helper.verified('Psi0')
    resources=Path(resources).resolve(strict=True);code=(resources/'code').resolve(strict=True)
    binding=json.loads((resources/'source-binding.json').read_text())
    if binding.get('source_version')!='postdit':raise ValueError('Select a distinct original postdit CODE resource root')
    extension=json.loads((HERE/'postdit_extension/provenance.json').read_text())
    core=next(row for row in extension['files'] if row['path']=='psi0.py')
    for row in rows:
        rel=Path(*Path(row['path']).parts[1:])
        expected=core['sha256'] if rel.as_posix()=='psi/models/psi0.py' else row['sha256']
        if _sha(code/rel)!=expected:raise ValueError('Original Psi postdit source identity differs: '+str(rel))
    fusion=next(row for row in extension['files'] if row['path']=='bench2dex_fusion.py')
    if _sha(code/'bench2dex_fusion.py')!=fusion['sha256']:raise ValueError('Original fusion source differs')
    return resources,code,rows,core


def prepare_model_view(run_dir,clip,output,*,training_step=40000):
    """Bind original checkpoint-local assets into the original inference layout."""
    run_dir=Path(run_dir).resolve(strict=True);clip=Path(clip).resolve(strict=True)
    if type(training_step) is not int or not 0<training_step<=40000:raise ValueError('Explicit actual training step must be in1..40000')
    output=Path(output).resolve();checkpoint=run_dir/f'checkpoints/ckpt_{training_step}'
    if output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in (HERE,run_dir,clip)):
        raise ValueError('Use a fresh disjoint private model view')
    if not (checkpoint/'model.safetensors').is_file() or not clip.is_file():raise ValueError('Actual saved model and CLIP cache are required')
    selftrained=(checkpoint/'native-profile.json').is_file()
    assets=json.loads((checkpoint/('native-profile.json' if selftrained else 'assets.json')).read_text())
    if selftrained and assets['actual_completed_updates']!=training_step:raise ValueError('Actual saved-step identity differs')
    if not selftrained and training_step!=40000:raise ValueError('A self-trained actual-step manifest is required for a new checkpoint')
    for name,expected in assets['inference_assets' if selftrained else 'files'].items():
        if _sha(checkpoint/name)!=expected:raise ValueError('Original checkpoint asset differs: '+name)
    if selftrained and _sha(clip)!=assets['inference_assets']['clip.pt']:raise ValueError('Use the unchanged CLIP cache saved with this training run')
    output.mkdir(parents=True)
    for name in ('run_config.json','stats.json','tactile_contract.json','native-profile.json','training-prompts.json'):
        if (checkpoint/name).is_file():(output/name).symlink_to(checkpoint/name)
    (output/'clip.pt').symlink_to(clip);(output/'checkpoints').mkdir()
    (output/f'checkpoints/ckpt_{training_step}').symlink_to(checkpoint,target_is_directory=True)
    return output


class PostditPolicy:
    horizon=64
    def __init__(self,original,prompts,receipt,training_step=40000,*,selftrained=False):
        self.original=original;self.prompts=prompts;self.load_report=receipt
        self.metadata=dict(model='Psi0',variant='selftrained_wuji_postdit' if selftrained else 'original_wuji_postdit',training_step=training_step,
            configured_target_updates=40000,state_dim=72,action_dim=104,horizon=64,policy_hz=30,flow_steps=8,tactile=getattr(original,'tactile',True),
            rtc='original_test_time_guidance_on_nonRTC_trained_checkpoint')
    def __getattr__(self,name):return getattr(self.original,name)
    def set_task(self,task):
        alias=TASKS.get(task,task)
        self.original.prompt=self.prompts[alias]['prompt']
        import torch
        cache=torch.load(self.original.model_dir/'clip.pt',map_location='cpu',weights_only=True)
        self.original.pooled=cache[self.original.prompt.lower()].reshape(1,768).to(self.original.device)
    def infer(self,rgb,state,tactile,*,enabled=True,presence=None,previous=None,inference_delay=None,previous_shift=0):
        import numpy as np
        import torch
        kwargs=dict(previous=previous,previous_shift=previous_shift)
        if inference_delay is not None:kwargs['inference_delay']=inference_delay
        if not getattr(self.original,'tactile',True):return self.original.infer(rgb,state,None,**kwargs)
        if presence is None:presence=np.full(2,bool(enabled),dtype=bool)
        presence=np.asarray(presence)
        if presence.shape!=(2,) or presence.dtype!=np.bool_:raise ValueError('Explicit left/right boolean presence[2] is required')
        if not enabled:presence=np.zeros(2,dtype=bool)
        if presence.all():return self.original.infer(rgb,state,tactile,**kwargs)
        method='predict_action' if previous is None else 'predict_action_with_rtc_flow'
        predict=getattr(self.original.model,method)
        def masked(*args,**values):
            values['tactile_present']=torch.from_numpy(presence.copy())[None].to(values['tactile_present'].device)
            return predict(*args,**values)
        with patch.object(self.original.model,method,masked):return self.original.infer(rgb,state,tactile,**kwargs)


def load_policy(resources,model_dir,task='S01',device='cuda:0',*,runtime_path=None,prompts_path=None):
    """Strictly reconstruct the original 979-tensor model and return infer/RTC API."""
    resources,code,rows,core=validate_source(resources)
    model_dir=Path(model_dir).resolve(strict=True)
    prompts_path=Path(prompts_path) if prompts_path else HERE/'evidence/psi0-postdit-fourtask-prompts.json'
    prompt_binding=json.loads(prompts_path.read_text());prompts=prompt_binding['tasks']
    if set(prompts)!=set(TASKS.values()):raise ValueError('Four explicit original postdit task prompts are required')
    if _sha(model_dir/'clip.pt')!=prompt_binding['original_clip_sha256']:raise ValueError('Provide the exact CLIP cache associated with the explicit prompt binding')
    import torch
    cache=torch.load(model_dir/'clip.pt',map_location='cpu',weights_only=True)
    if any(value['prompt'].lower() not in cache or cache[value['prompt'].lower()].numel()!=768 or
           not torch.isfinite(cache[value['prompt'].lower()]).all() for value in prompts.values()):
        raise ValueError('All four stored original CLIP vectors must be present and finite')
    runtime_path=Path(runtime_path) if runtime_path else HERE.parents[4]/'runtime/suites/dex_tac/native_policy.py'
    runtime=_module('_original_psi_postdit_profile_runtime',runtime_path)
    sys.path.insert(0,str(code))
    from psi.models.psi0 import Psi0Model
    from bench2dex_fusion import install
    if _sha(inspect.getfile(Psi0Model))!=core['sha256']:raise ValueError('A different Psi0 core was already imported')
    initialize=Psi0Model.__init__
    def with_fusion(self,*args,**kwargs):initialize(self,*args,**kwargs);install(self,'psi0')
    with patch.object(runtime,'bundled_code',return_value=(code,rows)),runtime.source_module('Psi0-wuji',resources) as (module,_):
        module.TASKS=prompts
        with patch.object(Psi0Model,'__init__',with_fusion):original=module.DexPolicy(model_dir,TASKS.get(task,task),device)
    auditor=_module('_original_psi_saved_tensor_audit',HERE/'weights.py')
    receipt=auditor.audit_weights(original,model_dir/'checkpoints/ckpt_40000/model.safetensors')
    if receipt['saved_tensors']!=979:raise ValueError('This original postdit contract requires all979 tensors including8fusion tensors')
    receipt.update(original_model_source_sha256=core['sha256'],original_model_source=str(inspect.getfile(Psi0Model)),
        original_buffers={name:dict(dtype=str(value.dtype),shape=list(value.shape)) for name,value in original.model.named_buffers()},
        original_prompt_binding_sha256=_sha(prompts_path),native_optimizer_updates=0,
        legacy_concat_profile_modified=False,original_inference_math_modified=False)
    return PostditPolicy(original,prompts,receipt)


def _bind_checkpoint_selector(module,training_step):
    """Select ckpt_N in a private constructor; all other original AST is kept."""
    if type(training_step) is not int or not 0<training_step<=40000:raise ValueError('Invalid actual training step')
    source=textwrap.dedent(inspect.getsource(module.DexPolicy.__init__))
    tree=ast.parse(source);changes=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='Psi0Model' and node.func.attr=='from_pretrained':
            if len(node.args)<2 or not isinstance(node.args[1],ast.Constant) or node.args[1].value!=40000:
                raise ValueError('Original Psi0 checkpoint selector context changed')
            node.args[1]=ast.Constant(training_step);changes.append(node.lineno)
    if len(changes)!=1:raise ValueError('Exactly one original Psi0 checkpoint selector is required')
    derived=ast.unparse(ast.fix_missing_locations(tree))+'\n';namespace={}
    exec(compile(derived,module.__file__,'exec'),module.__dict__,namespace)
    module.DexPolicy.__init__=namespace['__init__']
    return dict(selector_changes=1,actual_completed_updates=training_step,
        original_constructor_sha256=hashlib.sha256(source.encode()).hexdigest(),
        private_constructor_sha256=hashlib.sha256(derived.encode()).hexdigest(),
        original_files_modified=False,model_preprocessing_sampler_precision_changed=False)


def load_selftrained_policy(resources,model_dir,task='S01',device='cuda:0',*,runtime_path=None):
    """Load an actual-step native Wuji export with its own saved prompts/cache.

    Use prepare_model_view(..., training_step=N) first. This is independent of
    the pinned legacy 40000-step artifact API and never aliases N to40000.
    Added point66 gripper models deliberately require their distinct adapter.
    """
    resources,code,rows,core=validate_source(resources);model_dir=Path(model_dir).resolve(strict=True)
    profile=json.loads((model_dir/'native-profile.json').read_text());step=profile['actual_completed_updates']
    if (profile['schema'],profile['model'],profile['variant'],profile['state_dim'],profile['model_action_dim'],profile['horizon'])!=(
        'humanoiddojo-selftrained-native-assets-v1','Psi0','fivefinger',72,104,64):
        raise ValueError('This self-trained native adapter requires the original Wuji72/104/h64 contract')
    if profile['configured_target_updates']!=40000 or type(step) is not int or not 0<step<=40000:raise ValueError('Native actual-step identity differs')
    checkpoint=model_dir/f'checkpoints/ckpt_{step}'
    if json.loads((checkpoint/'integrity.json').read_text())['step']!=step:raise ValueError('Native checkpoint step differs')
    for name,expected in profile['inference_assets'].items():
        if Path(name).name!=name or _sha(checkpoint/name)!=expected:raise ValueError('Saved self-trained asset differs: '+name)
    if _sha(model_dir/'clip.pt')!=profile['inference_assets']['clip.pt']:raise ValueError('Self-trained CLIP cache differs')
    prompts=json.loads((model_dir/'training-prompts.json').read_text())['tasks']
    if set(prompts)!=set(TASKS.values()):raise ValueError('Four saved Wuji task prompts are required')
    import torch
    cache=torch.load(model_dir/'clip.pt',map_location='cpu',weights_only=True)
    if any(row['prompt'].lower() not in cache or cache[row['prompt'].lower()].numel()!=768 or not torch.isfinite(cache[row['prompt'].lower()]).all() for row in prompts.values()):
        raise ValueError('All unchanged saved prompt vectors must be finite768')
    runtime_path=Path(runtime_path) if runtime_path else HERE.parents[4]/'runtime/suites/dex_tac/native_policy.py'
    runtime=_module('_selftrained_psi_postdit_profile_runtime',runtime_path);sys.path.insert(0,str(code))
    from psi.models.psi0 import Psi0Model
    from bench2dex_fusion import install
    if _sha(inspect.getfile(Psi0Model))!=core['sha256']:raise ValueError('A different Psi0 core was already imported')
    initialize=Psi0Model.__init__
    def initialize_native(self,*args,**kwargs):
        initialize(self,*args,**kwargs)
        if profile['tactile']:install(self,'psi0')
    with patch.object(runtime,'bundled_code',return_value=(code,rows)),runtime.source_module('Psi0-wuji',resources) as (module,_):
        module.TASKS=prompts;selector=_bind_checkpoint_selector(module,step)
        with patch.object(Psi0Model,'__init__',initialize_native):original=module.DexPolicy(model_dir,TASKS.get(task,task),device)
    auditor=_module('_selftrained_psi_saved_tensor_audit',HERE/'weights.py')
    receipt=auditor.audit_weights(original,checkpoint/'model.safetensors')
    expected=979 if profile['tactile'] else 961
    if receipt['saved_tensors']!=expected:raise ValueError('Complete native saved parameter set differs')
    receipt.update(actual_completed_updates=step,configured_target_updates=40000,
        checkpoint_selector_binding=selector,original_model_source_sha256=core['sha256'],
        original_buffers={name:dict(dtype=str(value.dtype),shape=list(value.shape)) for name,value in original.model.named_buffers()},
        own_saved_prompts_sha256=_sha(model_dir/'training-prompts.json'),own_saved_cache_sha256=_sha(model_dir/'clip.pt'),
        optimizer_updates=0,cache_reencoded=False,legacy_artifact_api_modified=False)
    return PostditPolicy(original,prompts,receipt,step,selftrained=True)
