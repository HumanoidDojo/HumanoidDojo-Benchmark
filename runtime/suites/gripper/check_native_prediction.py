"""Bounded single-GPU GR00T gripper prediction from four original contacts.

Never trains or starts a renderer, simulation, controller, or robot. Requires an
explicit source/header admission and the selected original GR00T Conda Python.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from native_gr00t import validate_external_admission,NativeGripperPolicy,read,sha,inspect


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--admission',type=Path,required=True);p.add_argument('--data-view',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Prediction report must be new')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu):raise ValueError('Select exactly the authorized single CUDA_VISIBLE_DEVICES GPU')
    receipt=read(a.admission);validate_external_admission(receipt,receipt['actual_training_step'])
    fresh=inspect(receipt['resources'],receipt['checkpoint'],receipt['actual_training_step'])
    if any(receipt[key]!=fresh[key] for key in ('files','source_files','actual_training_step','task_index_by_public_task')):raise ValueError('Saved source/export changed after CPU admission')
    view=a.data_view.resolve(strict=True)
    if sha(view/'meta/info.json')!=receipt['saved_info_sha256'] or sha(view/'meta/modality.json')!=receipt['saved_modality_sha256']:raise ValueError('Real data view metadata differs from original export')
    import numpy as np
    import torch
    torch.set_num_threads(2);torch.cuda.set_device(0)
    started=time.monotonic();policy=NativeGripperPolicy(receipt,receipt['prompts'][0])
    from inputs import Frames,contact_positions
    frames=Frames(view);positions=contact_positions(frames,tail=63)
    if len(positions)!=4:raise ValueError('Four real positive-contact observations are required')
    encoder=[];masks=[]
    def on_encoder(module,args):
        value=args[0].detach().float().cpu();encoder.append(dict(shape=list(value.shape),sum=float(value.sum()),nonzero=int(value.count_nonzero()),sha256=hashlib.sha256(value.numpy().tobytes()).hexdigest()))
    def on_fusion(module,args):masks.append(args[2].detach().cpu().tolist())
    policy.model.action_head.tactile_encoder.register_forward_pre_hook(on_encoder)
    policy.model.action_head.tactile_fusion.register_forward_pre_hook(on_fusion)
    checks=[];arrays={}
    inverse={index:task for task,index in receipt['task_index_by_public_task'].items()}
    for index in positions:
        sample=frames.sample(index,64,decode=True);ep=frames.episodes[sample['episode']];task_index=ep['task_index'];public_task=inverse[task_index]
        if sample['prompt']!=receipt['prompts'][task_index]:raise ValueError('Real observation task prompt differs from saved native task_index')
        if sample['state'].shape!=(46,) or sample['tactile'].shape!=(2,1,3,11) or not np.isfinite(sample['state']).all() or not np.isfinite(sample['tactile']).all():raise ValueError('Complete real physical46/tactile66 inputs are required')
        outputs={};modes={}
        for mode in ('real','repeat','zero','masked','masked_zero'):
            values=sample['tactile'].copy()
            if mode in ('zero','masked_zero'):values.fill(0)
            presence=np.zeros(2,dtype=bool) if mode.startswith('masked') else np.ones(2,dtype=bool)
            noise=torch.randn((1,64,policy.model.config.max_action_dim),device='cuda:0',dtype=torch.float32,generator=torch.Generator(device='cuda:0').manual_seed(3107))
            ne,nm=len(encoder),len(masks)
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(7441);torch.cuda.manual_seed_all(7441)
                actions,details=policy.helper.predict_raw(policy.model,policy.processor,policy.spec,policy.modality,sample['state'],sample['image'],sample['prompt'],tactile=values,presence=presence,initial_noise=noise)
            if actions.shape!=(1,64,78) or not np.isfinite(actions).all():raise ValueError('Complete finite native gripper action78/h64 is required')
            outputs[mode]=actions;arrays[public_task+'_'+mode]=actions
            modes[mode]=dict(**details,finite=True,action_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),encoder_inputs=encoder[ne:],fusion_presence=masks[nm:],presence=presence.tolist())
        repeat=float(np.max(np.abs(outputs['real']-outputs['repeat'])));masked=float(np.max(np.abs(outputs['masked']-outputs['masked_zero'])));sensitivity=float(np.max(np.abs(outputs['real']-outputs['zero'])))
        checks.append(dict(public_task=public_task,saved_task_index=task_index,raw_index=index,episode=sample['episode'],frame=sample['frame'],source_episode=ep['source_episode'],source_dataset=ep['source_dataset'],
            rgb_sha256=hashlib.sha256(sample['image'].tobytes()).hexdigest(),state_sha256=hashlib.sha256(sample['state'].tobytes()).hexdigest(),tactile_sha256=hashlib.sha256(sample['tactile'].tobytes()).hexdigest(),
            tactile_nonzero=int(np.count_nonzero(sample['tactile'])),tactile_sum=float(sample['tactile'].sum()),modes=modes,repeat_max_abs=repeat,masked_vs_masked_zero_max_abs=masked,real_vs_zero_max_abs=sensitivity,
            repeated_actions_exact=repeat==0,masked_tactile_ignored_exact=masked==0,visible_tactile_value_effect=sensitivity>0))
    if {row['saved_task_index'] for row in checks}!=set(range(4)):raise ValueError('Real observations do not cover all four original native tasks')
    foreign={name:str(value.__file__) for name,value in sys.modules.items() if getattr(value,'__file__',None) and '/.venv' in str(value.__file__)}
    if foreign:raise ValueError('Foreign virtualenv modules were imported')
    artifact=a.output.with_suffix('.actions.npz');np.savez_compressed(artifact,**arrays)
    report=dict(schema='humanoiddojo-gr00t-original-gripper-native-prediction-v1',passed=all(row['repeated_actions_exact'] and row['masked_tactile_ignored_exact'] for row in checks),
        all_four_have_visible_tactile_effect=all(row['visible_tactile_value_effect'] for row in checks),actual_saved_step=receipt['actual_training_step'],checkpoint=receipt['checkpoint'],admission_sha256=sha(a.admission),
        task_index_by_public_task=receipt['task_index_by_public_task'],strict_reload=policy.metadata['strict_reload'],checks=checks,forward_count=20,
        action_order='native saved groups motion_token64, left DDS thumb-first7, right DDS thumb-first7; no truncation or extra normalization',state_order='original native index-first training state46',
        inference_module_sha256=sha(HERE.parents[2]/'portable/conda_training/specialized/native_v4/groot_inference.py'),verifier_source_sha256=sha(Path(__file__)),actions_sha256=sha(artifact),
        original_flow_steps=receipt['saved_contract']['flow_steps'],processor_config=receipt['saved_contract'],processor_eval=not policy.processor.training,full_model_bf16=True,
        python=sys.version,torch=torch.__version__,gpu_visible=os.environ['CUDA_VISIBLE_DEVICES'],cuda_device_count=torch.cuda.device_count(),model_devices=sorted({str(value.device) for value in policy.model.parameters()}),
        elapsed_seconds=time.monotonic()-started,foreign_venv_modules=foreign,training_updates=0,renderer_used=False,simulator_used=False,scoring_used=False,hardware_connected=False,closed_loop_accepted=False,formal_denominator=0,
        scope='Real original40000 gripper checkpoint, full strict1049 load and four true contact observations x five native get_action modes. Independent neural proof only; no Wu50 evidence, renderer/control closed loop or formal SR claim.')
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(passed=report['passed'],visible_tactile_effect=report['all_four_have_visible_tactile_effect'],forwards=20,report=str(a.output))),flush=True)
    return 0 if report['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
