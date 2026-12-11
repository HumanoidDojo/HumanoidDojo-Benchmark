"""Added point66 binding over native XR1/Psi0 post-DiT training components."""
import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import textwrap


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);sys.modules[name]=value;spec.loader.exec_module(value);return value


def bind_xr_main(entry):
    source=textwrap.dedent(inspect.getsource(entry.main));tree=ast.parse(source);changes=[]
    replacements={"ds.metadata()['state_dim'] == 72":"ds.metadata()['state_dim'] == cfg['state_dim']",
        "ds.fps == 50 and len(ds) == 231618 and (cfg['horizon'] == 30) and (cfg['effective_batch_size'] == 128)":
            "ds.fps == 50 and len(ds) == cfg['expected_frames'] and cfg['horizon'] == 30 and cfg['effective_batch_size'] == 128",
        "batch['action'].shape == (16, cfg['horizon'], 104)":"batch['action'].shape == (16, cfg['horizon'], cfg['action_dim'])",
        "batch['tactile'].shape == (16, 2, 1, 24, 32)":"batch['tactile'].shape == (16, 2, 1, 3, 11)"}
    for node in ast.walk(tree):
        if isinstance(node,ast.Assert):
            previous=ast.unparse(node.test)
            if previous in replacements:
                node.test=ast.parse(replacements[previous],mode='eval').body;changes.append(dict(old=previous,new=replacements[previous]))
    if len(changes)!=4:raise ValueError('Original XR1 metadata-only assertion contexts changed: '+repr(changes))
    namespace={};exec(compile(ast.fix_missing_locations(tree),entry.__file__,'exec'),entry.__dict__,namespace);entry.main=namespace['main']
    return dict(original_main_sha256=hashlib.sha256(source.encode()).hexdigest(),changes=changes,
        loss_optimizer_scheduler_save_bodies_changed=False,original_source_bytes_changed=False)


def xr_setup(output,source):
    runtime=Path(__file__).resolve().parent;os.environ['GRIPPER_POINT_XR1_BASE']=str(output/'shared-xr1')
    sys.path.insert(0,str(runtime));module('h01_data',runtime/'h01_data.py')
    sys.path.insert(0,str(source));entry=module('added_gripper_original_xr_entry',source/'overlay/xr1/dex_entry.py')
    from point_encoder import PointTactileTokenEncoder
    from bench2dex_fusion import install
    entry.TactileTokenEncoder=PointTactileTokenEncoder
    original_build=entry.build
    def build(cfg):
        model,report=original_build(cfg)
        install(model,'xr1');model.stage2_model.config.n_action_steps=cfg['horizon'];model.stage2_model.config.action_chunk_size=cfg['horizon']
        report.update(added_point66=True,original_complete_gripper_baseline=False)
        return model,report
    entry.build=build
    return entry,bind_xr_main(entry)


def psi_setup(output,source):
    runtime=Path(__file__).resolve().parent
    sys.path[:0]=[str(runtime),str(source),str(source/'overlay/psi/code'),str(source/'overlay/psi')]
    # Original action-head constructors resolve this name. This new isolated
    # profile uses points; the saved Wuji CNN module bytes remain unchanged.
    point=module('added_dex3_point_module',runtime/'point_encoder.py')
    sys.modules['psi.models.tactile_token_encoder']=point
    import psi_config
    from psi.trainers.finetune import FinetuneTrainer
    from psi.trainers.trainer import Trainer
    import psi.config.transform as transforms
    from bench2dex_fusion import install
    original_init=FinetuneTrainer.init_models;original_set_train=FinetuneTrainer.set_train;original_save=Trainer.save_checkpoint
    def init_models(self):
        original_init(self)
        import torch
        from safetensors.torch import load_file
        old=load_file(str(Path(self.model_cfg.pretrained_action_header_path)/'action_header.safetensors'))
        current=self.model.action_header.state_dict();reconciled=self._reconcile_action_header_state_dict(old)
        if set(old)-set(current):raise ValueError('Unexpected pretrained Psi0 source keys')
        if set(old)-set(reconciled):raise ValueError('Native Psi0 reconciliation silently skipped pretrained base weights')
        for name,value in reconciled.items():
            if current[name].shape!=value.shape or not torch.equal(current[name].cpu(),value.to(current[name].dtype)):
                raise ValueError('Native Main Psi0 base weight was not retained: '+name)
        missing=set(current)-set(reconciled)
        if any(name!='state_null' and not name.startswith('tactile_encoder.') for name in missing):
            raise ValueError('Unexpected missing base weights: '+repr(sorted(missing)))
        fusion=install(self.model,'psi0')
        if any(p.requires_grad for p in self.model.vlm_model.parameters()):raise ValueError('Original Psi0 VLM must remain frozen')
        audit=dict(passed=True,loaded_base_tensors=len(reconciled),native_reconciliation_preserved=True,
            new_parameters=sorted(missing),new_fusion_parameters=sum(p.numel() for p in fusion.parameters()),
            action_dim=80,state_dim=45,horizon=30,physical_action_dim=78,added_point66=True)
        if int(os.environ.get('RANK','0'))==0:(output/'pretrained-head-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    def set_train(self):
        original_set_train(self);self.unwrap_model().vlm_model.eval()
    def save(self,step):
        path=original_save(self,step)
        if self.accelerator.is_main_process:
            import shutil
            directory=Path(path)
            for name in ('native-config.json','data-preparation.json','stats.json'):
                shutil.copyfile(output/name,directory/name)
            shutil.copyfile(self.data_cfg.transform.repack.tactile_contract_path,directory/'tactile_contract.json')
        return path
    FinetuneTrainer.init_models=init_models;FinetuneTrainer.set_train=set_train;Trainer.save_checkpoint=save
    Trainer.project_dir=property(lambda self:self.cfg.train.output_dir)
    # Same native image-noise restoration as the accepted Main and Wuji routes.
    text=textwrap.dedent(inspect.getsource(transforms.Psi0ModelTransform.__call__))
    needle='self.color_jitter() if do_img_aug else v2.Identity(),';addition='self.gaussian_noise if do_img_aug else v2.Identity(),'
    if addition not in text:
        if text.count(needle)!=1:raise ValueError('Original Psi0 augmentation context changed')
        namespace={};exec(compile(text.replace(needle,needle+'\n        '+addition),'<point66_native_augmentation>','exec'),transforms.__dict__,namespace)
        transforms.Psi0ModelTransform.__call__=namespace['__call__']
    return psi_config.DynamicLaunchConfig,FinetuneTrainer


def cpu_check(output,source,model):
    import numpy as np
    import torch
    from point_encoder import PointTactileTokenEncoder
    from contracts import read
    cfg=read(output/'native-config.json');data=read(output/'data-preparation.json')
    origins={}
    for name in ('torch','pyarrow','transformers','safetensors'):
        value=__import__(name);path=Path(value.__file__).resolve()
        if not path.is_relative_to(Path(sys.prefix).resolve()):raise ValueError('Dependency outside selected Conda: '+name)
        origins[name]=str(path)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU point check must hide all CUDA devices')
    if model=='XR1':
        entry,binding=xr_setup(output,source)
        import h01_data
        dataset=h01_data.H01Dataset(cfg['datasets'],horizon=30,tactile=True,contract=cfg['tactile_contract'])
        samples=[];offset=0
        for contact,record in zip(data['contact_samples'],dataset.sources):
            samples.append(dataset[offset+contact['index']]);offset+=record['frames']
        from torch.utils.data import DataLoader
        loader=DataLoader(dataset,batch_size=16,num_workers=4,shuffle=True,persistent_workers=True)
        iterator=iter(loader);batch=next(iterator);iterator._shutdown_workers()
        if batch['action'].shape!=(16,30,78) or batch['observation.state'].shape!=(16,46) or batch['tactile'].shape!=(16,2,1,3,11):raise ValueError('Actual native XR1 gripper loader shape mismatch')
        # Inspect architecture and actual pretrained headers without loading the
        # large model weights during a CPU environment/data check.
        native_build=entry.build_policy;entry.build_policy=lambda:native_build(load_weights=False)
        architecture,weight_header=entry.build(cfg)
        if architecture.config.max_state_dim!=46 or architecture.config.max_action_dim!=78:raise ValueError('Original XR1 architecture dimensions differ')
        encoder=architecture.stage2_model.tactile_encoder;fusion=architecture.stage2_model.tactile_fusion
        touch=torch.stack([sample['tactile'] for sample in samples]);state_shapes=[list(sample['observation.state'].shape) for sample in samples]
        action_shapes=[list(sample['action'].shape) for sample in samples]
        metadata=dataset.metadata();(output/'data-features.json').write_text(json.dumps(metadata,indent=2)+'\n')
    else:
        Config,Trainer=psi_setup(output,source);typed=Config.model_validate(cfg)
        from transformers import AutoProcessor
        trainer=Trainer.__new__(Trainer);trainer.cfg=typed;trainer.device=torch.device('cpu')
        trainer.vlm_processor=AutoProcessor.from_pretrained(typed.model.model_name_or_path,local_files_only=True);trainer.tokenizer=trainer.vlm_processor.tokenizer
        train,val=trainer.create_datasets();loader,_=trainer.create_dataloaders(train,val);iterator=iter(loader);batch=next(iterator);iterator._shutdown_workers()
        if batch['actions'].shape!=(16,30,80) or batch['states'].shape!=(16,1,45) or batch['tactile'].shape!=(16,2,1,3,11):raise ValueError('Actual native Psi0 gripper loader shape mismatch')
        if not batch['actions_mask'][...,:78].bool().all() or batch['actions_mask'][...,78:].bool().any():raise ValueError('Native Psi0 loader dropped or supervised padded action dimensions')
        from psi.data.lerobot.compat import LeRobotDataset
        samples=[]
        for contact,repo in zip(data['contact_samples'],typed.data.train_repo_ids):
            dataset=LeRobotDataset(repo,root=Path(typed.data.root_dir)/repo,delta_timestamps=typed.data.transform.repack.delta_timestamps(30),video_backend='pyav')
            raw=dataset[contact['index']];repacked=typed.data.transform.repack(raw,no_aug=True);field=typed.data.transform.field(repacked,no_aug=True)
            np.testing.assert_allclose(typed.data.transform.field.reverse_call(field['actions'])[...,:78],field['raw_actions'][...,:78],atol=1e-5)
            samples.append(field)
        touch=torch.from_numpy(np.stack([sample['tactile'] for sample in samples]));state_shapes=[list(sample['states'].shape) for sample in samples];action_shapes=[list(sample['actions'].shape) for sample in samples]
        encoder=PointTactileTokenEncoder(output_dim=1536)
        from bench2dex_fusion import Bench2DexPostFusion
        fusion=Bench2DexPostFusion(1536,1536);weight_header=dict(pretrained_weights_loaded=False,original_main_head_dimensions=[45,80,30])
        binding=dict(original_source_bytes_changed=False,original_model_loss_optimizer_save_reused=True)
    encoder.eval();fusion.eval();tokens=encoder(touch)
    query=torch.zeros((4,30,fusion.query_norm.normalized_shape[0]))
    present=torch.ones((4,2),dtype=torch.bool)
    fused=fusion(query,tokens,present);masked=fusion(query,tokens,torch.zeros_like(present))
    if tokens.shape!=(4,8,encoder.output_projection.out_features) or not torch.isfinite(tokens).all() or not torch.equal(fused,query) or not torch.equal(masked,query):raise ValueError('Original zero-initialized post-DiT point binding changed baseline')
    foreign={name:str(value.__file__) for name,value in sys.modules.items() if getattr(value,'__file__',None) and '/.venv' in str(value.__file__)}
    if foreign or torch.cuda.is_initialized():raise ValueError('CPU point check used CUDA or foreign virtualenv')
    report=dict(passed=True,added_support=True,original_complete_gripper_baseline=False,model=model,data=data,
        real_contact_nonzero=[int(value.count_nonzero()) for value in touch],tactile_shape=list(touch.shape),
        token_shape=list(tokens.shape),state_shapes=state_shapes,action_shapes=action_shapes,
        original_native_loader_batch16_workers4_passed=True,all_physical78_actions_retained=True,
        original_zero_initialized_fusion_preserved=True,masked_baseline_exact=True,
        pretrained_header=weight_header,binding=binding,critical_dependency_origins=origins,foreign_venv_modules=foreign,
        cuda_initialized=False,optimizer_updates=0,pretrained_weights_loaded=False,native_policy_neural_forward=False,
        point_encoder_and_fusion_cpu_forward=True,formal_training_passed=False,checkpoint_saved=False)
    (output/'cpu-validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,model=model,point_shape=list(touch.shape),token_shape=list(tokens.shape))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',choices=['XR1','Psi0'],required=True);p.add_argument('--mode',choices=['cpu','train'],required=True);a=p.parse_args()
    source=a.output/'source'
    if a.mode=='cpu':cpu_check(a.output,source,a.model)
    elif a.model=='XR1':
        entry,binding=xr_setup(a.output,source);(a.output/'xr-main-binding.json').write_text(json.dumps(binding,indent=2)+'\n')
        sys.argv=[entry.__file__,'--config',str(a.output/'native-config.json'),'--mode','train'];entry.main()
    else:
        Config,Trainer=psi_setup(a.output,source);cfg=Config.model_validate(json.loads((a.output/'native-config.json').read_text()))
        import train_core
        train_core.train(cfg)
