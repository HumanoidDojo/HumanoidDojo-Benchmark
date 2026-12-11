"""Formal native training entry with the tested post-DiT adapter installed."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['psi0','xr1'],required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--validate-only',action='store_true')
    args=parser.parse_args()
    folder=HERE/'overlay'/('psi' if args.model=='psi0' else 'xr1')
    sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location('bench2dex_formal_native_entry',folder/'dex_entry.py')
    entry=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    from bench2dex_fusion import install
    if args.model=='psi0':
        from wuji20_runtime import apply
        apply()
        original_init=entry.FinetuneTrainer.init_models
        def init_with_fusion(self):
            original_init(self)
            fusion=install(self.model,'psi0')
            assert all(not p.requires_grad for p in self.model.vlm_model.parameters())
            assert all(n.startswith('action_header.') for n,p in self.model.named_parameters() if p.requires_grad)
            print('POST_DIT_FUSION_INSTALLED',json.dumps({'model':'psi0','scope':'action_header; VLM frozen','new_parameters':sum(p.numel() for p in fusion.parameters())}),flush=True)
        entry.FinetuneTrainer.init_models=init_with_fusion
    else:
        original_build=entry.build
        def build_with_fusion(cfg):
            model,report=original_build(cfg)
            fusion=install(model,'xr1')
            assert all(p.requires_grad for p in model.parameters())
            report.update(tactile_fusion_stage='post_dit',new_fusion_parameters=sum(p.numel() for p in fusion.parameters()))
            print('POST_DIT_FUSION_INSTALLED',json.dumps({'model':'xr1','scope':'full_model','new_parameters':report['new_fusion_parameters']}),flush=True)
            return model,report
        entry.build=build_with_fusion
    sys.argv=[str(folder/'dex_entry.py'),'--config',str(args.config),'--mode','validate' if args.validate_only else 'train']
    entry.main()

if __name__=='__main__':main()
