"""Added point66 shape/mask contract and preserved native training boundaries."""
import ast
import importlib.util
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/'portable/conda_training/specialized/gripper_point'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class AddedPointTrainingTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('torch'),'Requires CPU torch')
    def test_point_encoder_uses_original66_values_losslessly_and_preserves_hand_identity(self):
        import torch
        module=load('added_point_encoder_test',HERE/'point_encoder.py');torch.manual_seed(42);torch.set_num_threads(2)
        encoder=module.PointTactileTokenEncoder(output_dim=32,encoder_dim=32,num_heads=4).eval()
        raw=torch.linspace(0,1,66).reshape(1,2,33)
        point=encoder(raw);packed=encoder(raw.reshape(1,2,1,3,11))
        self.assertTrue(torch.equal(point,packed));self.assertEqual(tuple(point.shape),(1,8,32))
        changed=raw.clone();changed[0,0,32]=0
        changed_tokens=encoder(changed)
        self.assertGreater(float((point[:,:4]-changed_tokens[:,:4]).abs().max()),0)
        self.assertTrue(torch.equal(point[:,4:],changed_tokens[:,4:]))
        with self.assertRaisesRegex(ValueError,'original66'):encoder(torch.zeros(1,2,1,24,32))
        with self.assertRaisesRegex(ValueError,'normalized finite'):encoder(torch.full((1,2,33),1.1))

    @unittest.skipUnless(importlib.util.find_spec('torch'),'Requires CPU torch')
    def test_original_postdit_fusion_keeps_zero_initial_baseline_and_masks_each_hand(self):
        import torch
        fusion_module=load('original_point_fusion_test',HERE.parent/'postdit/source/bench2dex_fusion.py')
        fusion=fusion_module.Bench2DexPostFusion(32,32,heads=4)
        query=torch.randn(1,3,32);tokens=torch.randn(1,8,32);present=torch.tensor([[True,False]])
        self.assertTrue(torch.equal(fusion(query,tokens,present),query))
        # Controlled nonzero fixture tests masking after training could change
        # the original zero projection; it is not a trained-policy claim.
        with torch.no_grad():fusion.cross_attn.out_proj.weight.copy_(torch.eye(32))
        changed=tokens.clone();changed[:,4:]+=10
        self.assertTrue(torch.equal(fusion(query,tokens,present),fusion(query,changed,present)))
        self.assertTrue(torch.equal(fusion(query,tokens,torch.zeros_like(present)),query))

    def test_xr_binding_changes_only_four_data_assertions_and_keeps_native_training_body(self):
        worker=load('added_point_worker_binding_test',HERE/'worker.py')
        path=HERE.parent/'postdit/source/overlay/xr1/dex_entry.py';tree=ast.parse(path.read_text())
        function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='main')
        entry=ModuleType('native_xr_entry');entry.__file__=str(path)
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(path),'exec'),entry.__dict__)
        audit=worker.bind_xr_main(entry)
        self.assertEqual(len(audit['changes']),4);self.assertFalse(audit['loss_optimizer_scheduler_save_bodies_changed'])
        self.assertTrue(all('shape' in row['old'] or 'metadata' in row['old'] or 'len(ds)' in row['old'] for row in audit['changes']))

    def test_point_recipe_cannot_silently_select_wuji_or_disable_tactile(self):
        runner=load('added_point_run_guard_test',HERE/'run.py')
        with self.assertRaisesRegex(ValueError,'Tac gripper'):
            runner.launch(SimpleNamespace(model='XR1',suite='Dex'))
        args=SimpleNamespace(model='Psi0',suite='Tac',task=None,config=None,resume=None,steps=None,tactile='off')
        with self.assertRaisesRegex(ValueError,'tactile40000'):runner.launch(args)


if __name__=='__main__':unittest.main()
