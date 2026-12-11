"""Version and native-presence boundaries of the original postdit policy API."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import json
import hashlib
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('psi_postdit_public_api',ROOT/'portable/conda_training/specialized/postdit/inference_source/psi_postdit_policy.py')
api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)


class PostditInferenceContracts(unittest.TestCase):
    def test_selftrained_selector_changes_one_checkpoint_argument_without_fake40000_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'original_outer.py'
            path.write_text("""class DexPolicy:
 def __init__(self,model_dir,task,device='cuda:0'):
  self.target=40000
  self.model=Psi0Model.from_pretrained(model_dir,40000,'config',device)
""")
            module=api._module('private_selector_fixture',path);seen=[]
            module.Psi0Model=SimpleNamespace(from_pretrained=lambda *args:seen.append(args))
            original=path.read_bytes();receipt=api._bind_checkpoint_selector(module,2)
            policy=module.DexPolicy('model','task')
            self.assertEqual(seen[0][1],2);self.assertEqual(policy.target,40000)
            self.assertEqual(path.read_bytes(),original);self.assertEqual(receipt['selector_changes'],1)
            self.assertFalse(receipt['model_preprocessing_sampler_precision_changed'])

    def test_actual_step_view_hashes_own_assets_without_original_cache_pin_or_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run';checkpoint=run/'checkpoints/ckpt_2';checkpoint.mkdir(parents=True)
            files={}
            for name in ('run_config.json','stats.json','training-prompts.json','clip.pt'):
                (checkpoint/name).write_bytes(('own saved '+name).encode());files[name]=api._sha(checkpoint/name)
            (checkpoint/'model.safetensors').write_bytes(b'actual-step weights')
            (checkpoint/'native-profile.json').write_text(json.dumps(dict(actual_completed_updates=2,inference_assets=files)))
            view=api.prepare_model_view(run,checkpoint/'clip.pt',root/'view',training_step=2)
            self.assertTrue((view/'checkpoints/ckpt_2').is_symlink())
            self.assertFalse((view/'checkpoints/ckpt_40000').exists())
            self.assertEqual((view/'clip.pt').read_bytes(),(checkpoint/'clip.pt').read_bytes())
            (checkpoint/'stats.json').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError,'asset differs'):
                api.prepare_model_view(run,checkpoint/'clip.pt',root/'corrupted-view',training_step=2)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Requires CPU torch')
    def test_presence_is_passed_to_original_normal_and_rtc_apis_and_then_restored(self):
        import numpy as np
        import torch
        seen=[]
        def predict(**kwargs):
            seen.append(kwargs);return kwargs['tactile_present'].clone()
        model=SimpleNamespace(predict_action=predict,predict_action_with_rtc_flow=predict)
        class Original:
            def __init__(self):self.model=model
            def infer(self,rgb,state,tactile,**kwargs):
                fn=self.model.predict_action if kwargs['previous'] is None else self.model.predict_action_with_rtc_flow
                return fn(tactile_present=torch.ones((1,2),dtype=torch.bool),**kwargs)
        policy=api.PostditPolicy(Original(),{}, {})
        self.assertFalse(policy.infer(None,None,None,enabled=False).any())
        self.assertIs(model.predict_action,predict)
        previous=np.zeros((64,104),np.float32)
        result=policy.infer(None,None,None,presence=np.array([True,False]),previous=previous,inference_delay=7,previous_shift=13)
        self.assertEqual(result.tolist(),[[True,False]])
        self.assertIs(seen[-1]['previous'],previous)
        self.assertEqual(seen[-1]['inference_delay'],7)
        self.assertEqual(seen[-1]['previous_shift'],13)
        self.assertIs(model.predict_action_with_rtc_flow,predict)
        self.assertTrue(policy.infer(None,None,None).all())


if __name__=='__main__':unittest.main()
