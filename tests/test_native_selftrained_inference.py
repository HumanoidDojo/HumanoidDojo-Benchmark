"""Native self-trained exports cannot omit a tactile key or mislabel actual step."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/'portable/conda_training/specialized/native_v4'


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


class NativeSelftrainedInferenceTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('torch'),'Requires CPU torch')
    def test_fast_complete_weights_reject_missing_extra_nonfinite_and_keep_original_cast(self):
        import torch
        from types import SimpleNamespace
        helper=module('fast_selftrained_strict_test',HERE/'fastwam_inference.py')
        mot=torch.nn.Module();mot.add_module('action',torch.nn.Linear(2,3));mot.add_module('tactile_encoder',torch.nn.Linear(2,3))
        model=SimpleNamespace(mot=mot,proprio_encoder=torch.nn.Linear(2,3))
        payload=dict(mot={k:v.detach().double().clone() for k,v in mot.state_dict().items()},
            proprio_encoder={k:v.detach().clone() for k,v in model.proprio_encoder.state_dict().items()},step=2,torch_dtype='torch.float32')
        receipt=helper.strict_weights(model,payload)
        self.assertTrue(receipt['all_expected_keys_loaded']);self.assertEqual(receipt['tensors'],6)
        self.assertEqual(receipt['original_constructor_cast_tensors'],4)
        for change in ('missing','extra','nonfinite'):
            bad={**payload,'mot':dict(payload['mot'])}
            if change=='missing':bad['mot'].pop('tactile_encoder.weight')
            elif change=='extra':bad['mot']['unaccounted.weight']=torch.zeros(1)
            else:bad['mot']['tactile_encoder.weight']=torch.full_like(bad['mot']['tactile_encoder.weight'],float('nan'))
            with self.assertRaises(ValueError):helper.strict_weights(model,bad)

    def test_pi_assets_export_real_step_native_norm_location_and_preserve_metadata_bytes(self):
        helper=module('native_inference_assets_test',HERE/'inference_assets.py')
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run';native=run/'native';native.mkdir(parents=True);view=Path(tmp)/'prepared';(view/'meta').mkdir(parents=True)
            spec=dict(model='pi05',state=72,action=104,group='fivefinger_tactile',category='five-finger',horizon=16,fps=50,steps=40000,tactile=True,shape=[2,1,24,32],view=str(view))
            (view/'meta/info.json').write_text('{"native":"names and order"}')
            tasks=''.join(json.dumps(dict(task_index=i,task='Original '+str(i)))+'\n' for i in range(4))
            (view/'meta/tasks.jsonl').write_text(tasks);(view/'meta/tactile_contract.json').write_text('{"native":"tactile"}')
            (view/'meta/modality.json').write_text('{"original":"slices"}')
            (view/'episodes.json').write_text(json.dumps([dict(task_index=i,tasks=['Original '+str(i)],source_dataset='/original/S0'+str(i+1)+'/50hz') for i in range(4)]))
            (native/'result.json').write_text('{"passed":true,"step":2}');(native/'effective_config.txt').write_text('original full40000 config')
            tokenizer=Path(tmp)/'tokenizer.model';tokenizer.write_bytes(b'unchanged original tokenizer')
            plan=dict(model='pi05',suite='tac',native_output=str(native),specification=spec,resources={'tokenizer':str(tokenizer)})
            (run/'launch-plan.json').write_text(json.dumps(plan));(run/'specification.json').write_text(json.dumps(spec))
            receipt=helper.export(plan);self.assertEqual(receipt['actual_completed_updates'],2)
            self.assertEqual(receipt['configured_target_updates'],40000)
            admitted=helper.admit(run,'pi05');self.assertEqual(admitted[3]['step'],2)
            self.assertEqual((admitted[4]/'input_meta/tasks.jsonl').read_text(),tasks)
            self.assertEqual((admitted[4]/'paligemma_tokenizer.model').read_bytes(),tokenizer.read_bytes())
            (admitted[4]/'input_meta/tasks.jsonl').write_text('wrong prompt')
            with self.assertRaisesRegex(ValueError,'asset differs'):helper.admit(run,'pi05')


if __name__=='__main__':unittest.main()
