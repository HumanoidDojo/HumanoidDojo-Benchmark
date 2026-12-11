"""Source topology cannot substitute Main code or silently accept corruption."""
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('wuji_original_inference_source', ROOT/'portable/conda_training/specialized/postdit/inference_source/prepare.py')
source=importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)


class OriginalWujiInferenceSource(unittest.TestCase):
    def test_selftrained_null_tokenizer_metadata_keeps_every_model_option(self):
        spec=importlib.util.spec_from_file_location('own_xr_null_resource_binding',ROOT/'runtime/suites/dex_tac/self_trained.py')
        helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        legacy=dict(max_state_dim=72,max_action_dim=104,n_action_steps=30,num_steps=10,stage1_supervised=False)
        saved=dict(legacy,tokenizer_path=None)
        self.assertEqual(helper.xr_native_config(saved),legacy)
        self.assertIn('tokenizer_path',saved)
        self.assertEqual(helper.xr_native_config(legacy),legacy)
        with self.assertRaisesRegex(ValueError,'non-null'):
            helper.xr_native_config(dict(legacy,tokenizer_path='/unreviewed/processor'))

    def test_changed_or_symlinked_original_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'psi0').mkdir();path=root/'psi0/model.py'
            raw=b'original source\n';path.write_bytes(raw)
            (root/'provenance.json').write_text(json.dumps({'files':[dict(path='psi0/model.py',
                bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())]}))
            with mock.patch.object(source,'HERE',root):
                self.assertEqual(len(source.verified('Psi0')[1]),1)
                path.write_bytes(b'changed source!\n')
                with self.assertRaisesRegex(ValueError,'SHA mismatch'):source.verified('Psi0')
                target=root/'outside.py';target.write_bytes(raw);path.unlink();path.symlink_to(target)
                with self.assertRaisesRegex(ValueError,'regular original'):source.verified('Psi0')

    def test_both_exact_original_snapshots_and_private_bindings(self):
        for model, expected in [('XR1',107),('Psi0',108)]:
            directory, rows=source.verified(model)
            self.assertEqual(len(rows),expected)
            self.assertTrue(directory.is_dir())
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);processor=root/'processor';processor.mkdir()
            for name in ('config.json','tokenizer_config.json'):(processor/name).write_text('{}')
            receipt=source.prepare('Psi0',processor,root/'resources')
            self.assertEqual((root/'resources/code').resolve(),source.HERE/'psi0')
            self.assertEqual((root/'resources/processor').resolve(),processor)
            self.assertFalse(receipt['neural_weights_loaded'])
            self.assertFalse(receipt['gpu_used'])
            with self.assertRaisesRegex(ValueError,'new disjoint'):source.prepare('Psi0',processor,root/'resources')
            postdit=source.prepare('Psi0',processor,root/'postdit',variant='postdit')
            selected=root/'postdit/code/psi/models/psi0.py'
            self.assertEqual(selected.read_bytes(),(source.HERE/'postdit_extension/psi0.py').read_bytes())
            self.assertNotEqual(selected.read_bytes(),(source.HERE/'psi0/psi/models/psi0.py').read_bytes())
            self.assertEqual((root/'postdit/code/bench2dex_fusion.py').read_bytes(),(source.HERE/'postdit_extension/bench2dex_fusion.py').read_bytes())
            self.assertEqual(postdit['source_version'],'postdit')
            self.assertFalse(postdit['gpu_used'])


if __name__=='__main__':unittest.main()
