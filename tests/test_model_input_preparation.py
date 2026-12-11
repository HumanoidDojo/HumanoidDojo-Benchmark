import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('initial_weight_preparation',ROOT/'tools/prepare_model_inputs.py')
prepare=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class InitialWeightPreparation(unittest.TestCase):
    def test_fastwam_local_resources_leave_all_numeric_network_configuration_intact(self):
        original=(ROOT/'portable/native/sources/fastwam-source/configs/model/fastwam.yaml').read_text()
        bound=prepare.fastwam_local_config(original,Path('/local/Wan input'))
        a=original.splitlines();b=bound.splitlines()
        changes=[(old,new) for old,new in zip(a,b) if old!=new]
        self.assertEqual(len(changes),3)
        self.assertEqual({old.split(':')[0] for old,_ in changes},{'model_id','tokenizer_model_id','redirect_common_files'})
        self.assertIn('  hidden_dim: 1024',b)
        self.assertIn('  num_layers: 30',b)
        with self.assertRaises(ValueError):prepare.fastwam_local_config(original.replace('redirect_common_files: true','redirect_common_files: other'),Path('/local'))

    def test_existing_output_is_not_overwritten_or_used_as_conversion_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);env=p/'env';(env/'conda-meta').mkdir(parents=True);(env/'bin').mkdir();(env/'bin/python').touch()
            source=p/'official.pt';source.write_bytes(b'not-a-model');out=p/'existing';out.mkdir();(out/'keep').write_text('original')
            with mock.patch.object(prepare.subprocess,'Popen') as child:
                with self.assertRaisesRegex(ValueError,'new model-output'):
                    prepare.prepare('XiaomiXR1',env,source,out)
                child.assert_not_called()
            self.assertEqual((out/'keep').read_text(),'original')


if __name__=='__main__':unittest.main()
