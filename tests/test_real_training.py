"""Original Real Psi0 recipe and source boundaries, without models or GPUs."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('original_real_psi0',ROOT/'portable/conda_training/specialized/real_psi0/run.py')
real=importlib.util.module_from_spec(spec);spec.loader.exec_module(real)


class OriginalRealTraining(unittest.TestCase):
    def test_original_job_and_shared_model_sources_match_independent_pins(self):
        rows=real.verified_sources()
        pins={row['path']:row for row in json.loads((ROOT/'release/OMITTED.json').read_text())['files']}
        self.assertEqual(len(rows),25)
        for row in rows:
            self.assertEqual(row['sha256'],pins[row['archived_path']]['sha256'])
        self.assertNotIn('plan.json',{row['path'] for row in rows})
        self.assertFalse((real.HERE/'source/plan.json').exists())

    def test_original_real_data_cannot_silently_be_replaced_with_v4_200(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);view=root/'view';(view/'meta').mkdir(parents=True)
            info=dict(fps=30,total_episodes=160,total_frames=158911,features={'states':{'shape':[43]},'action':{'shape':[78]}})
            (view/'meta/info.json').write_text(json.dumps(info))
            (view/'meta/validation.json').write_text(json.dumps(dict(status='PASS',episodes=160,frames=158911)))
            (view/'meta/view_manifest.json').write_text(json.dumps(dict(source=str(root),tasks=real.TASKS)))
            self.assertEqual(real.contract(view,root)['total_episodes'],160)
            info['total_episodes']=200
            (view/'meta/info.json').write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError,'160 episodes'):
                real.contract(view,root)

    def test_binding_preserves_original_source_and_reuses_shared_model_files(self):
        before=hashlib.sha256((real.HERE/'source/joint_runtime.py').read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            source,model=real.materialize(Path(tmp))
            self.assertTrue((model/'src').is_symlink())
            self.assertEqual((model/'src').resolve(),ROOT/'benchmark/sources/models/Psi0/src')
            self.assertIn(str(model),(source/'common.py').read_text())
            receipt=json.loads((Path(tmp)/'source-bindings.json').read_text())
            self.assertFalse(receipt['algorithm_changes'])
            self.assertTrue(receipt['changes'])
        self.assertEqual(before,hashlib.sha256((real.HERE/'source/joint_runtime.py').read_bytes()).hexdigest())

    def test_no_shortcut_changes_the_original_formal_schedule(self):
        args=SimpleNamespace(model='Psi0',suite='Real',steps=2,resume=None,task=None,config=None,prepare_data=False,tactile=None)
        with self.assertRaisesRegex(ValueError,'no two-step shortcut'):
            real.launch(args)


if __name__=='__main__':unittest.main()
