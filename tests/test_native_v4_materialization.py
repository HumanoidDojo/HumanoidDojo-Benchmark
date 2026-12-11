"""Private path binding of original specialized code; no model execution."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('native_v4_materialize', ROOT/'portable/conda_training/specialized/native_v4/materialize.py')
binding = importlib.util.module_from_spec(spec)
spec.loader.exec_module(binding)


class NativeV4Materialization(unittest.TestCase):
    def fixture(self, root):
        package = root/'package'; source = package/'source/dex_job/fastwam/train.py'
        source.parent.mkdir(parents=True)
        raw = (b'BASE = "/srv/original"\nWEIGHT = "/srv/original/models/Wan/file.bin"\n'
               b'OVERRIDE = "model.model_id=/srv/original/models/Wan"\n'
               b'SIMILAR = "/srv/originality/file"\nSTEPS=40000\nLR=1e-4\nDIMS=(72,104)\n')
        source.write_bytes(raw)
        row = dict(path=source.relative_to(package).as_posix(), source='/srv/original/jobs/dex_v4/fastwam/train.py',
                   bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        manifest = dict(schema='humanoiddojo-specialized-native-v4-restoration-v1', source_root='/srv/original',
                        file_count=1, files=[row])
        (package/'provenance.json').write_text(json.dumps(manifest))
        return package, source, raw

    def test_sparse_original_topology_longest_prefix_and_numeric_semantics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); package, source, raw = self.fixture(root)
            resource = root/'actual-model'; resource.mkdir(); (resource/'file.bin').write_bytes(b'fixture')
            output = root/'private'
            report = binding.materialize(package, output, {'/srv/original/models/Wan': str(resource)}, 'FastWAM', 'tac')
            path = output/'project/jobs/dex_v4/fastwam/train.py'
            values = {}; exec(compile(path.read_bytes(), str(path), 'exec'), values)
            self.assertEqual(values['BASE'], str(output/'project'))
            self.assertEqual(values['WEIGHT'], str(resource/'file.bin'))
            self.assertEqual(values['OVERRIDE'], 'model.model_id='+str(resource))
            self.assertEqual(values['SIMILAR'], '/srv/originality/file')
            self.assertEqual((values['STEPS'], values['LR'], values['DIMS']), (40000, 1e-4, (72,104)))
            self.assertEqual(source.read_bytes(), raw)
            self.assertEqual((output/'project/models/Wan').resolve(), resource)
            self.assertEqual((resource/'file.bin').read_bytes(), b'fixture')
            self.assertFalse(report['numerical_or_algorithm_ast_changes'])
            self.assertFalse(report['training_started'])

    def test_changed_original_overlap_and_source_alias_are_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); package, source, raw = self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'disjoint'):
                binding.materialize(package, package/'private', {}, 'FastWAM', 'dex')
            target = root/'other'; target.mkdir()
            with self.assertRaisesRegex(ValueError, 'overlap original source'):
                binding.materialize(package, root/'private', {'/srv/original/jobs': str(target)}, 'FastWAM', 'dex')
            self.assertFalse((root/'private').exists())
            source.write_bytes(raw+b'changed=True\n')
            with self.assertRaisesRegex(ValueError, 'identity differs'):
                binding.materialize(package, root/'private', {}, 'FastWAM', 'dex')
            self.assertFalse((root/'private').exists())


if __name__ == '__main__':
    unittest.main()
