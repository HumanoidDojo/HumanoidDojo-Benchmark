import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'portable/psi0/cpu'/f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ConversionBoundaries(unittest.TestCase):
    def test_output_overlap_and_existing_are_rejected(self):
        m = load('run')
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=root/'source';deps=root/'deps'
            source.mkdir();deps.mkdir()
            for out in [source/'result',deps/'result',root,ROOT/'result']:
                with self.assertRaises(ValueError):m.paths(source,deps,out)

    def test_original_dataset_tree_and_relative_input_rejected(self):
        m=load('run')
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);data=root/'Dataset.v4';data.mkdir();source=data/'task';source.mkdir()
            deps=root/'deps';deps.mkdir()
            with self.assertRaises(ValueError):m.paths(source,deps,data/'new-output')
            with self.assertRaises(ValueError):m.paths(Path('relative'),deps,root/'new')

    def test_symlink_inputs_rejected(self):
        m=load('run')
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);data=root/'data';data.mkdir();deps=root/'deps';deps.mkdir()
            link=root/'link';link.symlink_to(data,target_is_directory=True)
            with self.assertRaises(ValueError):m.paths(link,deps,root/'new')

    def test_fixed_conversion_identity(self):
        m=load('run');m.implementation()
        lock=json.loads((ROOT/'portable/psi0/cpu/implementation.json').read_text())
        self.assertFalse(any('/sources/models/' in r['path'] for r in lock['files']))

    def test_bad_wheel_bytes_rejected_without_installation(self):
        m=load('dependencies')
        with tempfile.TemporaryDirectory() as t:
            directory=Path(t)
            for row in m.manifest()['files']:(directory/row['filename']).write_bytes(b'wrong')
            (directory/'download-receipt.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'integrity mismatch'):m.verify(directory)

    def test_extra_files_rejected(self):
        m=load('dependencies')
        with tempfile.TemporaryDirectory() as t:
            directory=Path(t);(directory/'untrusted.whl').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'file set differs'):m.verify(directory)


if __name__=='__main__':unittest.main()
