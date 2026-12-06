"""Input/output isolation regressions, with no ML packages or GPU required."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import checked_inputs
from prepare import snapshot


class Boundaries(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root/'repo'; self.repo.mkdir()
        self.data = self.root/'Dataset.v4'/'H01'; self.data.mkdir(parents=True)

    def test_disjoint_inputs(self):
        mounts,out = checked_inputs(self.repo,dict(data=self.data),self.root/'new')
        self.assertEqual(len(mounts),2)
        self.assertFalse(out.exists())

    def test_refuses_existing_output(self):
        out=self.root/'old';out.mkdir()
        with self.assertRaises(FileExistsError):
            checked_inputs(self.repo,dict(data=self.data),out)

    def test_refuses_dataset_descendant_and_sibling(self):
        for out in [self.data/'new',self.data.parent/'new']:
            with self.subTest(out=out),self.assertRaises(ValueError):
                checked_inputs(self.repo,dict(data=self.data),out)

    def test_refuses_repository_output(self):
        with self.assertRaises(ValueError):
            checked_inputs(self.repo,dict(data=self.data),self.repo/'new')

    def test_refuses_output_symlink_to_dataset(self):
        (self.root/'link').symlink_to(self.data,target_is_directory=True)
        with self.assertRaises(ValueError):
            checked_inputs(self.repo,dict(data=self.data),self.root/'link'/'new')

    def test_refuses_source_file_symlinks(self):
        (self.data/'outside').symlink_to(self.repo,target_is_directory=True)
        with self.assertRaises(ValueError):
            snapshot(self.data)

    def test_snapshot_detects_same_size_mutation(self):
        file=self.data/'x';file.write_text('abc')
        before=snapshot(self.data)
        file.write_text('def')
        self.assertNotEqual(before,snapshot(self.data))


if __name__ == '__main__':
    unittest.main()
