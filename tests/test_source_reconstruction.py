"""Source identity and no-fallback boundary checks using independent temporary copies."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

parser = argparse.ArgumentParser()
parser.add_argument('--source', required=True, type=Path)
args = parser.parse_args()
ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / 'portable/psi0/source-reconstruction'


class SourceChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='dojo-source-test-', dir='/dev/shm')
        self.work = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def invoke(self, mode, output, recipe=RECIPE):
        return subprocess.run(['/usr/bin/python3', '-I', '-B', str(recipe / 'source.py'), mode,
                               '--output', str(output)], capture_output=True, text=True)

    def test_modified_download_rejected(self):
        copied = self.work / 'source'; shutil.copytree(args.source, copied)
        row = json.loads((RECIPE / 'source-manifest.json').read_text())['files'][0]
        with (copied / row['path']).open('ab') as f:
            f.write(b'changed')
        result = self.invoke('verify', copied)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Source identity differs', result.stderr)

    def test_source_symlink_rejected(self):
        copied = self.work / 'source'; shutil.copytree(args.source, copied)
        row = json.loads((RECIPE / 'source-manifest.json').read_text())['files'][0]
        p = copied / row['path']; p.unlink(); p.symlink_to(args.source / row['path'])
        result = self.invoke('verify', copied)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('without symlinks', result.stderr)

    def test_bad_overlay_stops_before_download(self):
        recipe = self.work / 'repo/portable/psi0/source-reconstruction'
        shutil.copytree(RECIPE, recipe)
        row = next(r for r in json.loads((recipe / 'source-manifest.json').read_text())['files'] if r['origin'] == 'overlay')
        with (recipe / 'overlay' / row['path']).open('ab') as f:
            f.write(b'changed')
        output = self.work / 'must-not-exist'
        result = self.invoke('fetch', output, recipe)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Overlay identity differs', result.stderr)
        self.assertFalse(output.exists())

    def test_original_dataset_output_rejected(self):
        dataset = self.work / 'Dataset.v4'; dataset.mkdir(); output = dataset / 'new'
        result = self.invoke('fetch', output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('original dataset', result.stderr)
        self.assertFalse(output.exists())


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SourceChecks))
    raise SystemExit(not result.wasSuccessful())
