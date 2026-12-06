"""Check failure behavior without downloads, installs, Docker or original input mutations."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

parser = argparse.ArgumentParser()
parser.add_argument('--inputs', required=True, type=Path)
args = parser.parse_args()
HERE = Path(__file__).resolve().parent


class Boundaries(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='dojo-deps-test-', dir='/dev/shm')
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def invoke(self, script, *argv):
        return subprocess.run(['/usr/bin/python3', '-I', '-B', str(HERE / script), *map(str, argv)],
                              capture_output=True, text=True)

    def test_changed_source_rejected_before_build(self):
        copied = self.root / 'inputs'; shutil.copytree(args.inputs, copied)
        with (copied / 'sources/evdev.tar.gz').open('ab') as f:
            f.write(b'changed')
        output = self.root / 'build'
        result = self.invoke('dependencies.py', 'build', '--inputs', copied, '--output', output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Input identity differs', result.stderr)
        self.assertFalse(output.exists())

    def test_existing_output_preserved(self):
        output = self.root / 'existing'; output.mkdir(); marker = output / 'keep'; marker.write_text('keep')
        result = self.invoke('dependencies.py', 'fetch', '--output', output)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(marker.read_text(), 'keep')
        self.assertEqual(list(output.iterdir()), [marker])

    def test_missing_wheels_stop_before_network(self):
        built = self.root / 'empty'; built.mkdir(); output = self.root / 'download'
        result = self.invoke('prepare_wheelhouse.py', '--built-wheels', built, '--output', output)
        self.assertEqual(result.returncode, 2)
        report = json.loads(result.stdout)
        self.assertEqual(len(report['missing_built_wheels']), 3)
        self.assertFalse(report['network_attempted'])
        self.assertFalse(output.exists())

    def test_original_dataset_output_rejected(self):
        dataset = self.root / 'Dataset.v4'; dataset.mkdir(); output = dataset / 'new'
        result = self.invoke('dependencies.py', 'fetch', '--output', output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('original dataset', result.stderr)
        self.assertFalse(output.exists())


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Boundaries))
    raise SystemExit(not result.wasSuccessful())
