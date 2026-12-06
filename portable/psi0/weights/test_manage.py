"""Failure-path tests for source protection and weight integrity; no real weights needed."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('weights_manage', Path(__file__).with_name('manage.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class WeightGuards(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.payload = b'original snapshot content'
        self.row = dict(path='model.safetensors', bytes=len(self.payload), sha256=hashlib.sha256(self.payload).hexdigest(), url='https://huggingface.co/test/resolve/'+'a'*40+'/model.safetensors')
        self.group = dict(id='foundation', repository='test', revision='a'*40, files=[self.row])

    def tearDown(self):
        self.tmp.cleanup()

    def test_write_guards_protect_sources(self):
        for path in [self.root, self.root/'Dataset.v4/new', m.REPO/'new']:
            with self.assertRaises((ValueError, FileExistsError)):
                m.new_output(path)
        model = self.root/'model';model.mkdir()
        (model/'config.json').write_text('{}')
        (model/'model.safetensors').write_bytes(self.payload)
        with self.assertRaises(ValueError):m.new_output(model/'new/output.json')
        with self.assertRaises(ValueError):m.new_output(self.root/'input/output.json', [self.root/'input'])
        self.assertEqual((model/'model.safetensors').read_bytes(), self.payload)

    def test_verifier_rejects_changed_extra_and_symlink_files(self):
        f=self.root/self.row['path'];f.write_bytes(self.payload)
        self.assertEqual(len(m.check_group(self.root,self.group)['files']),1)
        f.write_bytes(b'x'*len(self.payload))
        with self.assertRaisesRegex(ValueError,'SHA256'):m.check_group(self.root,self.group)
        f.write_bytes(self.payload)
        extra=self.root/'extra';extra.write_text('unexpected')
        with self.assertRaisesRegex(ValueError,'file list'):m.check_group(self.root,self.group)
        extra.unlink();f.unlink();f.symlink_to('/etc/hosts')
        with self.assertRaisesRegex(ValueError,'symlinks'):m.check_group(self.root,self.group)

    def test_download_never_publishes_corrupt_or_truncated_file(self):
        for i,payload in enumerate([b'bad',b'x'*len(self.payload),self.payload+b'extra']):
            root=self.root/str(i);root.mkdir()
            with patch.object(m.urllib.request,'urlopen',return_value=io.BytesIO(payload)):
                with self.assertRaises(ValueError):m.fetch_one(self.row,root)
            self.assertFalse((root/self.row['path']).exists())

    def test_transient_network_failure_retries_without_accepting_partial(self):
        with patch.object(m.urllib.request,'urlopen',side_effect=[m.urllib.error.URLError('transient'),io.BytesIO(self.payload)]), patch.object(m.time,'sleep'):
            m.fetch_one(self.row,self.root)
        self.assertEqual((self.root/self.row['path']).read_bytes(),self.payload)
        self.assertFalse((self.root/(self.row['path']+'.part')).exists())

    def test_download_success_and_no_overwrite(self):
        with patch.object(m.urllib.request,'urlopen',return_value=io.BytesIO(self.payload)):
            m.fetch_one(self.row,self.root)
        self.assertEqual((self.root/self.row['path']).read_bytes(),self.payload)
        with self.assertRaises(FileExistsError):m.fetch_one(self.row,self.root)


if __name__=='__main__':
    unittest.main(verbosity=2)
