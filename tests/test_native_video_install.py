import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('native_video_install', ROOT/'tools/setup_training_runtime.py')
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class NativeVideoInstallation(unittest.TestCase):
    def test_conda_epoch_separator_stays_literal_while_spaces_are_escaped(self):
        value = runtime.conda_archive_url(Path('/example path/x264-1!164.conda'))
        self.assertEqual(value, 'file:///example%20path/x264-1!164.conda')

    def test_signed_or_external_package_urls_are_not_accepted(self):
        row = dict(url='https://conda.anaconda.org/conda-forge/linux-64/ffmpeg.conda', sha256='a'*64, md5='b'*32)
        self.assertEqual(runtime.package_filename(row), 'ffmpeg.conda')
        for url in ['https://example.com/ffmpeg.conda', row['url']+'?token=redacted',
                    'https://conda.anaconda.org/conda-forge/linux-64/%2E%2E/file.conda']:
            with self.assertRaises(ValueError):
                runtime.package_filename(dict(row, url=url))

    def test_owned_library_installation_cannot_claim_raw_byte_equality_after_relocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)
            (prefix/'conda-meta').mkdir()
            (prefix/'conda-meta/ffmpeg.json').write_text(json.dumps(dict(name='ffmpeg', version='6.0.0', build='original')))
            (prefix/'lib').mkdir()
            (prefix/'lib/example.so').write_bytes(b'relocated-prefix')
            lock = dict(packages=[dict(name='ffmpeg', version='6.0.0', build='original')],
                        original_runtime_files=[dict(path='lib/example.so', sha256='0'*64)])
            with mock.patch.object(runtime.subprocess, 'run', return_value=SimpleNamespace(stdout='ffmpeg version 6.0 Copyright\n')):
                report = runtime.verify(prefix, lock)
            self.assertTrue(report['passed'])
            self.assertFalse(report['original_file_bytes_equal'])
            self.assertFalse(report['neural_or_video_decode_acceptance'])
            (prefix/'conda-meta/ffmpeg.json').write_text(json.dumps(dict(name='ffmpeg', version='7.0.0', build='other')))
            with self.assertRaisesRegex(ValueError, 'builds differ'):
                runtime.verify(prefix, lock)

    def test_unowned_existing_prefix_is_left_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            prefix = project/'envs/native-video';prefix.mkdir(parents=True)
            sentinel = prefix/'keep';sentinel.write_text('existing-user-environment')
            args = SimpleNamespace(project=project, cache=None, conda='conda', resume=True, dry_run=False)
            with mock.patch.object(runtime.shutil, 'which', return_value='/conda/bin/conda'), \
                    mock.patch.object(runtime.subprocess, 'run') as command:
                with self.assertRaisesRegex(ValueError, 'own prefix'):
                    runtime.install(args)
            command.assert_not_called()
            self.assertEqual(sentinel.read_text(), 'existing-user-environment')
            self.assertFalse((project/'runs').exists())


if __name__ == '__main__':
    unittest.main()
