import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('original_adam_install',ROOT/'tools/install_xiaomi_native_extension.py')
installer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class OriginalAdamArtifact(unittest.TestCase):
    def artifact(self,path,member='fused_adam.so'):
        data=b'cpu-fixture-not-an-executable';manifest=b'{}'
        with zipfile.ZipFile(path,'w') as archive:
            archive.writestr('artifact/'+member,data)
            archive.writestr('artifact/manifest.json',manifest)
        return dict(artifact=dict(directory='artifact',bytes=path.stat().st_size,sha256=installer.sha(path)),
                    files=[dict(path=member,sha256=hashlib.sha256(data).hexdigest())],
                    manifest_sha256=hashlib.sha256(manifest).hexdigest(),original_binary_sha256=hashlib.sha256(data).hexdigest())

    def test_byte_mutation_is_rejected_before_binary_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'artifact.zip';lock=self.artifact(path)
            installer.inspect_artifact(path,lock)
            path.write_bytes(path.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError,'fixed project artifact'):
                installer.inspect_artifact(path,lock)

    def test_even_a_locked_archive_must_not_contain_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'artifact.zip';lock=self.artifact(path,'../outside.so')
            with self.assertRaisesRegex(ValueError,'Unsafe'):
                installer.inspect_artifact(path,lock)


if __name__=='__main__':unittest.main()
