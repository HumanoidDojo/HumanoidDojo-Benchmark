"""Boundary tests for splitting scene data from code and reassembling runtimes."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/resources'))
from split_scene_bundle import split,encoded
spec=importlib.util.spec_from_file_location('assemble_scene_bundle',ROOT/'tools/assemble_scene_bundle.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def row(path,data):return dict(path=path,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


class SplitTests(unittest.TestCase):
    def fixture(self,base):
        repo=base/'repo';(repo/'resources').mkdir(parents=True)
        files={'bundle/scene.xml':b'<mujoco/>','bundle/python/algorithm.py':b'VALUE = 42\n','bundle/LICENSE.txt':b'fixture license\n'}
        manifest=encoded([row(k.removeprefix('bundle/'),v) for k,v in files.items()])
        files['bundle/files.json']=manifest
        files['DELIVERY.json']=encoded(dict(included_files=[row(k.removeprefix('bundle/'),v) for k,v in files.items()],external_dependencies=[],original_manifest_file=row('files.json',manifest)))
        archive=base/'legacy.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            for path,data in files.items():
                info=tarfile.TarInfo(path);info.size=len(data);info.mode=0o644;tar.addfile(info,io.BytesIO(data))
        checksum=hashlib.sha256(archive.read_bytes()).hexdigest()
        destinations={'bundle/scene.xml':'HF','bundle/python/algorithm.py':'GitHub','bundle/LICENSE.txt':'HF_AND_GITHUB','bundle/files.json':'HF_AND_GITHUB','DELIVERY.json':'HF_AND_GITHUB'}
        (repo/'resources/file-destinations.json').write_bytes(encoded(dict(resources=[dict(resource='fixture',archive_sha256=checksum,files=[dict(row(k,v),destination=destinations[k]) for k,v in files.items()])])))
        (repo/'resources/scene-downloads.json').write_bytes(encoded(dict(resources=[dict(id='fixture',bytes=archive.stat().st_size,sha256=checksum)])))
        output=base/'assets.tar.gz';split(repo,'fixture',archive,output)
        return repo,output,files

    def test_asset_only_archive_and_exact_algorithm_reconstruction(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);repo,archive,original=self.fixture(base)
            with tarfile.open(archive) as tar:self.assertEqual(set(tar.getnames()),{'bundle/scene.xml','bundle/LICENSE.txt','HF_ASSETS.json'})
            destination=base/'installed';receipt=module.assemble('fixture',archive,destination,repo=repo)
            self.assertTrue(receipt['algorithms_copied_without_changes'])
            self.assertEqual((destination/'bundle/python/algorithm.py').read_bytes(),original['bundle/python/algorithm.py'])
            self.assertEqual((destination/'bundle/scene.xml').read_bytes(),original['bundle/scene.xml'])
            delivery=json.loads((destination/'DELIVERY.json').read_text())
            self.assertEqual(delivery['current_manifest_file']['sha256'],module.digest(destination/'bundle/files.json'))
            self.assertEqual({r['path'] for r in delivery['included_files']},{'scene.xml','python/algorithm.py','LICENSE.txt','files.json'})

    def test_modified_code_rejected_before_output_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);repo,archive,_=self.fixture(base)
            plan=json.loads((repo/'resources/scene-bundles/fixture.json').read_text());source=next(r['source'] for r in plan['code_files'] if r['path'].endswith('algorithm.py'))
            (repo/source).write_text('VALUE = 0\n');destination=base/'installed'
            with self.assertRaisesRegex(ValueError,'File identity mismatch'):module.assemble('fixture',archive,destination,repo=repo)
            self.assertFalse(destination.exists())

    def test_modified_archive_and_existing_output_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);repo,archive,_=self.fixture(base)
            destination=base/'installed';destination.mkdir()
            with self.assertRaisesRegex(ValueError,'new output'):module.assemble('fixture',archive,destination,repo=repo)
            archive.write_bytes(archive.read_bytes()+b'corrupt')
            with self.assertRaisesRegex(ValueError,'archive identity mismatch'):module.assemble('fixture',archive,base/'new',repo=repo)

    def test_code_update_does_not_require_asset_repack(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);repo,archive,_=self.fixture(base)
            before=module.digest(archive);index=repo/'resources/scene-bundles/fixture.json'
            plan=json.loads(index.read_text());entry=next(r for r in plan['code_files'] if r['path'].endswith('algorithm.py'))
            data=b'VALUE = 100\n';(repo/entry['source']).write_bytes(data)
            entry.update(bytes=len(data),sha256=hashlib.sha256(data).hexdigest());index.write_bytes(encoded(plan))
            module.assemble('fixture',archive,base/'updated',repo=repo)
            self.assertEqual((base/'updated/bundle/python/algorithm.py').read_bytes(),data)
            self.assertEqual(module.digest(archive),before)

    def test_invalid_metadata_override_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);repo,archive,_=self.fixture(base)
            index=repo/'resources/scene-bundles/fixture.json';plan=json.loads(index.read_text())
            plan['git_metadata_overrides']=[dict(path='bundle/missing.json',asset_sha256='0'*64,code_sha256='1'*64)]
            index.write_bytes(encoded(plan));destination=base/'installed'
            with self.assertRaisesRegex(ValueError,'Invalid explicit Git metadata override'):
                module.assemble('fixture',archive,destination,repo=repo)
            self.assertFalse(destination.exists())

    def test_unsafe_path_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);(base/'link').symlink_to('/tmp',target_is_directory=True)
            for name in ['../escape','/absolute','link/escape']:
                with self.assertRaises(ValueError):module.safe(base,name)


if __name__=='__main__':unittest.main()
