"""Regression checks for current-vs-historical scene inventory validation."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/resources'))
from audit_hf_archives import inspect_stream
from reconcile_hf_manifests import classify
spec = importlib.util.spec_from_file_location('prepare_scene_bundle', ROOT/'tools/prepare_scene_bundle.py')
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class AuditTests(unittest.TestCase):
    def test_current_manifest_preferred_and_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle = root/'bundle'; bundle.mkdir()
            content = b'current scene data'
            (bundle/'scene.xml').write_bytes(content)
            row = dict(path='scene.xml',bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
            manifest = json.dumps([row]).encode()
            (bundle/'files.json').write_bytes(manifest)
            current = dict(path='files.json',bytes=len(manifest),sha256=hashlib.sha256(manifest).hexdigest())
            external = dict(path='external/model.onnx', bytes=100, sha256='1'*64)
            payload = dict(included_files=[row,current],external_dependencies=[external],
                original_manifest_file=dict(current,sha256='0'*64),current_manifest_file=current)
            (root/'DELIVERY.json').write_text(json.dumps(payload))
            self.assertEqual(prepare.verify_delivery(root),payload)
            (bundle/'scene.xml').write_bytes(b'tampered scene')
            with self.assertRaisesRegex(ValueError,'File identity mismatch'):
                prepare.verify_delivery(root)

    def test_legacy_manifest_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'bundle').mkdir()
            content=b'[]'; (root/'bundle/files.json').write_bytes(content)
            row=dict(path='files.json',bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
            payload=dict(included_files=[row],external_dependencies=[],original_manifest_file=row)
            (root/'DELIVERY.json').write_text(json.dumps(payload))
            self.assertEqual(prepare.verify_delivery(root),payload)

    def test_explicit_inventory_repairs_stale_embedded_listing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'bundle').mkdir()
            content=json.dumps([dict(path='removed.whl',bytes=1,sha256='0'*64)]).encode()
            (root/'bundle/files.json').write_bytes(content)
            row=dict(path='files.json',bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
            payload=dict(included_files=[row],external_dependencies=[],current_manifest_file=row,original_manifest_file=row)
            (root/'DELIVERY.json').write_text(json.dumps(payload))
            canonical=root/'canonical-delivery.json'; canonical.write_text(json.dumps(payload))
            inventory=root/'canonical-files.json'; inventory.write_text('[]')
            with self.assertRaisesRegex(ValueError,'reconstruct current'):
                prepare.verify_delivery(root)
            self.assertEqual(prepare.verify_delivery(root,canonical,inventory),payload)
            with self.assertRaisesRegex(ValueError,'Supply both'):
                prepare.verify_delivery(root,canonical)

    def test_archive_checksum_and_duplicate_paths(self):
        def make(names):
            stream=io.BytesIO()
            with tarfile.open(fileobj=stream,mode='w:gz') as archive:
                for name in names:
                    info=tarfile.TarInfo(name);info.size=3
                    archive.addfile(info,io.BytesIO(b'abc'))
            return stream.getvalue()
        with tempfile.TemporaryDirectory() as tmp:
            data=make(['bundle/scene.xml'])
            expected=dict(id='fixture',bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
            result=inspect_stream(io.BytesIO(data),expected,Path(tmp)/'audit.json')
            self.assertEqual(result['members'][0]['sha256'],hashlib.sha256(b'abc').hexdigest())
            with self.assertRaisesRegex(ValueError,'sha256 mismatch'):
                inspect_stream(io.BytesIO(data),dict(expected,sha256='0'*64),Path(tmp)/'bad.json')
            data=make(['same','same'])
            with self.assertRaisesRegex(ValueError,'Duplicate archive path'):
                inspect_stream(io.BytesIO(data),expected,Path(tmp)/'duplicate.json')

    def test_code_inside_assets_and_model_support(self):
        self.assertEqual(classify('bundle/Right80_Portable/open_preview_in_isaac.py')[0],'GitHub')
        self.assertEqual(classify('bundle/python/g1_wuji/tactile_assets/full_hand_tactile_v5.json')[0],'HF')
        self.assertEqual(classify('runtime/pretrained/tokenizer.json')[0],'HF')
        self.assertEqual(classify('bundle/runtime_assets/humanoidbench/source/blender_master/robots/g1_dex3_import.json')[0],'HF')
        self.assertEqual(classify('runtime/tools/configs/g1_o06_chair_collision_v2.json')[0],'HF')
        self.assertEqual(classify('bundle/runtime/wheels/library.whl')[0],'EXTERNAL_DEPENDENCY')


if __name__=='__main__':unittest.main()
