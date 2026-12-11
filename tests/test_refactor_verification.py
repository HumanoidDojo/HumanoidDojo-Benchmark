"""The verification runner must distinguish zero discovery from a passing suite."""
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('refactor_verification', ROOT / 'tools/verify_refactor.py')
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)


class VerificationRunnerTests(unittest.TestCase):
    def test_empty_unittest_discovery_is_not_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            empty = verification.run_suite(ROOT, ['-c',
                'import unittest; unittest.TextTestRunner().run(unittest.TestSuite())'],
                output, 'repository-empty')
            self.assertEqual(empty['returncode'], 0)
            self.assertEqual(empty['tests_run'], 0)
            self.assertFalse(empty['passed'])
            # Dataset validation is a standalone CLI, not a unittest runner.
            cli = verification.run_suite(ROOT, ['-c', 'print("validated")'], output, 'dataset-after')
            self.assertTrue(cli['passed'])

    def redacted_fixture(self, root):
        document=root/verification.DOC_REDACTION['path']
        document.parent.mkdir(parents=True)
        document.write_bytes((ROOT/verification.DOC_REDACTION['path']).read_bytes())
        model=root/'benchmark/sources/models/model.py'
        model.write_text('def predict():\n    return 1\n')
        (root/'resources').mkdir()
        (root/'resources/publication-redactions.json').write_text(json.dumps(verification.DOC_REDACTION_MANIFEST))
        rows=sorted([[verification.DOC_REDACTION['path'],verification.DOC_REDACTION['before_sha256']],
                     [str(model.relative_to(root)),verification.sha(model)]])
        identity=dict(files=len(rows),sha256=hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest())
        return dict(groups=dict(model_algorithms=dict(paths=['benchmark/sources/models'],identity=identity))),model

    def test_fixed_document_redaction_keeps_raw_mismatch_and_normalized_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);reference,_=self.redacted_fixture(root)
            verification.documented_doc_redaction(root)
            result=verification.identities(root,reference,normalize_documentation=True)['model_algorithms']
            self.assertFalse(result['passed'])
            self.assertTrue(result['algorithm_source_matched'])
            self.assertEqual(result['normalized_actual'],result['expected'])

    def test_algorithm_change_is_never_covered_by_document_redaction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);reference,model=self.redacted_fixture(root)
            model.write_text('def predict():\n    return 2\n')
            verification.documented_doc_redaction(root)
            result=verification.identities(root,reference,normalize_documentation=True)['model_algorithms']
            self.assertFalse(result['passed'])
            self.assertFalse(result['algorithm_source_matched'])

    def test_arbitrary_manifest_exception_or_document_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);self.redacted_fixture(root)
            path=root/'resources/publication-redactions.json'
            manifest=json.loads(path.read_text())
            manifest['redactions'].append(dict(path='benchmark/sources/models/model.py'))
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'fixed reviewed'):
                verification.documented_doc_redaction(root)
            path.write_text(json.dumps(verification.DOC_REDACTION_MANIFEST))
            with (root/verification.DOC_REDACTION['path']).open('a') as stream:stream.write('\n')
            with self.assertRaisesRegex(ValueError,'identity differs'):
                verification.documented_doc_redaction(root)


if __name__ == '__main__':
    unittest.main()
