import importlib.util
from pathlib import Path
import tempfile
import unittest
from urllib.request import HTTPRedirectHandler

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('pi05_fixed_inputs',ROOT/'portable/pi05/fetch_inputs.py')
pi05=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi05)
spec=importlib.util.spec_from_file_location('frozen_hf_inputs',ROOT/'tools/fetch_model_inputs.py')
hf=importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf)


class ModelInputAcquisition(unittest.TestCase):
    def test_fixed_hf_url_and_revision_must_match_the_recorded_payload(self):
        manifest=dict(repository='nvidia/example',revision='a'*40)
        row=dict(path='sub/config.json',bytes=4,sha256='b'*64,url='https://huggingface.co/nvidia/example/resolve/'+manifest['revision']+'/sub/config.json')
        self.assertEqual(hf.checked_row(row,manifest),Path('sub/config.json'))
        for url in [row['url'].replace('huggingface.co','example.com'),row['url'].replace('/'+'a'*40+'/', '/main/'),row['url']+'?token=redacted']:
            with self.assertRaises(ValueError):hf.checked_row(dict(row,url=url),manifest)

    def test_model_access_token_is_not_forwarded_to_the_cdn(self):
        request=hf.input_request('https://huggingface.co/example/file','test-only-placeholder')
        self.assertEqual(request.get_header('Authorization'),'Bearer test-only-placeholder')
        redirected=HTTPRedirectHandler().redirect_request(request,None,302,'Found',{},'https://cdn.example/file')
        self.assertIsNone(redirected.get_header('Authorization'))

    def test_readme_model_directory_is_allowed_without_allowing_source_or_existing_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp)/'repository';repo.mkdir()
            pi05.validate_output_paths(repo,repo/'models/pi05/params',repo/'models/pi05/receipt.json')
            pi05.validate_output_paths(repo,Path(tmp)/'external-weights',Path(tmp)/'external-receipt.json')
            for payload,receipt in [(repo/'portable/weights',repo/'models/receipt.json'),
                                    (repo/'models/weights',repo/'README.json'),
                                    (repo/'models/weights',repo/'models/weights/receipt.json'),
                                    (repo.parent,repo/'models/receipt.json')]:
                with self.assertRaises(ValueError):pi05.validate_output_paths(repo,payload,receipt)
            existing=repo/'models/existing';existing.mkdir(parents=True)
            with self.assertRaises(ValueError):
                pi05.validate_output_paths(repo,existing,repo/'models/receipt.json')


if __name__=='__main__':unittest.main()
