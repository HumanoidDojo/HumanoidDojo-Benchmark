"""Downloader boundary checks with synthetic bytes; never claim a real download."""
import hashlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import urllib.request

M=runpy.run_path(str(Path(__file__).with_name('dataset_v4.py')))

def main():
    checks=[]
    manifest,files=M['selection']('h01-episode0')
    assert len(files)==6 and sum(r['bytes'] for r in files.values())==2192793
    checks.append('fixed_sample_manifest')
    encoded=M['storage_path']('Humanoid-Main /Apartment/H01/30hz/meta/info.json')
    assert encoded.startswith('Humanoid-Main%20/')
    assert encoded!=M['storage_path']('Humanoid-Main%20/Apartment/H01/30hz/meta/info.json')
    checks.append('portable_paths_without_collision')
    redirect=M['SafeRedirect']();request=urllib.request.Request('https://huggingface.co/start',headers={'Authorization':'Bearer synthetic-test-value'})
    r=redirect.redirect_request(request,None,302,'',{},'https://cdn.example.org/signed')
    assert not r.has_header('Authorization');checks.append('cross_origin_credential_removed')
    r=redirect.redirect_request(request,None,302,'',{},'https://huggingface.co/next')
    assert r.has_header('Authorization');checks.append('same_origin_credential_retained')
    try:redirect.redirect_request(request,None,302,'',{},'http://example.org/insecure')
    except ValueError:checks.append('http_downgrade_rejected')
    else:raise AssertionError('Accepted insecure redirect')
    class Fake:
        def __init__(self,data):self.data=data
        def open(self,*args,**kwargs):return io.BytesIO(self.data)
    class Sequence:
        def __init__(self,values):self.values=iter(values);self.calls=0
        def open(self,*args,**kwargs):
            self.calls+=1
            value=next(self.values)
            if isinstance(value,Exception):raise value
            return io.BytesIO(value)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);row=dict(bytes=4,sha256=hashlib.sha256(b'data').hexdigest())
        M['download_file'](Fake(b'data'),'https://huggingface.co/x',root/'correct',row,None)
        checks.append('verified_bytes_accepted')
        transient=Sequence([b'dat',b'data'])
        M['download_with_retry'](transient,'https://huggingface.co/x',root/'retried',row,None)
        assert transient.calls==2 and (root/'retried').read_bytes()==b'data'
        checks.append('truncated_transfer_retried_with_full_hash')
        corrupt=Sequence([b'xxxx']*3)
        try:M['download_with_retry'](corrupt,'https://huggingface.co/x',root/'bad-retry',row,None)
        except ValueError:pass
        else:raise AssertionError('Persistent corruption accepted')
        assert corrupt.calls==3 and not (root/'bad-retry').exists()
        checks.append('persistent_corruption_rejected_after_bounded_retries')
        denied=Sequence([urllib.error.HTTPError('https://huggingface.co/x',401,'unauthorized',{},None)])
        try:M['download_with_retry'](denied,'https://huggingface.co/x',root/'denied',row,None)
        except urllib.error.HTTPError:pass
        else:raise AssertionError('Access denial accepted')
        assert denied.calls==1
        checks.append('access_denial_not_retried')
        try:M['download_with_retry'](Fake(b'xxxx'),'https://huggingface.co/x',root/'correct',row,None)
        except FileExistsError:pass
        else:raise AssertionError('Existing file accepted')
        assert (root/'correct').read_bytes()==b'data'
        checks.append('retry_preserves_existing_destination')
        for name,data in [('truncated',b'dat'),('corrupt',b'xxxx'),('oversized',b'data!')]:
            try:M['download_file'](Fake(data),'https://huggingface.co/x',root/name,row,None)
            except ValueError:checks.append(name+'_rejected')
            else:raise AssertionError(name)
        dataset=root/'dataset';dataset.mkdir();(dataset/'payload').write_bytes(b'data')
        M['verify_dataset'](dataset,{'payload':row})
        (dataset/'extra').write_bytes(b'x')
        try:M['verify_dataset'](dataset,{'payload':row})
        except ValueError:checks.append('extra_file_rejected')
        else:raise AssertionError('extra file')
        try:M['download']('h01-episode0',root)
        except ValueError:checks.append('existing_output_rejected')
        else:raise AssertionError('existing output')
        try:M['download']('h01-episode0',root/'Dataset.v4'/'new-download')
        except ValueError:checks.append('original_dataset_tree_protected')
        else:raise AssertionError('source tree')
    print(json.dumps(dict(status='passed',checks=checks,scope='synthetic downloader boundary tests'),indent=2))

if __name__=='__main__':main()
