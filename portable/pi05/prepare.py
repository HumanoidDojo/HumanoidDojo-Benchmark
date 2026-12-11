"""Create a hash-checked pi0.5 overlay with explicit, local-only resources."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def snapshot(root):
    root=Path(root);rows=[]
    for p in sorted(root.rglob('*')):
        if p.is_symlink():raise ValueError('Symlink input is not accepted')
        if p.is_file():rows.append(dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    return sorted(rows,key=lambda r:r['path'])

def replace(path,old,new,count=1):
    text=path.read_text()
    if text.count(old)!=count:raise ValueError('Frozen patch context differs: '+str(path))
    path.write_text(text.replace(old,new))

def prepare(repo,output):
    repo=Path(repo).resolve(strict=True);output=Path(output).resolve()
    if output.exists() or (output.is_relative_to(repo) and not output.is_relative_to(repo / 'runs')) or repo.is_relative_to(output):raise ValueError('New disjoint overlay required')
    source=repo/'benchmark/sources/models/pi05';manifest=repo/'policies/pi05/source-files.json'
    rows=json.loads(manifest.read_text())
    verifier_spec=importlib.util.spec_from_file_location('_fixed_publication_document_redaction',repo/'tools/verify_refactor.py')
    verifier=importlib.util.module_from_spec(verifier_spec);verifier_spec.loader.exec_module(verifier)
    redaction=verifier.documented_doc_redaction(repo)
    expected=[]
    for row in rows:
        rel=Path(row['path']);p=repo/rel
        if rel.is_absolute() or '..' in rel.parts or not p.resolve().is_relative_to(source):raise ValueError('Invalid source path')
        identity=dict(path=p.relative_to(source).as_posix(),bytes=row['bytes'],sha256=row['sha256'])
        if redaction and row['path']==redaction['path']:
            if row['sha256']!=redaction['before_sha256']:raise ValueError('Original documentation manifest context changed')
            identity.update(bytes=p.stat().st_size,sha256=redaction['after_sha256'])
        expected.append(identity)
    if snapshot(source)!=sorted(expected,key=lambda r:r['path']):raise ValueError('Frozen source identity differs')
    shutil.copytree(source,output/'source')
    supplemental=repo/'portable/pi05/source-supplement';supplement_manifest=repo/'portable/pi05/source-supplement.json'
    supplemental_rows=json.loads(supplement_manifest.read_text())['files']
    if snapshot(supplemental)!=[{k:r[k] for k in ['path','bytes','sha256']} for r in supplemental_rows]:raise ValueError('Supplemental source differs')
    for row in supplemental_rows:
        rel=Path(row['path'])
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Invalid supplement path')
        target=output/'source'/rel
        if target.exists():raise ValueError('Supplement cannot override source')
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(supplemental/rel,target)
    root=output/'source/external/openpi/src/openpi'
    replace(root/'models/tokenizer.py','path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})','path = download.maybe_download(os.environ["DOJO_TOKENIZER"])',count=4)
    replace(root/'shared/download.py','    parsed = urllib.parse.urlparse(url)','    parsed = urllib.parse.urlparse(url)\n    if parsed.scheme or not pathlib.Path(url).is_absolute():\n        raise ValueError("Explicit absolute local resource required; remote/cache fallback disabled")')
    write(output/'overlay.json',dict(source_manifest_sha256=sha(manifest),supplement_manifest_sha256=sha(supplement_manifest),documented_nonexecutable_redaction=redaction,patches=['explicit tokenizer file','reject remote or relative resources'],files=snapshot(output/'source')))
    return output/'source'
