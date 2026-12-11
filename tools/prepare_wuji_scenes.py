"""Download/prepare an explicit Wuji initial bank; fixed-delivery is default."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path,PurePosixPath
import shutil
import sys
import tarfile
import tempfile
import urllib.request

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def source(bank):
    spec=read(ROOT/'resources/scene-bundles/fivefinger-cpu.json')
    if bank=='fixed-delivery':return spec['legacy_archive']
    if bank=='english-assets':
        row=next(r for r in read(ROOT/'resources/scene-downloads.json')['resources'] if r['id']=='fivefinger-cpu')
        if row['sha256']!=spec['asset_archive']['sha256'] or row['bytes']!=spec['asset_archive']['bytes']:raise ValueError('English asset acquisition and inventory disagree')
        return row
    raise ValueError('Explicit known initial-state bank required')


def safe_name(name):
    relative=PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts or str(relative)!=name or '\\' in name:raise ValueError('Unsafe archive path')
    return relative


def new_output(path):
    path=Path(path).expanduser().absolute()
    if path.exists() or path.is_symlink() or path.resolve().is_relative_to(ROOT) or ROOT.is_relative_to(path.resolve()):raise ValueError('Choose a new external output directory, outside the checkout')
    return path


def download(bank,output,token_file=None):
    row=source(bank);output=new_output(output);output.mkdir(parents=True)
    target=output/Path(row['url']).name;temporary=target.with_suffix(target.suffix+'.partial');headers={}
    if token_file:
        try:token=Path(token_file).read_text().strip()
        except Exception:raise ValueError('Cannot read the explicit private HF token file') from None
        if not token or any(c.isspace() for c in token):raise ValueError('Invalid explicit private HF token file')
        headers['Authorization']='Bearer '+token
    # Reuse the existing cross-host authorization stripping rule. Never print a
    # redirected URL, request headers or credential-bearing exception text.
    redirects=load('_wuji_scene_download_transport',ROOT/'tools/scenes.py').SafeRedirect()
    try:
        h=hashlib.sha256();size=0
        with urllib.request.build_opener(redirects).open(urllib.request.Request(row['url'],headers=headers),timeout=120) as src,temporary.open('xb') as dst:
            for block in iter(lambda:src.read(8<<20),b''):
                size+=len(block)
                if size>row['bytes']:raise ValueError('Archive exceeds frozen byte count')
                h.update(block);dst.write(block)
        if size!=row['bytes'] or h.hexdigest()!=row['sha256']:raise ValueError('Downloaded archive checksum mismatch')
        temporary.rename(target)
    except Exception as error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError('Archive download failed ('+type(error).__name__+'); no credential or redirected URL is emitted') from None
    result=dict(schema='humanoiddojo-wuji-bank-download-v1',initial_state_version=bank,archive=str(target),bytes=size,sha256=h.hexdigest(),full_archive_verified=True,models_started=False)
    (output/'download.json').write_text(json.dumps(result,indent=2)+'\n');return result


def prepare(bank,archive,output):
    archive=Path(archive).expanduser().resolve(strict=True);output=new_output(output);spec=source(bank)
    if archive.is_relative_to(output.resolve()) or archive.stat().st_size!=spec['bytes'] or sha(archive)!=spec['sha256']:raise ValueError('Archive identity/path differs from selected bank')
    if bank=='english-assets':
        module=load('_wuji_verified_scene_assembler',ROOT/'tools/assemble_scene_bundle.py')
        result=module.assemble('fivefinger-cpu',archive,output)
        result.update(initial_state_version=bank,scope='Explicit English asset bank; separate initial conditions from fixed-delivery')
        (output/'WUJI_BANK_INSTALL.json').write_text(json.dumps(result,indent=2)+'\n');return result
    delivery_path=ROOT/'runtime/scene-bundles/fivefinger-cpu/DELIVERY.json';delivery=read(delivery_path)
    expected={'bundle/'+r['path']:r for r in delivery['included_files']}
    expected['DELIVERY.json']=dict(bytes=delivery_path.stat().st_size,sha256=sha(delivery_path))
    readme=ROOT/'runtime/scene-bundles/fivefinger-cpu/README.txt';expected['README.txt']=dict(bytes=readme.stat().st_size,sha256=sha(readme))
    inventory=read(ROOT/'resources/scene-bundles/fivefinger-cpu.json')['code_files'];python={r['path']:r for r in inventory if r['path'].endswith('.py')}
    output.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix=output.name+'.partial-',dir=output.parent));seen=set();code=[]
    try:
        with tarfile.open(archive,'r|gz') as stream:
            for member in stream:
                relative=safe_name(member.name)
                if not member.isfile() or member.name in seen or member.name not in expected:raise ValueError('Unknown/duplicate/nonregular original archive member')
                row=expected[member.name]
                if member.size!=row['bytes']:raise ValueError('Original member byte count differs')
                target=stage.joinpath(*relative.parts);target.parent.mkdir(parents=True,exist_ok=True);digest=hashlib.sha256()
                with stream.extractfile(member) as src,target.open('xb') as dst:
                    for block in iter(lambda:src.read(8<<20),b''):digest.update(block);dst.write(block)
                if digest.hexdigest()!=row['sha256']:raise ValueError('Original member checksum differs: '+member.name)
                if member.name.endswith('.py'):
                    pin=python.get(member.name)
                    if pin is None:raise ValueError('Uninventoried executable Python source')
                    source_file=ROOT/pin['source']
                    if sha(source_file)!=pin['sha256'] or digest.hexdigest()!=pin['sha256']:raise ValueError('Archive Python is not the selected frozen Git source')
                    shutil.copyfile(source_file,target)
                    code.append(dict(path=member.name,git_source=pin['source'],sha256=pin['sha256'],archive_bytes_exact=True))
                seen.add(member.name)
        if seen!=set(expected):raise ValueError('Original archive file inventory differs')
        result=dict(schema='humanoiddojo-wuji-fixed-bank-install-v1',initial_state_version=bank,archive_sha256=spec['sha256'],archive_bytes=spec['bytes'],files_verified=len(seen),
                    source_delivery_sha256=sha(delivery_path),python_sources=code,python_source_origin='Exact frozen Git code; each archived .py must match before copying',
                    original_delivery_and_task_metadata_unchanged=True,initial_bytes_transcoded=False,models_started=False)
        (stage/'WUJI_BANK_INSTALL.json').write_text(json.dumps(result,indent=2)+'\n');stage.rename(output);return result
    except BaseException:shutil.rmtree(stage);raise


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for name in ('download','prepare'):
        parser=sub.add_parser(name);parser.add_argument('--initial-state-version',choices=['fixed-delivery','english-assets'],default='fixed-delivery');parser.add_argument('--output',type=Path,required=True)
        if name=='download':parser.add_argument('--token-file',type=Path)
        else:parser.add_argument('--archive',type=Path,required=True)
    a=p.parse_args();result=download(a.initial_state_version,a.output,a.token_file) if a.action=='download' else prepare(a.initial_state_version,a.archive,a.output);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
