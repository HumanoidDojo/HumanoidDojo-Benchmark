"""Install the exact original native-v4 FusedAdam artifact and check its Conda ABI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]
LOCK=ROOT/'environments/conda/XiaomiXR1/native-v4-extension-lock.json'
VIDEO=ROOT/'environments/conda/native-video/runtime-lock.json'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def inspect_artifact(path,lock):
    if path.stat().st_size!=lock['artifact']['bytes'] or sha(path)!=lock['artifact']['sha256']:
        raise ValueError('Native extension archive differs from the fixed project artifact')
    directory=lock['artifact']['directory'];expected={directory+'/'+row['path']:row for row in lock['files']}
    expected[directory+'/manifest.json']={'sha256':lock['manifest_sha256']}
    with zipfile.ZipFile(path) as archive:
        infos=archive.infolist()
        if len(infos)!=len(expected) or {row.filename for row in infos}!=set(expected):
            raise ValueError('Unexpected native extension archive inventory')
        for info in infos:
            relative=Path(info.filename)
            if relative.is_absolute() or '..' in relative.parts or stat.S_ISLNK(info.external_attr>>16):
                raise ValueError('Unsafe native extension archive member')
            data=archive.read(info)
            if hashlib.sha256(data).hexdigest()!=expected[info.filename]['sha256']:
                raise ValueError('Native extension artifact payload differs')
        binary=archive.read(directory+'/fused_adam.so')
        if hashlib.sha256(binary).hexdigest()!=lock['original_binary_sha256']:
            raise ValueError('The original frozen train.py binary hash would fail')
    return expected


ABI=r'''
from pathlib import Path
import importlib.metadata as metadata,json,platform,sys
import torch
from torch.utils.cpp_extension import _import_module_from_library
expected=json.loads(sys.argv[2]);prefix=Path(sys.argv[3])
if Path(sys.prefix).absolute()!=prefix.absolute():raise ValueError('Wrong Conda interpreter prefix')
actual=dict(python=platform.python_version(),torch=torch.__version__,torch_cuda=torch.version.cuda,deepspeed=metadata.version('deepspeed'))
if any(actual[k]!=expected[k] for k in actual):raise ValueError('Original extension requires matching Python/Torch/CUDA/DeepSpeed: '+repr(actual))
module=_import_module_from_library('fused_adam',sys.argv[1],True)
if not hasattr(module,'multi_tensor_adam'):raise ValueError('Missing original FusedAdam entry')
if torch.cuda.is_initialized():raise ValueError('CPU ABI check unexpectedly created a CUDA context')
print(json.dumps(dict(passed=True,actual=actual,module=str(Path(module.__file__).absolute()),gpu_context_created=False,optimizer_created=False,training_started=False)))
'''


def install(artifact,prefix,runtime,output):
    artifact=Path(artifact).expanduser().resolve(strict=True)
    prefix=Path(prefix).expanduser().absolute();runtime=Path(runtime).expanduser().resolve(strict=True)
    output=Path(output).expanduser().resolve()
    if not (prefix/'conda-meta').is_dir() or not (prefix/'bin/python').is_file():
        raise ValueError('Select the original Xiaomi model Conda environment')
    if (output.exists() or ROOT.is_relative_to(output) or output.is_relative_to(runtime)
        or (output.is_relative_to(ROOT) and output.relative_to(ROOT).parts[0] not in ['envs','runs'])):
        raise ValueError('Use a new output directory under envs/runs or outside the checkout')
    lock=json.loads(LOCK.read_text());members=inspect_artifact(artifact,lock)
    lib=runtime/'lib/libstdc++.so.6'
    expected=next(row['sha256'] for row in json.loads(VIDEO.read_text())['original_runtime_files'] if row['path']=='lib/libstdc++.so.6')
    if not lib.is_file() or sha(lib)!=expected:
        raise ValueError('Use the verified original libstdc++ runtime from tools/setup_training_runtime.py')
    output.mkdir(parents=True)
    with zipfile.ZipFile(artifact) as archive:
        directory=lock['artifact']['directory']
        for name in members:
            relative=Path(name).relative_to(directory);target=output/relative
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(archive.read(name))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
             LD_PRELOAD=str(lib),LD_LIBRARY_PATH=str(runtime/'lib')+os.pathsep+str(prefix/'lib'))
    for name in ['PYTHONPATH','PYTHONHOME','VIRTUAL_ENV']:env.pop(name,None)
    probe=subprocess.run([str(prefix/'bin/python'),'-I','-B','-c',ABI,str(output),
                          json.dumps(lock['validated_target']),str(prefix)],env=env,
                         stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    (output/'abi-check.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:
        raise ValueError('Native extension CPU import/ABI check failed; see '+str(output/'abi-check.log'))
    receipt=json.loads(probe.stdout.splitlines()[-1]);assert receipt['passed']
    receipt.update(schema='humanoiddojo-installed-native-v4-adam-v1',
                   artifact_sha256=sha(artifact),lock_sha256=sha(LOCK),
                   original_binary_sha256=sha(output/'fused_adam.so'),runtime=str(runtime),
                   original_frozen_train_binary_guard_unchanged=True,
                   sources_and_notices_preserved=True,source_model_weights_included=False,
                   gpu_optimizer_validation=False)
    (output/'installation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(passed=True,resource_argument='fused_adam='+str(output),
                          receipt=str(output/'installation.json'),gpu_used=False),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['artifact','env-prefix','runtime','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();install(a.artifact,a.env_prefix,a.runtime,a.output)


if __name__=='__main__':main()
