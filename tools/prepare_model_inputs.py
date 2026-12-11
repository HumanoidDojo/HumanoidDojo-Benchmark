"""Run the retained original initial-weight conversion in the selected model Conda."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def fastwam_local_config(text,foundation):
    replacements={'model_id: Wan-AI/Wan2.2-TI2V-5B':'model_id: '+json.dumps(str(foundation)),
                  'tokenizer_model_id: Wan-AI/Wan2.2-TI2V-5B':'tokenizer_model_id: '+json.dumps(str(foundation)),
                  'redirect_common_files: true':'redirect_common_files: false'}
    lines=text.splitlines()
    for old,new in replacements.items():
        if lines.count(old)!=1:raise ValueError('Original FastWAM resource configuration changed: '+old.split(':')[0])
        lines[lines.index(old)]=new
    return '\n'.join(lines)+'\n'


def prepare(model,prefix,source,output,gpu=None,dry_run=False):
    prefix=Path(prefix).expanduser().absolute();source=Path(source).expanduser().resolve(strict=True)
    output=Path(output).expanduser().resolve()
    if not (prefix/'conda-meta').is_dir() or not (prefix/'bin/python').is_file():raise ValueError('Select the method Conda prefix')
    if (output.exists() or ROOT.is_relative_to(output) or output.is_relative_to(source) or source.is_relative_to(output)
        or (output.is_relative_to(ROOT) and not output.is_relative_to(ROOT/'models'))):
        raise ValueError('Use a new model-output directory disjoint from the inputs and source tree')
    native=ROOT/'portable/native/sources'
    python=prefix/'bin/python'
    env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    for key in ['PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','LD_PRELOAD']:env.pop(key,None)
    if model=='XiaomiXR1':
        if gpu is not None or not source.is_file():raise ValueError('Xiaomi conversion takes the official model_states.pt and runs on CPU')
        official=next(row for row in json.loads((ROOT/'resources/xiaomi-files.json').read_text())['files'] if row['path']=='model_states.pt')
        source_hash=None if dry_run else sha(source)
        if not dry_run and (source.stat().st_size!=official['bytes'] or source_hash!=official['sha256']):
            raise ValueError('Use the fixed official Xiaomi base checkpoint; this input differs')
        script=native/'xiaomi-source/tools/widen_action_dim.py';target=output/'model_states_sonic80.pt'
        command=[str(python),'-I','-B',str(script),'--input',str(source),'--output',str(target),'--action-dim','80','--n-choices','5']
        env['CUDA_VISIBLE_DEVICES']='';config=None
        details=dict(original_zero_extension=True,original_action_dim=60,target_action_dim=80,
                     source_weights_sha256=source_hash,source_identity_verified=not dry_run)
    else:
        if gpu is None or not str(gpu).isdigit() or not source.is_dir():raise ValueError('FastWAM requires an explicit --gpu and the verified Wan foundation directory')
        for name in ['Wan2.2_VAE.pth','models_t5_umt5-xxl-enc-bf16.pth','diffusion_pytorch_model.safetensors.index.json','google/umt5-xxl/spiece.model']:
            if not (source/name).is_file():raise ValueError('Missing original Wan component: '+name)
        script=native/'fastwam-source/scripts/preprocess_action_dit_backbone.py';target=output/'ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt'
        original_config=native/'fastwam-source/configs/model/fastwam.yaml'
        config=fastwam_local_config(original_config.read_text(),source)
        command=[str(python),'-B',str(script),'--model-config',str(output/'model-local.yaml'),'--output',str(target),
                 '--device','cuda','--dtype','bfloat16','--apply-alpha-scaling','true']
        env.update(CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(native/'fastwam-source/src'),
                   DIFFSYNTH_SKIP_DOWNLOAD='true',DIFFSYNTH_MODEL_BASE_PATH=str(output/'cache'),
                   HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        details=dict(original_config_sha256=sha(original_config),
                     resource_changes={'model_id':str(source),'tokenizer_model_id':str(source),'redirect_common_files':False},
                     original_generator_math_modified=False,original_dtype='bfloat16',alpha_scaling=True)
    report=dict(model=model,command=command,conda_prefix=str(prefix),source=str(source),output=str(target),
                script_sha256=sha(script),details=details,training_started=False,
                conversion_completed=False,gpu=None if model=='XiaomiXR1' else str(gpu))
    if dry_run:
        print(json.dumps(report,indent=2));return
    if model=='FastWAM':
        query=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        row=next((line.split(',') for line in query.splitlines() if line.split(',')[0].strip()==str(gpu)),None)
        if row is None or int(row[1])>1500 or int(row[2])!=0:raise ValueError('Selected GPU is occupied; do not stop another workload')
    output.mkdir(parents=True)
    if config is not None:(output/'model-local.yaml').write_text(config)
    (output/'preparation-plan.json').write_text(json.dumps(report,indent=2)+'\n')
    with (output/'prepare.log').open('w') as log:
        child=subprocess.Popen(command,env=env,cwd=output,stdout=log,stderr=subprocess.STDOUT)
        (output/'process.json').write_text(json.dumps(dict(pid=child.pid,command=command))+'\n')
        code=child.wait()
    report.update(returncode=code,conversion_completed=code==0)
    if code==0:
        if not target.is_file() or not target.stat().st_size:raise ValueError('Original converter did not save its output')
        report.update(output_bytes=target.stat().st_size,output_sha256=sha(target))
    (output/'preparation.json').write_text(json.dumps(report,indent=2)+'\n')
    if code:raise ValueError('Original converter failed; preserve prepare.log and use a new output directory')
    print(json.dumps(dict(prepared=True,model=model,weights=str(target),training_started=False)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=['FastWAM','XiaomiXR1'])
    p.add_argument('--env-prefix',type=Path,required=True)
    p.add_argument('--source-input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();prepare(a.model,a.env_prefix,a.source_input,a.output,a.gpu,a.dry_run)


if __name__=='__main__':main()
