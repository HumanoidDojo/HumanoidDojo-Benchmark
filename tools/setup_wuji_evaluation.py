"""Create the independent Wuji CPU Conda worker; never modify Main/model envs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix',type=Path,default=ROOT/'envs/eval-wuji')
    parser.add_argument('--conda',default='conda')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    prefix=args.prefix.expanduser().absolute()
    requirement=ROOT/'environments/conda/wuji/requirements.txt'
    original=ROOT/'runtime/scene-bundles/fivefinger-render-control/runtime/requirements.lock'
    commands=[[args.conda,'create','-y','--copy','--prefix',str(prefix),
               '--override-channels','-c','defaults','python=3.11','pip'],
              [str(prefix/'bin/python'),'-I','-m','pip','install','--only-binary=:all:',
               '--no-deps','--require-hashes','--force-reinstall','--index-url','https://pypi.org/simple',
               '--report',str(prefix/'wuji-original-wheels.json'),'-r',str(original)],
              [str(prefix/'bin/python'),'-I','-m','pip','install','--only-binary=:all:',
               '--index-url','https://pypi.org/simple','--report',str(prefix/'wuji-archive-wheels.json'),'-r',str(requirement)],
              [str(prefix/'bin/python'),'-I','-m','pip','check']]
    if args.dry_run:
        print(json.dumps(dict(prefix=str(prefix),commands=commands,training_started=False,gpu_used=False),indent=2));return
    if prefix.exists():raise ValueError('Use a new independent Wuji prefix; existing environments are never overwritten')
    for command in commands:subprocess.run(command,check=True)
    code="import importlib.metadata as m,json,platform; print(json.dumps(dict(python=platform.python_version(),packages={k:m.version(k) for k in ['numpy','onnxruntime','mujoco','scipy','PyYAML','zstandard']})))"
    versions=json.loads(subprocess.check_output([str(prefix/'bin/python'),'-I','-B','-c',code],text=True))
    report=dict(schema='humanoiddojo-wuji-conda-install-v1',**versions,
                source_requirements='runtime/scene-bundles/fivefinger-render-control/runtime/requirements.lock',
                requirements_sha256=hashlib.sha256(requirement.read_bytes()).hexdigest(),
                original_requirements_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                scope='Entire original cp311 control wheel lock checked with require-hashes; extra zstandard supports dense archives. Original Python patch was not declared and resolved Conda patch is recorded; no original container/TRT equivalence is inferred.',
                gpu_used=False,model_environment_modified=False,main_sim_environment_modified=False,
                control_equivalence_verified=False)
    (prefix/'wuji-install.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
