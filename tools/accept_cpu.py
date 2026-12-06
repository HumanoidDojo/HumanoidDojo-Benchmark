#!/usr/bin/env python3
"""Run the documented CPU acceptance using only this checkout and a pinned image.

Host requirements: Linux x86-64, system Python 3.10+, Docker. No pip installation
on the host. An output directory must be new and outside the checkout.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

REPORTS = {'verify': 'verification.json', 'verify-numbering': 'numbering-verification.json',
           'verify-scenes': 'scene-verification.json', 'data': 'data-run.json',
           'scene': 'scene-run.json', 'score': 'scoring-run.json'}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def preflight(repo, output):
    bundle = repo / 'benchmark'
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise ValueError('This locked CPU bundle requires Linux x86_64')
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise ValueError('Run with system Python: /usr/bin/python3 -I -B tools/accept_cpu.py ...')
    if output.exists(): raise ValueError('Output already exists; choose a new directory')
    if output.is_relative_to(repo) or repo.is_relative_to(output):
        raise ValueError('Output must be outside the checkout and cannot contain the checkout')
    if any(p.name.lower().startswith('dataset') for p in (output, *output.parents)):
        raise ValueError('Output cannot be inside a Dataset directory')
    if any(c in str(output) + str(repo) for c in ',\n\r'):
        raise ValueError('Docker bind paths cannot contain commas or newlines')
    if not (bundle/'isolated.sh').is_file(): raise ValueError('Missing benchmark/isolated.sh')
    manifest = json.loads((bundle/'manifests/package-files.json').read_text())
    for row in manifest:
        p = bundle / row['path']
        if not p.resolve().is_relative_to(bundle) or p.is_symlink():
            raise ValueError('Unsafe package path: '+row['path'])
        if not p.is_file(): raise ValueError('Missing package file: '+row['path'])
        if p.stat().st_size != row['bytes']:
            with p.open('rb') as f: is_lfs = f.read(100).startswith(b'version https://git-lfs.github.com/spec/v1')
            if is_lfs: raise ValueError('Git LFS object missing: '+row['path']+'; run git lfs pull first')
            raise ValueError('Unexpected file size: '+row['path'])
    image = (bundle/'runtime/image.txt').read_text().strip()
    if not re.fullmatch(r'[a-zA-Z0-9._/:-]+@sha256:[0-9a-f]{64}', image):
        raise ValueError('CPU image must be pinned by digest')
    ancestor = output.parent
    while not ancestor.exists(): ancestor = ancestor.parent
    if shutil.disk_usage(ancestor).free < 3*1024**3:
        raise ValueError('At least 3 GiB free space is required for reports and selected scene extraction')
    return bundle, image

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='new absolute directory outside the checkout')
    args = parser.parse_args()
    if not args.output.is_absolute(): parser.error('--output must be an absolute path')
    repo = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    bundle, image = preflight(repo, output)
    output.mkdir(parents=True, exist_ok=False)
    home = output/'host-cli-home'; home.mkdir()
    # Credentials are used only for the separate download stage, never forwarded here.
    env = {'PATH':'/usr/bin:/bin', 'HOME':str(home), 'DOCKER_CONFIG':str(home/'docker'),
           'LANG':'C.UTF-8', 'PYTHONNOUSERSITE':'1', 'PYTHONDONTWRITEBYTECODE':'1'}
    status = dict(status='running', scope='CPU install, task mapping, scene load and synthetic interfaces only',
                  started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  image=image, package_manifest_sha256=digest(bundle/'manifests/package-files.json'),
                  launcher_sha256=digest(Path(__file__).resolve()), steps=[],
                  gpu_training='not_run', policy_rollouts='not_run', independent_machine='not_claimed')
    def save(): (output/'acceptance.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
    save()
    try:
        inspect = subprocess.run(['/usr/bin/docker','--context','default','image','inspect',image],
                                 env=env, text=True, capture_output=True)
        if inspect.returncode:
            raise RuntimeError('Pinned image unavailable; first run: docker pull '+image)
        identity = json.loads(inspect.stdout)[0]
        status['image_id'] = identity['Id']; status['image_repo_digests'] = identity['RepoDigests']
        jobs = [('core','verify'), ('numbering','verify-numbering'), ('scenes','verify-scenes'),
                ('data','data'), ('scene-index','scene'), ('scene-materialize','scene'), ('score','score')]
        for label, mode in jobs:
            folder = output/label; folder.mkdir()
            if mode == 'data': shutil.copyfile(bundle/'examples/dataset.input.jsonl',folder/'dataset.input.jsonl')
            if mode == 'score': shutil.copyfile(bundle/'examples/observations.jsonl',folder/'observations.jsonl')
            if mode == 'scene':
                request = json.loads((bundle/'examples/scene-request.json').read_text())
                request['materialize'] = label=='scene-materialize'
                (folder/'scene-request.json').write_text(json.dumps(request,indent=2)+'\n')
            print('Starting '+label, flush=True)
            start=time.monotonic()
            with (folder/'console.log').open('w') as log:
                proc=subprocess.run(['/bin/bash',str(bundle/'isolated.sh'),mode,str(folder)],env=env,stdout=log,stderr=subprocess.STDOUT)
            receipt=folder/REPORTS[mode]
            result=json.loads(receipt.read_text()) if receipt.exists() else {}
            passed=proc.returncode==0 and result.get('status')=='passed'
            status['steps'].append(dict(name=label,mode=mode,status='passed' if passed else 'failed',
                                        exit_code=proc.returncode,seconds=round(time.monotonic()-start,3),
                                        report=str(receipt.relative_to(output))))
            save()
            if not passed: raise RuntimeError('Failed '+label+'; inspect '+str(folder/'console.log'))
            print('Passed '+label,flush=True)
        status['status']='passed'
    except BaseException as exc:
        status['status']='failed'; status['error']=str(exc)
        raise
    finally:
        status['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        save()
    print('CPU acceptance passed: '+str(output/'acceptance.json'))

if __name__=='__main__':
    try: main()
    except (ValueError, RuntimeError, OSError) as exc:
        print('ERROR: '+str(exc),file=sys.stderr);sys.exit(1)
