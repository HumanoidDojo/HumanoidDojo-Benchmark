"""Run only the authorized H01 diagnostic after local inference has passed."""
import json
import argparse
import hashlib
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

parser=argparse.ArgumentParser(description='H01 diagnostic closed-loop and independent physical replay; no formal score denominator')
parser.add_argument('--workspace',required=True,type=Path)
parser.add_argument('--run-name',required=True)
parser.add_argument('--inference',default='runs/inference-v1/inference.json')
parser.add_argument('--allow-desktop-process',action='append',default=[])
args=parser.parse_args()
if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',args.run_name):parser.error('Use a simple new run name')
D=args.workspace.resolve(strict=True)
CONTROL=D/'control';CONTROL.mkdir(exist_ok=True)
BASE='runs/'+args.run_name
if (D/BASE).exists():parser.error('Run directory already exists')
STAGE=args.run_name+'-stage.json'

def write(name,value):
    (CONTROL/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def failed(kind,error,tb):
    path=CONTROL/STAGE
    previous=json.loads(path.read_text()) if path.exists() else None
    write(path.name,dict(status='failed',error=repr(error),previous_stage=previous,formal_denominator=0))
    sys.__excepthook__(kind,error,tb)
sys.excepthook=failed

started=time.monotonic()
inference_path=(D/args.inference).resolve(strict=True)
if not inference_path.is_relative_to(D):raise ValueError('Inference receipt must be in this explicit workspace')
inference=json.loads(inference_path.read_text())
expected=hashlib.sha256((D/'checkpoint/integrity.json').read_bytes()).hexdigest()
if inference.get('status')!='passed' or inference.get('checkpoint_manifest_sha256')!=expected:
    raise ValueError('A passed local inference receipt for this exact checkpoint is required')
binding=D/'checkpoint/reference-binding.json'
if binding.exists() and inference.get('checkpoint_binding_sha256')!=hashlib.sha256(binding.read_bytes()).hexdigest():
    raise ValueError('Reference checkpoint binding differs from inference receipt')
if len(inference.get('predictions',[]))!=3 or any(row['shape']!=[30,78] or row['finite'] is not True for row in inference['predictions']):
    raise ValueError('Three validated real-observation predictions are required')
active_started=time.monotonic()
inputs=json.loads((D/'inputs.json').read_text())
for key in ['policy_image','renderer_image','control_image']:
    image=inputs[key]
    if not re.fullmatch(r'sha256:[0-9a-f]{64}',image):raise ValueError('Immutable image ID required: '+key)
    check=subprocess.run(['docker','--context','default','image','inspect',image],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
    if check.returncode:raise RuntimeError('Required image is not installed: '+key+' '+image)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpu_guard import check_gpu
admitted=check_gpu(desktop_processes=args.allow_desktop_process)
if shutil.disk_usage(D).free<10_000_000_000:raise RuntimeError('Insufficient dense-evidence workspace')
root=D/BASE
root.mkdir(parents=True,exist_ok=False)
(root/'gpu-admission.json').write_text(json.dumps(dict(desktop_processes=admitted),indent=2)+'\n')
for name in ['policy','render']:(root/'ipc'/name).mkdir(parents=True)

def launch(mode,output,extra=()):
    cmd=['/usr/bin/python3','-I','-B',str(Path(__file__).with_name('launch.py')),mode,'--workspace',str(D),'--output',output,*extra]
    subprocess.run(cmd,check=True)

services=[]
try:
    write(STAGE,dict(status='starting_services',root=str(root)))
    for mode in ['renderer','policy']:
        output=BASE+'/'+mode
        launch(mode,output,['--ipc-root',BASE+'/ipc'])
        services.append(D/output)
    write(STAGE,dict(status='running_capture',root=str(root)))
    launch('capture',BASE+'/capture',['--ipc-root',BASE+'/ipc'])
finally:
    for name in ['policy','render']:(root/'ipc'/name/'STOP').write_text('Pipeline cleanup\n')
    for directory in services:
        cid=(directory/'container-id.txt').read_text().strip()
        try:subprocess.run(['docker','--context','default','wait',cid],timeout=30,check=True,stdout=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:subprocess.run(['docker','--context','default','stop','--time','10',cid],check=True,stdout=subprocess.DEVNULL)
        with (directory/'full-container.log').open('w') as f:
            subprocess.run(['docker','--context','default','logs',cid],check=True,stdout=f,stderr=subprocess.STDOUT)
        state=json.loads(subprocess.check_output(['docker','--context','default','inspect',cid]))[0]['State']
        (directory/'final-state.json').write_text(json.dumps(state,indent=2)+'\n')
        subprocess.run(['docker','--context','default','rm',cid],check=True,stdout=subprocess.DEVNULL)

write(STAGE,dict(status='running_score_replay',root=str(root)))
launch('replay',BASE+'/replay',['--capture',BASE+'/capture'])
run=json.loads((root/'capture/run.json').read_text())
score=json.loads((root/'capture/online-score.json').read_text())
replay=json.loads((root/'replay/replay.json').read_text())
render=json.loads((root/'renderer/renderer-final.json').read_text())
service_exits=[json.loads((directory/'final-state.json').read_text()) for directory in services]
passed=(all(x['ExitCode']==0 and not x['OOMKilled'] for x in service_exits) and run['status']=='captured' and run['policy_calls']>0 and run['scored_step']>0 and score['execution_valid'] is True and replay['status']=='passed' and render['frames']==run['policy_calls'])
result=dict(status='passed' if passed else 'failed',scope='H01 historical 40000-step reference pipeline; not current V4 baseline' if binding.exists() else 'H01 50-step-checkpoint diagnostic pipeline; not formal baseline evaluation',checkpoint_kind=inference['checkpoint_kind'],task_success=score['success'],task_status=score['status'],stage_score=score['official_score'],policy_calls=run['policy_calls'],physics_steps=run['global_step'],scored_physics_steps=run['scored_step'],renderer_frames=render['frames'],score_replay_equal=replay['score_projection_equal'],formal_denominator=0,initial_independence='not_fully_proven',wall_seconds=time.monotonic()-active_started,prerequisite_wait_s=active_started-started,root=str(root))
write(STAGE,result)
if not passed:raise RuntimeError('Diagnostic acceptance failed; inspect retained evidence')
print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
