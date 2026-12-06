"""Read the shared allocation policy only for new claims and new GPU services."""
from pathlib import Path
import json
import os
import signal
import socket
import subprocess
import sys
import time

ROOT=Path('@WORKSPACE@/runtime/xr1-741/active')
QUEUE=ROOT/'queues/outcome_v1'
POLICY=ROOT/'offline_eval_20261202/gpu-policy.json'
_foreign_cache=(-1,{})

def configuration():
    return json.loads(POLICY.read_bytes()) if POLICY.exists() else None

def new_device_allowed(host,uuid,policy=None):
    p=configuration() if policy is None else policy
    return p is None or uuid in p['allowed'].get(host,[])

def foreign_apps():
    global _foreign_cache
    now=time.monotonic()
    if now-_foreign_cache[0]<3:return _foreign_cache[1]
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=8)
    found={}
    for line in raw.splitlines():
        uuid,pid=[v.strip() for v in line.split(',',1)]
        try:args=(Path('/proc')/pid/'cmdline').read_bytes()
        except OSError:args=b''
        # Other projects and side experiments keep their own allocation.
        if str(QUEUE/'attempts').encode() not in args:found.setdefault(uuid,[]).append(int(pid))
    _foreign_cache=(now,found)
    return found

def claim_allowed(host,cards):
    policy=configuration()
    if policy is None:return True
    devices={c['uuid'] for c in cards if c is not None}
    if not devices:return True  # a CPU coordinator claims no physical device
    if any(not new_device_allowed(host,u,policy) for u in devices):return False
    try:return not devices.intersection(foreign_apps())
    except (OSError,ValueError,subprocess.SubprocessError):return False

def grandfathered(host,uuid,key,token,policy):
    grant=policy.get('grandfather',{}).get(token)
    if not grant or grant['host']!=host or uuid not in grant['devices'] or grant['key']!=key:return False
    data=json.loads((QUEUE/'queue.json').read_bytes())
    job=data['jobs'].get(key,{})
    return not job.get('finished') and (job.get('lease') or {}).get('token')==grant.get('parent',token)

def enforce_launch(command,parent):
    policy=configuration()
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if policy is None or not visible or visible=='-1':return
    location=None
    for flag in ('--spec','--stats','--output'):
        if flag in command:
            candidate=Path(command[command.index(flag)+1])
            try:relative=candidate.relative_to(QUEUE/'attempts')
            except ValueError:continue
            if len(relative.parts)>=4:
                location=(candidate,relative.parts);break
    if location is None:return
    candidate,parts=location;key='/'.join(parts[:2]);token=parts[2]
    host=socket.gethostname();devices=[u.strip() for u in visible.split(',') if u.strip()]
    if not all(u.startswith('GPU-') for u in devices):
        if '--gpu' not in command:raise SystemExit('Cannot resolve physical device policy')
        index=command[command.index('--gpu')+1]
        devices=[policy['inventory'][host][index]]
    legacy=all(grandfathered(host,u,key,token,policy) for u in devices)
    permitted=all(new_device_allowed(host,u,policy) for u in devices)
    reason=None
    if not legacy and not permitted:reason=policy.get('instruction','device is not enabled for new work')
    elif not legacy:
        try:
            if set(devices).intersection(foreign_apps()):reason='selected device is occupied by another project'
        except (OSError,ValueError,subprocess.SubprocessError):reason='device occupancy could not be verified'
    if reason is None:return
    record=dict(at=time.time(),host=host,devices=devices,key=key,token=token,reason=reason)
    component=QUEUE/'attempts'/key/token/'service'
    if component.is_dir():
        temp=component/('device-policy-wait.'+str(os.getpid())+'.tmp')
        temp.write_text(json.dumps(record)+'\n');os.replace(temp,component/'device-policy-wait.json')
    print('DEVICE_POLICY_WAIT '+json.dumps(record),flush=True)
    # A legacy per-card worker has now finished its old job and is starting a
    # new GPU service. Its supervisor can reload the claim filter safely.
    try:
        args=(Path('/proc')/str(parent)/'cmdline').read_bytes().split(b'\0')
        single=(str(ROOT/'releases/outcome_compact_v2_20261202/scene_queue.py').encode() in args and b'worker' in args and b'--policy-gpu' in args)
        peer=str(ROOT/'offline_eval_20261202/task_workers_8479/task_worker.py').encode() in args
        if os.getppid()==parent and (single or peer):os.kill(parent,signal.SIGTERM)
    except OSError:pass
    raise SystemExit(125)
