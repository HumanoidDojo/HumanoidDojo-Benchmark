"""Official PolicyClient adapter; no replacement model or preprocessing logic."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from common import CODE, observation, action_chunk
from trial_control import read_json
sys.path.insert(0,str(CODE))
from gr00t.policy.server_client import PolicyClient

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run',type=Path,required=True)
p.add_argument('--host',default='127.0.0.1')
p.add_argument('--port',type=int,default=5557)
a=p.parse_args()
with PolicyClient(host=a.host,port=a.port,timeout_ms=120000) as policy:
    deadline=time.monotonic()+300
    while not policy.ping():
        if time.monotonic()>deadline:raise TimeoutError('Official policy server startup exceeded 300 s')
        time.sleep(1)
    config=policy.get_modality_config()
    assert config['action'].delta_indices==list(range(64))
    assert config['action'].modality_keys==['motion_token','left_hand_joints','right_hand_joints']
    (a.run/'client_ready.json').write_text(json.dumps({'official_policy_client':True}))
    last=-1
    last_epoch=None
    while not (a.run/'stop').exists():
        request=a.run/'observation.npz'
        if not request.exists():time.sleep(.01);continue
        with np.load(request,allow_pickle=False) as z:
            ident=int(z['request_id']);frame=int(z['frame']);state=z['state'].copy();rgb=z['rgb'].copy()
            epoch=str(z['epoch'])
        if ident==last:time.sleep(.005);continue
        status=read_json(a.run/'trial_status.json')
        if epoch!=status.get('epoch') or status.get('phase') not in ('starting','running'):
            time.sleep(.01);continue
        if epoch!=last_epoch:
            policy.reset()
            last_epoch=epoch
        t=time.monotonic()
        actions,_=policy.get_action(observation(rgb,state))
        chunk=action_chunk(actions)
        with (a.run/'prediction.tmp').open('wb') as f:
            np.savez(f,action=chunk,request_id=ident,frame=frame,epoch=epoch,inference_s=time.monotonic()-t)
        os.replace(a.run/'prediction.tmp',a.run/'prediction.npz')
        print(json.dumps(dict(request_id=ident,epoch=epoch,observation_frame=frame,inference_s=time.monotonic()-t)),flush=True)
        last=ident
