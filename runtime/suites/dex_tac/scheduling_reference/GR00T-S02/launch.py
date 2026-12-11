"""Launch official GR00T N1.7 server, matching Isaac camera, and S02 autonomous scene."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from common import HERE, TELEOP, ROOT, JOB, MODEL, CODE, POLICY_PYTHON, SIM_PYTHON, ISAAC_PYTHON


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-path',type=Path,default=MODEL)
    p.add_argument('--headless',action='store_true')
    p.add_argument('--policy-device',choices=['cuda:0','cpu'],default='cuda:0')
    p.add_argument('--duration',type=float,default=180.)
    p.add_argument('--trials',type=int,default=10)
    p.add_argument('--auto-start',action='store_true',help='Batch mode: start/reset automatically and exit after all trials')
    p.add_argument('--no-open-dashboard',action='store_true',help='Serve the Industry evidence dashboard without opening a browser tab')
    p.add_argument('--replan-frames',type=int,default=24)
    p.add_argument('--port',type=int,default=5557)
    p.add_argument('--external-policy-server',action='store_true',help='Use an already running official server on localhost --port')
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--check',action='store_true',help='Validate local files/configuration and report GPU availability; do not launch')
    p.add_argument('--wait-for-gpu',action='store_true')
    a=p.parse_args()
    if a.trials < 1 or a.duration <= 0:p.error('trials and duration must be positive')
    if not 1<=a.replan_frames<=32:p.error('--replan-frames must be 1..32')
    cfg=json.loads((a.model_path/'config.json').read_text())
    proc=json.loads((a.model_path/'processor_config.json').read_text())['processor_kwargs']
    assert cfg['action_horizon']==proc['max_action_horizon']==64 and cfg['num_inference_timesteps']==4
    assert proc['use_percentiles'] and proc['clip_outliers'] and proc['letter_box_transform']
    cosmos=Path.home()/'.cache/huggingface/hub/models--nvidia--Cosmos-Reason2-2B/snapshots/9ce19a195e423419c349abfc86fd07178b230561/model.safetensors'
    if not a.external_policy_server and not cosmos.is_file():
        raise FileNotFoundError(f'Official Cosmos backbone cache is missing: {cosmos}')
    index=json.loads((a.model_path/'model.safetensors.index.json').read_text())
    for name in set(index['weight_map'].values()):assert (a.model_path/name).is_file()
    for path in [POLICY_PYTHON,SIM_PYTHON,ISAAC_PYTHON,CODE/'gr00t/eval/run_gr00t_server.py']:
        if not path.exists():raise FileNotFoundError(path)
    def free_gpu():
        return int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    needed=5000 if a.external_policy_server or a.policy_device=='cpu' else 12000
    available=free_gpu()
    print(f'GPU0 free: {available} MiB; startup threshold: {needed} MiB',flush=True)
    if a.check:
        print(json.dumps(dict(model=str(a.model_path),official_entry=str(CODE/'gr00t/eval/run_gr00t_server.py'),
          horizon=64,action_dim=104,state_dim=72,flow_steps=4,renderer='Isaac RTX matching training',
          gpu_ready=available>=needed),indent=2));return
    while available<needed:
        if not a.wait_for_gpu:
            raise RuntimeError(f'GPU0 has only {available} MiB free; close unused GPU applications or add --wait-for-gpu. No other processes were stopped.')
        print('Waiting for GPU memory; Ctrl+C cancels.',flush=True);time.sleep(15);available=free_gpu()
    for port in ([17556,17557] if a.external_policy_server else [a.port,17556,17557]):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            sock.bind(('127.0.0.1',port))
    out=(a.output_dir or HERE/'runs'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S')).resolve()
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
      HF_HUB_CACHE=str(Path.home()/'.cache/huggingface/hub'),NO_ALBUMENTATIONS_UPDATE='1',
      TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
      OPENBLAS_NUM_THREADS='4',OMNI_KIT_ACCEPT_EULA='YES',
      PYTHONPATH=os.pathsep.join([str(HERE/'runtime_deps'),str(CODE),str(HERE),os.environ.get('PYTHONPATH','')]))
    env['GROOT_RUN_DIR']=str(out)
    children=[];logs=[]
    def start(name,command):
        log=(out/(name+'.log')).open('w');logs.append(log)
        child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT)
        children.append((name,child));return child
    def alive():
        for name,child in children:
            if child.poll() is not None:raise RuntimeError(f'{name} exited ({child.returncode}); see {out/(name+".log")}')
    def wait_file(path,timeout=300):
        until=time.monotonic()+timeout
        while not path.exists():
            alive()
            if time.monotonic()>until:raise TimeoutError(f'Waiting for {path}')
            time.sleep(.25)
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    (out/'launch.json').write_text(json.dumps(dict(model=str(a.model_path),official_server=True,
        flow_steps=4,horizon=64,replan_frames=a.replan_frames,external_policy_server=a.external_policy_server,
        trials=a.trials,duration=a.duration,auto_start=a.auto_start,early_termination=False),indent=2))
    try:
        print('Logs:',out,flush=True)
        if not a.external_policy_server:
            server=start('server',[str(POLICY_PYTHON),'-u',str(CODE/'gr00t/eval/run_gr00t_server.py'),
              '--model-path',str(a.model_path),'--embodiment-tag','NEW_EMBODIMENT','--device',a.policy_device,
              '--host','127.0.0.1','--port',str(a.port)])
            env['GROOT_SERVER_PID']=str(server.pid)
        start('client',[str(POLICY_PYTHON),'-u',str(HERE/'policy_client.py'),'--run',str(out),'--port',str(a.port)])
        wait_file(out/'client_ready.json')
        scene_cmd=[str(SIM_PYTHON),'-u',str(HERE/'scene.py'),'--run',str(out),
                   '--duration',str(a.duration),'--trials',str(a.trials),'--replan-frames',str(a.replan_frames)]
        if a.headless:scene_cmd.append('--headless')
        if a.auto_start:scene_cmd.append('--auto-start')
        if a.no_open_dashboard:scene_cmd.append('--no-open-dashboard')
        scene=start('scene',scene_cmd)
        wait_file(out/'scene_ready.json')
        source=json.loads((out/'scene_ready.json').read_text())['model']
        start('isaac',[str(ISAAC_PYTHON),'-u',str(HERE/'isaac_camera.py'),'--run',str(out),'--model',source])
        wait_file(out/'renderer_ready.json')
        (out/'processes.json').write_text(json.dumps({n:c.pid for n,c in children},indent=2))
        print('Isaac head camera ready. S: start when SONIC ready; R: reset scene + SONIC; Esc: exit.',flush=True)
        dashboard=out/'dashboard.json'
        if dashboard.exists():print('Evidence dashboard:',json.loads(dashboard.read_text()).get('url'),flush=True)
        while scene.poll() is None:
            for name,child in children:
                if child is not scene and child.poll() is not None:raise RuntimeError(f'{name} exited; see {out/(name+".log")}')
            time.sleep(.25)
        if scene.returncode:raise RuntimeError(f'Scene exited ({scene.returncode}); see {out/"scene.log"}')
        result=out/'result.json'
        if result.exists():print(result.read_text(),flush=True)
    finally:
        (out/'stop').touch()
        for name,child in reversed(children):
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGINT)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        for log in logs:log.close()
        (out/'exit_codes.json').write_text(json.dumps({n:c.returncode for n,c in children},indent=2))

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('Deployment stopped.',flush=True)
