"""Unpaced lossless physics collection with shared Isaac RGB and batch-8 Psi0.

Only private Unix IPC is used. Quality scoring is a separate CPU operation.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from fullspeed import read, write, file_sha


def paths(config):
    sys.path[:0]=[config['scoring_dir'],config['humanoidbench_dir'],config['batch_dir'],config['controller_dir']]


def load_environment(task):
    import copy
    import mujoco as mj
    import numpy as np
    from h05_binding import resolve_task
    from humanoidbench.env import SceneEnv
    from humanoidbench.magnetic_board import MagneticBoard
    from humanoidbench.whiteboard import Whiteboard
    if file_sha(task['model'])!=task['model_sha256']:raise ValueError('Compiled dynamics model checksum mismatch')
    # The recorder later serializes this same episode-local asset dictionary.
    task['task'] = resolve_task(task['task'])
    env=SceneEnv.__new__(SceneEnv)
    env.scene=task['scene'];env.robot=True;env.task=copy.deepcopy(task['task'])
    env.model_path=Path(task['model']);env.model=mj.MjModel.from_binary_path(task['model']);env.data=mj.MjData(env.model)
    if not np.isclose(env.model.opt.timestep,.002,atol=1e-12,rtol=0):raise ValueError('Physics timestep differs from admitted 0.002s')
    env.size=task['size'];env.catalog=task['interaction_catalog']
    env.magnet=MagneticBoard(env.model);env.whiteboard=Whiteboard(env.model)
    env._renderer=None;env._resolution=None;env.layout_deleted=set()
    env.camera_id=int(task['camera_id'])
    if env.model.ncam<1:raise ValueError('No admitted ego camera')
    env.options=mj.MjvOption();env.options.geomgroup[:]=1;env.options.geomgroup[[2,5]]=0;env.options.sitegroup[:]=0
    env.scene_appearance={'renderer':'Isaac Sim RTX','model_sha256':task['model_sha256']}
    return env


def restore(env,adapter,case):
    import mujoco as mj
    import numpy as np
    if file_sha(case['path'])!=case['sha256']:raise ValueError('Frozen initial state checksum mismatch')
    with np.load(case['path'],allow_pickle=False) as packet:
        for name in ('body_pos','body_quat','geom_pos','geom_quat','geom_rgba','geom_group','geom_contype','geom_conaffinity'):
            getattr(env.model,name)[:]=packet['model_'+name]
        mj.mj_setConst(env.model,env.data)
        for name in ('qpos','qvel','act','ctrl','qacc_warmstart','mocap_pos','mocap_quat','eq_active'):
            getattr(env.data,name)[:]=packet['data_'+name]
        env.whiteboard.reset(env.model);env.whiteboard.erased[:]=packet['ink_erased']
        for erased,gid in zip(env.whiteboard.erased,env.whiteboard.geoms,strict=True):
            if erased:env.model.geom_rgba[gid,3]=0
        env.magnet.previous[:]=packet['magnet_previous'];env.magnet.previous_drag[:]=packet['magnet_previous_drag']
        env.data.time=0.
    adapter.hand_targets[:]=env.data.qpos[adapter.qa[29:]];adapter.last_command=None
    mj.mj_forward(env.model,env.data)
    if adapter.data is not env.data or adapter.grasp_assist.data is not env.data:raise ValueError('Controller references discarded MjData')


def settle(env,adapter,encoder,controller):
    import numpy as np
    pose=env.data.qpos[adapter.qa].copy();q=np.tile(pose[:29],(10,1));dq=np.zeros_like(q)
    root=slice(adapter.rootqa+3,adapter.rootqa+7);quat=np.tile(env.data.qpos[root],(10,1))
    encoder.reset_heading(quat[0],quat[0]);controller.history.clear();controller.last_action[:]=0
    controller.policy_ticks=0;controller.previous_time=None
    # Unchanged native preparation; excluded from the 9000 scored control steps.
    for _ in range(100):
        token,_=encoder.encode_g1(q,dq,quat,env.data.qpos[root],playing=False)
        command,_=controller.step(token,pose[29:])
        for _ in range(10):adapter.apply_command(command);env.step();adapter.check()


def aggregate_scoring_class():
    from g1_scoring_runtime import ScoringRuntime
    from unittest.mock import patch
    class NoTrace:
        def __init__(self,*a,**k):pass
        def emit(self,*a,**k):pass
        def status(self):return {'recording':False,'mode':'aggregate_only'}
    class AggregateScoring(ScoringRuntime):
        def capture_step(self):
            if self.active and not self.finished and self.quality_engine is not None:
                self.quality_engine.record_physics_step(self.captured_physics_steps+1)
            return super().capture_step()
        def _start_quality(self):
            import g1_motion_quality_io
            with patch.object(g1_motion_quality_io,'QualityTraceWriter',NoTrace):return super()._start_quality()
        def _publish_quality_paths(self,**kwargs):pass
        def _seal_quality(self):pass
        def publish(self,**kwargs):pass
    return AggregateScoring


def run_trials(args,plan,checkpoint):
    from types import SimpleNamespace
    from collect_trial import collect
    config=plan['config'];component=Path(args.output)/'components'/checkpoint['id']/f'{args.task}-{args.lane}-{os.getpid()}'
    component.mkdir(parents=True,exist_ok=False)
    config_path=component/'capture-config.json';checkpoint_path=component/'checkpoint.json'
    write(config_path,config);write(checkpoint_path,checkpoint)
    trials={r['trial']:r for r in plan['trials'] if r['checkpoint']==checkpoint['id'] and r['task']==args.task}
    for index in args.trial_indices:
        trial=trials[index];target=Path(args.output)/'results'/trial['id']
        if (target/'result.json').exists():continue
        attempt=target/f'capture-{time.time_ns()}'
        try:
            collect(SimpleNamespace(config=config_path,checkpoint=checkpoint_path,task=args.task,trial=index,
                output=attempt,policy_socket=args.policy_socket,progress=target/'progress.json',barrier=None,
                max_control_steps=9000,smoke=False))
            record=read(attempt/'collection.json')
            result={**trial,'plan_sha256':plan['plan_sha256'],'status':record['status'],'task_success':None,
                    'trajectory':str(attempt/'trajectory'),'collection':str(attempt/'collection.json'),
                    'scoring_deferred':True,'recording':False,'physics_capture':True}
        except Exception as error:
            result={**trial,'plan_sha256':plan['plan_sha256'],'status':'COLLECTION_ERROR','task_success':None,
                    'error':f'{type(error).__name__}: {error}','scoring_deferred':True}
        write(target/'result.json',result)
        print(trial['id'],result['status'],flush=True)


def wait_socket(path,child,timeout=1800):
    deadline=time.monotonic()+timeout
    while not Path(path).is_socket():
        if child.poll() is not None:raise RuntimeError(f'Service exited ({child.returncode})')
        if time.monotonic()>deadline:raise TimeoutError(f'Service did not become ready: {path}')
        time.sleep(.25)


def stop(child):
    if child.poll() is None:
        child.terminate()
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:child.kill();child.wait()


def run_checkpoint(args,plan,ck):
    config=plan['config'];paths(config)
    from common import policy_environment
    batch=Path(config['batch_dir']);component=Path(args.output)/'components'/ck['id']/f'controller-{time.time_ns()}'
    component.mkdir(parents=True,exist_ok=False)
    ipc=Path('/dev/shm')/f'gb-{os.getpid()}';ipc.mkdir(mode=0o700)
    policy_socket=ipc/'policy.sock';render_socket=ipc/'render.sock'
    spec=ck['spec'];tasks=list(plan['assets']['tasks'])
    compatible={'settings':{'groups':{'ALL40':tasks},'models':{'Psi0':{**spec,'groups':{'ALL40':spec}}}},
                'tasks':{t:{'prompt':plan['assets']['tasks'][t]['prompt']} for t in tasks}}
    compatible.update(sources=plan['frozen'],metadata=[],weights=[])
    compatible_path=component/'component-plan.json';write(compatible_path,compatible)
    try:
        with ExitStack() as resources:
            log=resources.enter_context((component/'policy.log').open('ab'))
            environment=policy_environment(spec)
            policy=subprocess.Popen([spec['python'],'-B','-u',str(batch/'policy_server.py'),'--plan',str(compatible_path),
                '--model','Psi0','--group','ALL40','--socket',str(policy_socket),'--batch-size','8','--batch-wait','2.0',
                '--stats',str(component/'policy-stats.json'),'--gpu','0'],env=environment,stdout=log,stderr=subprocess.STDOUT)
            resources.callback(stop,policy);wait_socket(policy_socket,policy)
            for prefix in ('H','O','R','I'):
                scene=component/prefix;scene.mkdir()
                with ExitStack() as scene_resources:
                    log=scene_resources.enter_context((scene/'isaac.log').open('ab'))
                    environment=dict(os.environ,OMNI_KIT_ACCEPT_EULA='YES');environment.pop('PYTHONPATH',None)
                    environment.pop('CUDA_VISIBLE_DEVICES',None)
                    physical_gpu=os.environ.get('GUOBENCH_PHYSICAL_GPU','0')
                    renderer=subprocess.Popen([config['isaac_python'],'-B','-u',str(config.get('render_worker',Path(__file__).with_name('figure_renderer.py'))),
                        '--socket',str(render_socket),'--output',str(scene),'--gpu',physical_gpu],env=environment,stdout=log,stderr=subprocess.STDOUT)
                    scene_resources.callback(stop,renderer);wait_socket(render_socket,renderer,600)
                    for task in (f'{prefix}{i:02d}' for i in range(1,11)):
                        missing=[i for i in range(20) if not (Path(args.output)/'results'/ck['id']/task/f'{i:02d}'/'result.json').exists()]
                        lanes=[]
                        try:
                            for lane in range(min(8,len(missing))):
                                log=scene_resources.enter_context((scene/f'{task}-{lane}.log').open('ab'))
                                environment=dict(os.environ,GUOBENCH_RENDER_SOCKET=str(render_socket))
                                child=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--plan',str(args.plan),
                                    '--output',str(args.output),'--checkpoint',ck['id'],'--task',task,'--lane',str(lane),
                                    '--trial-indices',*map(str,missing[lane::8]),'--policy-socket',str(policy_socket)],
                                    env=environment,stdout=log,stderr=subprocess.STDOUT);lanes.append(child)
                            while any(c.poll() is None for c in lanes):
                                if policy.poll() is not None or renderer.poll() is not None:raise RuntimeError('Shared service failed; pending trials retained')
                                time.sleep(.5)
                            if any(c.returncode for c in lanes):raise RuntimeError(f'Native lane error on {task}; inspect logs')
                        finally:
                            for child in lanes:stop(child)
                render_socket.unlink(missing_ok=True)
    finally:
        policy_socket.unlink(missing_ok=True);render_socket.unlink(missing_ok=True)
        if not any(ipc.iterdir()):ipc.rmdir()


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--task');p.add_argument('--lane',type=int,default=0)
    p.add_argument('--trial-indices',nargs='+',type=int);p.add_argument('--policy-socket')
    a=p.parse_args();plan=read(a.plan);ck=next(c for c in plan['config']['checkpoints'] if c['id']==a.checkpoint)
    def terminate(signum,frame):raise KeyboardInterrupt('Owned evaluation worker stopped')
    signal.signal(signal.SIGTERM,terminate)
    if a.task:run_trials(a,plan,ck)
    else:run_checkpoint(a,plan,ck)


if __name__=='__main__':main()
