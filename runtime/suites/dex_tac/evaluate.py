"""Independent native Wuji104 evaluation; original policy/control/render/score.

This entry never selects Main78, a gripper profile, synthetic images or a dummy
policy. CPU preflight and actual VLA rollouts are explicitly different modes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
CONTROL=REPO/'runtime/scene-bundles/fivefinger-render-control'
SCORING=REPO/'extensions/scoring'
sys.path.insert(0,str(HERE))
import native_policy

PROTOCOL='native-public-wuji-stage-v1'
PROFILES={
    'Custom-wuji':dict(model='Custom',tasks=['S01','S02','S03','S04'],custom_adapter=True),
    'GR00T-trained-native-wuji':dict(model='GR00T',horizon=64,policy_hz=50,mode='explicit_native',own_native=True,tasks=['S01','S02','S03','S04']),
    'FastWAM-trained-native-wuji':dict(model='FastWAM',horizon=32,policy_hz=50,mode='explicit_native',own_native=True,tasks=['S01','S02','S03','S04']),
    'pi05-trained-native-wuji':dict(model='pi05',horizon=16,policy_hz=50,mode='explicit_native',own_native=True,tasks=['S01','S02','S03','S04']),
    'XiaomiXR1-trained-native-wuji':dict(model='XiaomiXR1',horizon=30,policy_hz=30,mode='explicit_native',own_native=True,tasks=['S01','S02','S03','S04']),
    'XR1-wuji':dict(model='XR1',horizon=30,policy_hz=50,mode='async_replan',replan_frames=12,tasks=['S01','S02','S03','S04']),
    'Psi0-wuji':dict(model='Psi0',horizon=64,policy_hz=30,mode='rtc',replan_frames=25,tasks=['S01','S02','S03','S04']),
    'Psi0-wuji-postdit':dict(model='Psi0',horizon=64,policy_hz=30,mode='rtc',replan_frames=25,tactile=True,postdit=True,tasks=['S01','S02','S03','S04']),
    'XR1-trained-wuji':dict(model='XR1',horizon=30,policy_hz=50,mode='async_replan',replan_frames=12,self_trained=True,tasks=['S01','S02','S03','S04']),
    'Psi0-trained-wuji':dict(model='Psi0',horizon=64,policy_hz=30,mode='rtc',replan_frames=25,self_trained=True,tasks=['S01','S02','S03','S04']),
    'FastWAM-wuji-noTac':dict(model='FastWAM',horizon=32,policy_hz=50,mode='queue_hold',tactile=False,tasks=['S01','S02','S03','S04']),
    'FastWAM-wuji-tac':dict(model='FastWAM',horizon=32,policy_hz=50,mode='queue_hold',tactile=True,tasks=['S01','S02','S03','S04']),
    'pi05-wuji-noTac':dict(model='pi05',horizon=16,policy_hz=50,mode='queue_hold',tactile=False,tasks=['S04']),
    'pi05-wuji-tac':dict(model='pi05',horizon=16,policy_hz=50,mode='queue_hold',tactile=True,tasks=['S04']),
    'pi05-wuji-fourtask-noTac':dict(model='pi05',horizon=16,policy_hz=50,mode='queue_hold',tactile=False,tasks=['S01','S02','S03','S04'],original_profile='pi05-wuji-noTac',task_prompt_shim=True),
    'pi05-wuji-fourtask-tac':dict(model='pi05',horizon=16,policy_hz=50,mode='queue_hold',tactile=True,tasks=['S01','S02','S03','S04'],original_profile='pi05-wuji-tac',task_prompt_shim=True),
    'GR00T-native-v4-wuji':dict(model='GR00T',horizon=64,policy_hz=50,mode='explicit_native',native_v4=True,tasks=['S01','S02','S03','S04']),
    'XiaomiXR1-native-v4-wuji-noTac':dict(model='XiaomiXR1',horizon=30,policy_hz=30,mode='explicit_native',native_v4=True,native_kind='xiaomi',tactile=False,tasks=['S01','S02','S03','S04']),
}
ALIASES={'S01':'ODEN','S02':'S02','S03':'S03','S04':'COFFEE'}


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for value in iter(lambda:f.read(8<<20),b''):h.update(value)
    return h.hexdigest()


def plain(value):
    import numpy as np
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def write(path,value):Path(path).write_text(json.dumps(value,indent=2,default=plain,allow_nan=False)+'\n')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def contract(profile,suite,task,step=None,execution=None,adapter=None):
    if profile not in PROFILES:raise ValueError('Unsupported explicit Wuji policy profile; gripper uses its separate entry')
    spec=dict(PROFILES[profile])
    if spec.get('custom_adapter'):
        if adapter is None or execution!='custom-queue-hold-50hz':raise ValueError('Custom Wuji requires its admitted adapter config and explicit custom-queue-hold-50hz schedule')
        if adapter.get('profile')!=profile or adapter.get('suite')!=suite or adapter.get('task')!=task or adapter.get('variant')!='fivefinger':raise ValueError('Custom adapter identity differs')
        if step is not None and step!=adapter.get('actual_checkpoint_step'):raise ValueError('User declared checkpoint step differs')
        return dict(adapter)
    if suite not in ('dex','tac') or task not in spec['tasks']:
        raise ValueError('Task/suite is outside the original supported profile')
    if 'tactile' in spec and spec['tactile']!=(suite=='tac'):
        raise ValueError('Dex requires no tactile; Tac requires the original tactile checkpoint')
    if spec.get('own_native'):
        expected_execution='h30-native30hz-queue-hold50hz' if spec['model']=='XiaomiXR1' else f"h{spec['horizon']}-queue-hold-50hz"
        if type(step) is not int or not 0<step<=40000 or execution!=expected_execution:raise ValueError('Own native run requires actual step1..40000 and explicit schedule '+expected_execution)
        spec.update(mode='queue_hold',schedule_scope='new_explicit_selftrained_native_v4_schedule')
        step_contract='own_native_actual_completed_update_not_scheduler_target'
    elif spec.get('native_v4'):
        if type(step) is not int or step<=0:raise ValueError('Native export requires the actual saved --checkpoint-step')
        expected_execution='h30-native30hz-queue-hold50hz' if spec.get('native_kind')=='xiaomi' else 'h64-queue-hold-50hz'
        if execution==expected_execution:
            spec.update(mode='queue_hold',schedule_scope='new_explicit_native_v4_schedule_no_legacy_wuji_runtime_equivalence' if spec.get('native_kind')=='xiaomi' else 'new_explicit_native_v4_schedule_no_legacy_tac_equivalence')
        else:raise ValueError('Select explicit native execution: '+expected_execution)
        step_contract='native_saved_actual_step_without_40000_relabel'
    elif spec.get('self_trained'):
        if type(step) is not int or not 0<step<=40000 or execution is not None:raise ValueError('Own native profile requires explicit actual checkpoint-step1..40000 and keeps original execution')
        execution=spec['mode'];step_contract='self_trained_native_actual_step_without_40000_alias'
        spec['schedule_scope']='original_wuji_execution_with_own_saved_model_and_prompts'
    else:
        step=40000 if step is None else step
        if type(step) is not int or step!=40000:raise ValueError('Original profile has a fixed step40000 loader; short-training checkpoints are not relabeled or accepted')
        if execution is not None:raise ValueError('Legacy policy profile keeps its original execution schedule')
        execution=spec['mode'];step_contract='original_loader_40000_fixed'
        if spec.get('task_prompt_shim'):spec['schedule_scope']='new_fourtask_saved_prompt_binding_original_s04_neural_implementation'
    spec.update(profile=profile,suite=suite,task=task,tactile=suite=='tac',state_dim=72,action_dim=104,
                checkpoint_step_contract=step_contract,actual_checkpoint_step=step,execution=execution)
    return spec


class NativeCompleteQueue:
    """Explicit new h64 native schedule; no claim of an old Tac scheduler."""
    def __init__(self,horizon=64):self.horizon=horizon;self.actions=None;self.next_row=0;self.prediction_id=None
    @property
    def empty(self):return self.actions is None or self.next_row==self.horizon
    def accept(self,actions,prediction_id,observation_frame,execution_frame):
        import numpy as np
        if not self.empty:raise RuntimeError('Cannot replace a partially consumed native chunk')
        if observation_frame>execution_frame or (self.prediction_id is not None and prediction_id<=self.prediction_id):raise ValueError('Future/stale native prediction')
        array=np.asarray(actions)
        if array.shape!=(self.horizon,104) or not np.isfinite(array).all():raise ValueError('Expected complete finite physical action chunk')
        self.actions=array.copy();self.next_row=0;self.prediction_id=prediction_id
    def pop_or_hold(self):
        if self.actions is None:raise RuntimeError('Initial real native prediction is required')
        if self.empty:return self.actions[-1],self.horizon-1,True
        row=self.next_row;self.next_row+=1;return self.actions[row],row,False


class Native30HzQueue:
    """Complete physical h30/30Hz chunks, unchanged rows held at50Hz control."""
    def __init__(self):self.actions=None;self.tick=0;self.prediction_id=None
    @property
    def empty(self):return self.actions is None or self.tick==50
    def accept(self,actions,prediction_id,observation_frame,execution_frame):
        import numpy as np
        if not self.empty:raise RuntimeError('Cannot replace a partially consumed native30Hz chunk')
        if observation_frame>execution_frame or self.prediction_id is not None and prediction_id<=self.prediction_id:raise ValueError('Future/stale native30Hz prediction')
        array=np.asarray(actions)
        if array.shape!=(30,104) or array.dtype!=np.float32 or not np.isfinite(array).all():raise ValueError('Complete physical native[30,104] FP32 chunk required')
        self.actions=array.copy();self.tick=0;self.prediction_id=prediction_id
    def pop_or_hold(self):
        if self.actions is None:raise RuntimeError('Initial real native prediction required')
        if self.empty:return self.actions[-1],29,True
        row=self.tick*30//50;self.tick+=1;return self.actions[row],row,False


def executable(path):
    path=Path(path).expanduser().absolute()
    if not path.is_file() or not os.access(path,os.X_OK):raise ValueError('Missing explicit Python executable: '+str(path))
    return path


def runtime_root(path):
    path=Path(path).resolve(strict=True)
    for candidate in [path,path/'runtime/xr1-741/active']:
        if (candidate/'offline_eval_20261202/native_batch/render_server.py').is_file():return candidate
    raise ValueError('Original installed renderer service runtime is missing')


def initial_pins(version):
    if version=='fixed-delivery':
        rows=read(REPO/'runtime/scene-bundles/fivefinger-cpu/DELIVERY.json')['included_files']
        return {r['path']:r for r in rows}
    if version=='english-assets':
        rows=read(REPO/'resources/scene-bundles/fivefinger-cpu.json')['asset_files']
        return {r['path'].removeprefix('bundle/'):r for r in rows if r['path'].startswith('bundle/')}
    raise ValueError('Explicit known initial-state version is required')


def prepare_runtime(output,render_bundle,scenes,sonic,initial_version='fixed-delivery'):
    """Rebuild only the original installer's topology; external assets stay read-only."""
    bundle=output/'bundle';manifest=read(REPO/'resources/scene-bundles/fivefinger-render-control.json')
    for row in manifest['code_files']:
        if not row['path'].startswith('bundle/'):continue
        source=REPO/row['source'];target=output/row['path']
        if source.stat().st_size!=row['bytes'] or sha(source)!=row['sha256']:raise ValueError('Frozen runtime source differs: '+row['source'])
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
    for row in manifest['asset_files']:
        if not row['path'].startswith('bundle/'):continue
        target=output/row['path']
        if target.exists():
            if sha(target)!=row['sha256']:raise ValueError('Runtime source/asset collision')
            continue
        relative=row['path'].removeprefix('bundle/')
        candidates=[Path(render_bundle)/relative,Path(scenes)/relative]
        source=next((p for p in candidates if p.is_file() and p.stat().st_size==row['bytes'] and sha(p)==row['sha256']),None)
        if source is None:raise ValueError('Missing exact original rendering/control asset: '+relative)
        target.parent.mkdir(parents=True,exist_ok=True)
        # Original load_visual deliberately rejects resolved paths outside its
        # visualization root; these verified mesh files must be private copies.
        if relative.startswith('visualization/'):target.write_bytes(source.read_bytes())
        else:target.symlink_to(source.resolve())
    for row in read(CONTROL/'DELIVERY.json')['external_dependencies']:
        path=Path(sonic)/row['path'].removeprefix('sonic/')
        if not path.is_file() or path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('SONIC weight identity differs from the original Wuji lock')
        target=bundle/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():raise ValueError('SONIC weight/source collision')
        target.symlink_to(path.resolve())
    cpu=read(REPO/'resources/scene-bundles/fivefinger-cpu.json')
    for row in cpu['code_files']:
        if row['path'].startswith('bundle/python/'):
            path=Path(scenes)/row['path'].removeprefix('bundle/')
            if not path.is_file() or sha(path)!=row['sha256']:raise ValueError('Frozen scene/tactile source identity differs')
    cpu_code={r['path'] for r in cpu['code_files']};bank=initial_pins(initial_version)
    for row in cpu['asset_files']:
        if row['path'].startswith('bundle/'):
            relative=row['path'].removeprefix('bundle/')
            # Documentation and regenerated inventories are not live assets;
            # runtime Python itself is checked above against the Git code lock.
            if row['path'] in cpu_code or row['path'] in cpu['reconstructed_inventory_paths']:continue
            pin=bank[relative] if relative.startswith('scenes/') and relative.endswith(('.npz','.json')) else row
            path=Path(scenes)/relative
            if not path.is_file() or path.stat().st_size!=pin['bytes'] or sha(path)!=pin['sha256']:
                raise ValueError('Frozen CPU scene/render/tactile asset identity differs: '+row['path'])
    return bundle


def prepare_policy_resources(profile,source,output):
    if profile=='Psi0-wuji-postdit':
        audit=native_policy.inspect_postdit(source);source=Path(audit['resources'])
        output.mkdir(parents=True)
        for name in ('code','processor','source-binding.json'):
            (output/name).symlink_to((source/name).resolve(),target_is_directory=(source/name).is_dir())
        native_policy.inspect_postdit(output)
        return output
    audit=native_policy.inspect(profile,source)
    if not audit['top_level_resources_present']:raise ValueError('Missing original policy resources')
    output.mkdir(parents=True)
    for row in audit['profile']['source_resources']:
        bundled=native_policy.bundled_code(profile) if row['path']=='code' else None
        origin=bundled[0] if bundled else Path(source)/row['path']
        target=output/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            # A listed tokenizer can already be reachable through the approved
            # parent model symlink. Requiring this nested leaf to be a symlink
            # rejects the original layout; identity of its resolved path is key.
            if target.resolve()!=origin.resolve():raise ValueError('Private policy resource collision')
        else:target.symlink_to(origin.resolve(),target_is_directory=origin.is_dir())
    original_tasks=HERE/'policy_reference'/profile/'tasks.json'
    (output/'tasks.json').write_bytes(original_tasks.read_bytes())
    return output


def wait_file(path,process,timeout):
    end=time.monotonic()+timeout
    while not Path(path).is_file():
        if process is not None and process.poll() is not None:raise RuntimeError('Worker exited before readiness; inspect its log')
        if time.monotonic()>end:raise TimeoutError('Worker readiness timed out')
        time.sleep(.05)


def terminate(process):
    if process is None or process.poll() is not None:return
    try:os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)


class Renderer:
    def __init__(self,address,model_path,task,policy_hz,timeout=600):
        sys.path.insert(0,str(REPO/'portable/evaluation'))
        from policy_api import send,receive
        self.send,self.receive=send,receive;self.sequence=0
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.sock.settimeout(timeout);self.sock.connect(str(address))
        send(self.sock,op='register',model_path=str(model_path),model_sha=sha(model_path),
             settings=json.dumps(dict(task_id=task,policy_hz=policy_hz)))
        response=receive(self.sock)
        if str(response.get('status'))!='READY':raise RuntimeError('Original renderer registration failed: '+str(response.get('error')))
    def capture(self,qpos,qvel,sim_time):
        import numpy as np
        self.send(self.sock,sequence=self.sequence,qpos=qpos,qvel=qvel,sim_time=sim_time)
        response=self.receive(self.sock)
        if 'error' in response:raise RuntimeError(str(response['error']))
        image=response['rgb']
        if int(response['sequence'])!=self.sequence or image.shape!=(480,640,3) or image.dtype!=np.uint8:raise ValueError('Invalid original renderer frame')
        self.sequence+=1;return image
    def close(self):self.sock.close()


class PolicyClient:
    def __init__(self,address,task,seed,timeout=600):
        sys.path.insert(0,str(REPO/'portable/evaluation'));from policy_api import send,receive
        self.send,self.receive=send,receive;self.sequence=0
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.sock.settimeout(timeout);self.sock.connect(str(address))
        send(self.sock,op='reset',protocol=PROTOCOL,task=task,seed=seed)
        reply=receive(self.sock)
        if str(reply.get('status'))!='READY':raise RuntimeError('Native policy reset failed: '+str(reply.get('error')))
        self.identity=json.loads(str(reply['identity']))
    def predict(self,rgb,state,tactile,**rtc):
        self.send(self.sock,op='predict',sequence=self.sequence,rgb=rgb,state=state,tactile=tactile,**rtc)
        response=self.receive(self.sock)
        if 'error' in response:raise RuntimeError(str(response['error']))
        if int(response['sequence'])!=self.sequence:raise ValueError('Stale policy prediction')
        self.sequence+=1;return response['actions']
    def close(self):self.sock.close()


def checked_scheduling(model,name):
    root=HERE/'scheduling_reference';rows=read(root/'provenance.json')['files']
    row=next(r for r in rows if r['path']==model+'/'+name)
    path=root/row['path']
    if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Original scheduling source differs')
    return module('_original_wuji_'+model+'_'+name.replace('.','_'),path)


def case_identity(scenes,task,trial,initial_version='fixed-delivery'):
    if type(trial) is not int or not 0<=trial<20:raise ValueError('Frozen trial must be an integer in 0..19')
    spec=next((r for r in read(SCORING/'scene-tasks.json')['tasks'] if r['id']==task),None)
    if spec is None:raise ValueError('Expected Wuji S01..S04 task')
    case=spec['cases'][trial]
    bank=initial_pins(initial_version);initial=bank[case['initial']];case_pin=bank[case['case']]
    for name,expected in [(spec['model'],spec['model_sha256']),(case['initial'],initial['sha256']),(case['case'],case_pin['sha256'])]:
        if sha(Path(scenes)/name)!=expected:raise ValueError('Frozen source scene/initial checksum differs')
    metadata=read(Path(scenes)/case['case'])
    if int(metadata['seed'])!=case['seed']:raise ValueError('Frozen case seed differs')
    return dict(task_id=task,trial=trial,seed=case['seed'],source_model_sha256=spec['model_sha256'],
                initial_sha256=initial['sha256'],initial_state_version=initial_version,
                canonical_fixed_initial_sha256=case['initial_sha256'],case_sha256=case_pin['sha256'],
                initial_path=case['initial'],case_id=metadata.get('case_id'),prompt=spec['prompt'])


def checked_environment():
    import importlib.metadata as metadata
    import numpy,mujoco,onnxruntime,re
    pins=re.findall(r'^([A-Za-z0-9_-]+)==([^\s]+)',(CONTROL/'runtime/requirements.lock.txt').read_text(),re.M)
    actual={name:metadata.version(name) for name,version in pins}
    if sys.version_info[:2]!=(3,11) or any(actual[name]!=version for name,version in pins):
        raise ValueError('Run simulation/replay in independent Python3.11 Wuji original-lock environment')
    return dict(python=sys.version,packages=actual,original_requirements_sha256=sha(CONTROL/'runtime/requirements.lock'),
                numpy=numpy.__version__,mujoco=mujoco.__version__,onnxruntime=onnxruntime.__version__,
                backend='CPUExecutionProvider; not a TensorRT/controller-container equivalence claim')


def recorder_for(env,path,identity,case,native_library):
    # Original lossless codec; explicit same-ABI reader replaces implicit source-side compilation.
    release=REPO/'portable/xr1_h01/runtime-template/runtime/xr1-741/active/releases/outcome_compact_v2_20261202'
    sys.path[:0]=[str(SCORING/'python'),str(release)]
    import dense_reader
    if not native_library:raise ValueError('Explicit prebuilt --native-library is required')
    os.environ['HUMANOIDDOJO_SCORING_NATIVE']=str(Path(native_library).resolve(strict=True))
    archive=module('_original_wuji_lossless_archive',release/'trajectory_archive.py')
    if sha(release/'trajectory_archive.py')!='951a3acdec50f4279093e5a84754567fb034afa65b2410771b8f86f7e8c61b9d':
        raise ValueError('Original dense archive codec source differs')
    if read(SCORING/'native/build.json')['source_sha256']!=sha(SCORING/'native/physics_snapshot.cc'):
        raise ValueError('Original dense snapshot source differs from the pinned reader')
    class BoundNative(dense_reader.NativeSnapshot):
        def __init__(self):
            super().__init__();self.source=SCORING/'native/physics_snapshot.cc';self.binary=Path(native_library).resolve()
    archive.NativeSnapshot=BoundNative
    result=archive.TrajectoryRecorder(env,path,identity=identity,case=case,task_spec=dict(id=case['task_id'],instruction=case['prompt']))
    result.manifest['control_substeps']=20
    result.manifest['binding_protocol']=PROTOCOL
    result.manifest['original_codec_source_sha256']=sha(release/'trajectory_archive.py')
    return result


class EpisodeFinished(Exception):pass


class ObservedControl:
    """Observe after each original physical step, with no forward/physics call."""
    def __init__(self,runtime,env,adapter,scorer,recorder):
        self.runtime,self.env,self.adapter=runtime,env,adapter
        self.scorer,self.recorder=scorer,recorder;self.steps=0;self.original=runtime.physics_step
    def __enter__(self):
        def observe(env,adapter,command):
            before=float(env.data.time)
            try:self.original(env,adapter,command)
            finally:
                if float(env.data.time)>before:
                    self.steps+=1;self.scorer.capture_step()
                    self.recorder.capture(global_step=self.steps,scored_step=self.steps)
            if self.scorer.finished:raise EpisodeFinished()
        self.runtime.physics_step=observe;return self
    def __exit__(self,*exc):self.runtime.physics_step=self.original


def simulate(plan,*,diagnostic_ticks=None):
    import numpy as np
    versions=checked_environment();output=Path(plan['output']);scenes=Path(plan['scenes']);bundle=output/'bundle'
    spec=contract(plan['profile'],plan['suite'],plan['task'],plan['checkpoint_step'],plan.get('execution'),plan.get('custom_admission',{}).get('contract')) if diagnostic_ticks is None else None
    identity=case_identity(scenes,plan['task'],plan['trial'],plan.get('initial_state_version','fixed-delivery'))
    sys.path[:0]=[str(bundle/'python'),str(scenes/'python'),str(SCORING/'python')]
    import scoring
    scoring.activate('fivefinger')
    import control_runtime as runtime
    env,adapter=runtime.environment(plan['task'],plan['trial'])
    sensor=runtime.fivefinger.tactile_sensor(env.model,env.data,plan['task'],spec['policy_hz'] if spec else 50)
    controller=runtime.SonicPolicyBackend(env.model,env.data,adapter,sonic_root=bundle/'sonic')
    limit=plan['max_control_steps']
    scorer=scoring.create_live(plan['task'],env.model,env.data,output/'live-scoring',limit)
    source_kind='diagnostic_cpu_sonic' if spec is None else 'user_custom_model' if spec.get('custom_adapter') else 'real_native_vla'
    schedule={key:spec.get(key) for key in ('profile','execution','mode','horizon','policy_hz','replan_frames','schedule_scope')} if spec else None
    record=recorder_for(env,output/'trajectory',dict(protocol=PROTOCOL,case=identity,max_control_steps=limit,source_kind=source_kind,execution_schedule=schedule),identity,plan['native_library'])
    record.capture(kind='initial',global_step=0,scored_step=0)
    renderer=policy=encoder=execution=pool=None;error=None;controls=inferences=frame=0;max_lag=0.;policy_identity=None
    started=time.monotonic();event_path=output/'execution.jsonl'
    try:
        execution=event_path.open('w')
        def event(**row):execution.write(json.dumps(row,default=plain,allow_nan=False)+'\n');execution.flush()
        if spec is None:
            encoder=runtime.SonicMotionEncoder(sonic_root=bundle/'sonic')
            q=np.tile(env.data.qpos[adapter.qa],(10,1));dq=np.zeros_like(q)
            root=slice(adapter.rootqa+3,adapter.rootqa+7);quats=np.tile(env.data.qpos[root],(10,1))
            encoder.reset_heading(quats[0],quats[0]);hands=env.data.qpos[adapter.hand_qa].copy()
            def standing():
                token,_=encoder.encode_g1(q,dq,quats,env.data.qpos[root],playing=False)
                return np.r_[token,hands]
            policy_identity=dict(kind='diagnostic_cpu_sonic',neural_vla_used=False)
        else:
            renderer=Renderer(plan['renderer_socket'],output/'trajectory/model.mjb',plan['task'],spec['policy_hz'],plan['timeout'])
            policy=PolicyClient(plan['policy_socket'],plan['task'],identity['seed'],plan['timeout'])
            policy_identity=policy.identity
            for key in ('profile','task','tactile','horizon','action_dim','state_dim'):
                if policy_identity.get(key)!=spec[key]:raise ValueError('Native policy worker identity mismatch: '+key)
            policy_source=HERE.parent/'trained_policy.py' if spec.get('own_native') else Path(plan['custom_admission']['adapter_file']) if spec.get('custom_adapter') else native_policy.INFERENCE_SOURCE/'psi_postdit_policy.py' if spec.get('postdit') or (spec.get('self_trained') and spec['model']=='Psi0') else HERE/'policy_reference/XR1-wuji/policy.py' if spec.get('self_trained') else REPO/'portable/conda_training/specialized/native_v4'/('xiaomi_inference.py' if spec.get('native_kind')=='xiaomi' else 'groot_inference.py') if spec.get('native_v4') else HERE/'policy_reference'/spec.get('original_profile',plan['profile'])/'policy.py'
            if policy_identity.get('native_policy_source_sha256')!=sha(policy_source):
                raise ValueError('Worker source is not the selected frozen original')
            if spec.get('custom_adapter') and policy_identity.get('checkpoint',{}).get('files')!=plan['custom_admission']['checkpoint_files']:raise ValueError('Custom worker checkpoint differs from explicit admission')
            if spec.get('postdit'):
                strict=policy_identity.get('native_load_report',{})
                if strict.get('saved_tensors')!=979 or any(strict.get(k) is not True for k in ('all_saved_keys_restored','all_saved_values_finite','no_ignored_saved_keys','exact_after_original_loader_cast')):raise ValueError('Original post-DiT worker did not restore all979 saved tensors')
                if strict.get('original_prompt_binding_sha256')!='60a89bf7534d2f30aec8e4907730c487871b5eb2f2215c48c6fd284bb134a741' or strict.get('original_model_source_sha256')!='70eb19b38e3c530c81cbb8ac502a7f1de3ea9b4ac4bf13fd846c4b557473ff8a':raise ValueError('Original post-DiT core/prompt identity differs')
            if spec.get('own_native'):
                if policy_identity.get('native_policy_source_sha256')!=sha(policy_source):raise ValueError('Own native model worker source differs')
                if policy_identity.get('checkpoint',{}).get('files')!=plan['own_native_admission']['files']:raise ValueError('Own native checkpoint/metadata differs')
            elif spec.get('self_trained'):
                strict=policy_identity.get('native_load_report',{});expected=(835 if spec['tactile'] else 815) if spec['model']=='XR1' else (979 if spec['tactile'] else 961)
                if strict.get('saved_tensors')!=expected or strict.get('actual_completed_updates')!=spec['actual_checkpoint_step'] or any(strict.get(k) is not True for k in ('all_saved_keys_restored','all_saved_values_finite','no_ignored_saved_keys','exact_after_original_loader_cast')):raise ValueError('Own native worker did not fully restore actual saved model')
                if policy_identity.get('checkpoint',{}).get('files')!=plan['self_admission']['files']:raise ValueError('Own native checkpoint/assets changed from explicit admission')
            if spec.get('native_v4') and policy_identity.get('actual_training_step')!=spec['actual_checkpoint_step']:raise ValueError('Worker native saved step differs')
            if spec.get('native_v4'):
                receipt=plan['native_admission'];loaded=policy_identity.get('native_metadata',{});strict=loaded.get('strict_reload',{})
                if policy_identity.get('checkpoint',{}).get('files')!=receipt['shards'] or policy_identity.get('checkpoint',{}).get('metadata')!=receipt['metadata'] or loaded.get('source_manifest_sha256')!=receipt['source_manifest_sha256']:raise ValueError('Native worker weights/source differ from the explicit CPU receipt')
                if spec.get('native_kind')=='xiaomi':
                    if any(strict.get(key) is not True for key in ('all_expected_keys_loaded','strict','saved_values_dtypes_exact')) or strict.get('projection_expansion') is not False or strict.get('actual_completed_updates')!=spec['actual_checkpoint_step']:raise ValueError('Native Xiaomi worker did not strictly load the actual complete export')
                elif any(strict.get(key) is not True for key in ('all_expected_keys_loaded','all_saved_tensors_exact','all_saved_dtypes_retained','all_finite')):raise ValueError('Native worker did not complete strict full model loading')
                if policy_identity.get('execution_schedule',{}).get('execution')!=spec['execution']:raise ValueError('Native worker explicit schedule differs')
            pool=ThreadPoolExecutor(max_workers=1);future=None;chunk=None;origin=0;last_request=-10000;pending_since=None
            timing=module('_original_wuji_rtc',HERE/'policy_reference/Psi0-wuji/rtc_timing.py').RTCTiming() if spec['mode']=='rtc' else None
            queue=(Native30HzQueue() if spec.get('native_kind')=='xiaomi' or (spec.get('own_native') and spec['model']=='XiaomiXR1') else NativeCompleteQueue(spec['horizon']) if spec.get('native_v4') or spec.get('own_native') or spec.get('custom_adapter') else checked_scheduling(spec['model'],'action_queue.py').CompleteActionQueue()) if spec['mode']=='queue_hold' else None
            def request():
                nonlocal future,last_request,pending_since
                source_frame=frame;last_request=frame;pending_since=time.monotonic()
                qpos=env.data.qpos.copy();qvel=env.data.qvel.copy();sim_time=float(env.data.time)
                state=runtime.state72(env,adapter).copy();tactile=sensor.sample().copy();rtc={}
                if timing is not None and chunk is not None:
                    rtc=dict(previous=chunk.copy(),previous_shift=(frame-origin)*30//50,inference_delay=timing.inference_delay)
                def predict():
                    t=time.monotonic();rgb=renderer.capture(qpos,qvel,sim_time)
                    actions=policy.predict(rgb,state,tactile,**rtc)
                    return dict(source_frame=source_frame,rgb=rgb,state=state,tactile=tactile,actions=actions,latency_s=time.monotonic()-t)
                future=pool.submit(predict)
            def accept(wait=False):
                nonlocal future,chunk,origin,inferences
                if future is None or (not wait and not future.done()):return
                row=future.result(timeout=plan['timeout']);future=None
                candidate=np.asarray(row['actions'],np.float32)
                if candidate.shape!=(spec['horizon'],104) or not np.isfinite(candidate).all():raise ValueError('Invalid native Wuji policy actions')
                source_frame=row['source_frame']
                if queue is not None:queue.accept(candidate,inferences,source_frame,frame)
                else:
                    delay=(frame-source_frame)*spec['policy_hz']//50
                    if delay>=spec['horizon']:raise TimeoutError('Original policy action chunk expired')
                    if timing is not None:timing.observe(frame,source_frame,initial=chunk is None)
                chunk,origin=candidate,source_frame
                record.inference(inferences,rgb=row['rgb'],state=row['state'],actions=candidate,seed=identity['seed'],prompt=policy_identity.get('model_prompt') or identity['prompt'],
                                 global_step=source_frame*20,scored_step=source_frame*20,latency_s=row['latency_s'])
                touch=output/'trajectory/tactile';touch.mkdir(exist_ok=True)
                name=touch/f'{inferences:06d}.npz';np.savez_compressed(name,tactile=row['tactile'])
                record.manifest.setdefault('tactile_blocks',[]).append(dict(path=str(name.relative_to(output/'trajectory')),bytes=name.stat().st_size,sha256=sha(name)))
                event(event='prediction',index=inferences,source_frame=source_frame,execution_frame=frame,latency_s=row['latency_s']);inferences+=1
            request();accept(wait=True)
        scorer.start();sim_anchor=float(env.data.time);wall_anchor=time.monotonic();sim_rate=plan['simulation_rate']
        with ObservedControl(runtime,env,adapter,scorer,record) as observed:
            while not scorer.finished:
                if diagnostic_ticks is not None:
                    if frame>=diagnostic_ticks:scorer.finish('interrupted');break
                    action=standing();row=0;holding=False
                else:
                    accept()
                    if queue is not None:
                        if queue.empty and future is None:request()
                        if future is not None and time.monotonic()-pending_since>5.:raise TimeoutError('Original queue observation/inference exceeded 5 seconds')
                        action,row,holding=queue.pop_or_hold()
                    else:
                        if future is None and frame-last_request>=spec['replan_frames']:request()
                        row=(frame-origin)*spec['policy_hz']//50
                        if not 0<=row<spec['horizon']:raise TimeoutError('Original policy action chunk expired')
                        action=chunk[row];holding=False
                try:
                    command,diagnostics=runtime.control_step(env,adapter,controller,action)
                    record.control(controls,command,token=action[:64],hands=action[64:],global_step=observed.steps,scored_step=observed.steps)
                except EpisodeFinished:pass
                controls+=1;frame+=1
                event(event='action',frame=frame-1,chunk_row=row,holding=holding,physics_steps=observed.steps,sim_time=float(env.data.time))
                if spec is not None:
                    deadline=wall_anchor+(float(env.data.time)-sim_anchor)/sim_rate
                    lag=time.monotonic()-deadline;max_lag=max(max_lag,lag)
                    if lag>.25:raise RuntimeError('Original 0.25s control-clock lag limit exceeded')
                    if lag<0:time.sleep(-lag)
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc)
        if not scorer.finished:scorer.finish('interrupted' if isinstance(exc,KeyboardInterrupt) else 'runtime_error')
    finally:
        # Socket timeouts bound the in-flight request; supervisor also owns each worker process group.
        if pool is not None:pool.shutdown(wait=True,cancel_futures=True)
        for obj in (renderer,policy,encoder,controller):
            if obj is not None:obj.close()
        if not scorer.finished:scorer.finish('interrupted')
        snapshot=scorer.finalize();write(output/'stage-score.json',snapshot)
        record.manifest['integrated_physics_steps']=record.physics_frames
        record.close(finish_reason=scorer.reason,error=error)
        if execution is not None:execution.close()
    result=dict(schema='humanoiddojo-native-wuji-rollout-v1',protocol=PROTOCOL,suite=plan['suite'],variant='fivefinger',case=identity,
                policy=policy_identity,versions=versions,source_kind=source_kind,execution_schedule=schedule,
                formal_denominator=0,formal_suite_accepted=False,terminal_only_outcome_produced=False,
                original_stage_protocol=scoring.VERSION,max_control_steps=limit,controls=controls,physics_steps=record.physics_frames,
                inferences=inferences,max_control_lag_s=max_lag,error=error,stage_score_sha256=sha(output/'stage-score.json'),
                trajectory_manifest_sha256=sha(output/'trajectory/manifest.json'),execution_sha256=sha(event_path),
                wall_seconds=time.monotonic()-started,
                scope='Original Wuji stage scoring on public frozen scene; terminal-only protocol is separate. This new entry does not certify before/after VLA equality or all-suite acceptance.')
    write(output/'rollout.json',result)
    if error:raise RuntimeError(error)
    return result


def replay(parent,output,native_library,initial_version='fixed-delivery'):
    checked_environment()
    parent=Path(parent).resolve(strict=True);output=Path(output).absolute()
    if output.exists() or output.is_relative_to(parent) or parent.is_relative_to(output):raise ValueError('Replay output must be new and separate')
    row=read(parent/'rollout.json');m=read(parent/'trajectory/manifest.json')
    if row.get('protocol')!=PROTOCOL or m.get('binding_protocol')!=PROTOCOL or m.get('schema')!='guobench-lossless-physics-v1':raise ValueError('Expected explicit native public Wuji stage archive protocol')
    if row.get('error') is not None or m.get('complete') is not True:raise ValueError('Incomplete/runtime-error archive')
    if sha(parent/'trajectory/manifest.json')!=row['trajectory_manifest_sha256'] or sha(parent/'stage-score.json')!=row['stage_score_sha256'] or sha(parent/'execution.jsonl')!=row['execution_sha256']:raise ValueError('Rollout evidence digest mismatch')
    case=row['case'];task=case['task_id'];trial=case['trial']
    if case.get('initial_state_version','fixed-delivery')!=initial_version:raise ValueError('Explicit scoring bank differs from recorded initial-state version')
    spec=next((s for s in read(SCORING/'scene-tasks.json')['tasks'] if s['id']==task),None)
    if spec is None or type(trial) is not int or not 0<=trial<20:raise ValueError('Expected a frozen Wuji task/trial')
    frozen=spec['cases'][trial];bank=initial_pins(initial_version)
    if any(case.get(key)!=value for key,value in dict(seed=frozen['seed'],source_model_sha256=spec['model_sha256'],initial_sha256=bank[frozen['initial']]['sha256']).items()):raise ValueError('Archive is not the selected frozen task/trial bank')
    if m['case']!=case or m['identity'].get('case')!=case or m['identity'].get('protocol')!=PROTOCOL or m['identity'].get('max_control_steps')!=row['max_control_steps']:raise ValueError('Archive/rollout case binding differs')
    if m['identity'].get('source_kind')!=row.get('source_kind'):raise ValueError('Archive source-kind binding differs')
    if m['identity'].get('execution_schedule')!=row.get('execution_schedule'):raise ValueError('Archive execution-schedule binding differs')
    if type(m.get('physics_frames')) is not int or m['physics_frames']<=0 or m.get('frames')!=m['physics_frames']+1 or row['physics_steps']!=m['physics_frames']:raise ValueError('Empty/missing physical evidence')
    if m.get('native_source_sha256')!=sha(SCORING/'native/physics_snapshot.cc'):raise ValueError('Native source differs')
    sys.path.insert(0,str(SCORING/'python'));os.environ['HUMANOIDDOJO_SCORING_NATIVE']=str(Path(native_library).resolve(strict=True))
    import scoring,mujoco
    from dense_reader import restored_frames,checked_file
    path=parent/'trajectory'
    if sha(path/'model.mjb')!=m['model_sha256']:raise ValueError('Runtime scene digest differs')
    model=mujoco.MjModel.from_binary_path(str(path/'model.mjb'));data=mujoco.MjData(model)
    if model.nu!=69 or float(model.opt.timestep)!=.001 or m['physics_timestep_s']!=.001 or m['control_substeps']!=20:raise ValueError('Expected Wuji69 motors/1ms physics/20 substeps')
    for key in ('inference_blocks','control_blocks','tactile_blocks'):
        for block in m.get(key,[]):checked_file(path,block)
    stream=restored_frames(path,m,model,data);first=next(stream,None)
    if first is None or first['kind']!=m['kinds']['initial'] or first['scored_step']!=0 or first['global_step']!=0:raise ValueError('Initial solved state missing')
    output.mkdir(parents=True);live=scoring.create_live(task,model,data,output,row['max_control_steps']);live.start();previous=0
    for rec in stream:
        if live.finished:raise ValueError('Archive continues after original stage termination')
        previous+=1
        if rec['kind']!=m['kinds']['physics'] or rec['scored_step']!=previous or rec['global_step']!=previous:raise ValueError('Physical steps must be contiguous')
        live.capture_step()
    if previous!=m['physics_frames']:raise ValueError('Physical-step count differs')
    if not live.finished:live.finish(m['finish_reason'])
    snapshot=live.finalize();original=read(parent/'stage-score.json')
    comparable=lambda x:{k:v for k,v in x.items() if k!='episode_id'}
    exact=comparable(snapshot)==comparable(original)
    result=dict(schema='humanoiddojo-native-wuji-replay-v1',protocol=PROTOCOL,task_id=task,trial=trial,
                initial_state_version=initial_version,initial_sha256=case['initial_sha256'],
                live_replay_exact_except_episode_uuid=exact,physical_steps=previous,snapshot=snapshot,
                original_stage_protocol=scoring.VERSION,source_kind=row['source_kind'],formal_denominator=0,
                terminal_only_outcome_produced=False,scope='Original stage runtime replay of all native steps; VLA equivalence and suite acceptance are separate.')
    write(output/'verification.json',result)
    if not exact:raise ValueError('Live/replay stage outputs differ; evidence retained')
    return result


def prepare_plan(args,diagnostic=False):
    output=args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():raise ValueError('Output must be a new directory')
    sources=[args.scenes,args.render_bundle,args.sonic,CONTROL,HERE]
    external_native=not diagnostic and bool(args.native_admission)
    custom=not diagnostic and args.profile=='Custom-wuji'
    custom_admission=None
    if custom:
        if args.adapter_config is None or args.resources or args.checkpoint or args.native_admission:raise ValueError('Custom Wuji requires only explicit --adapter-config for its source/checkpoint paths')
        sys.path.insert(0,str(HERE.parent));from custom_policy import admit
        custom_admission=admit(args.adapter_config,args.suite,args.task)
        sources.extend([Path(custom_admission['adapter_file']),Path(custom_admission['checkpoint'])])
    elif not diagnostic and args.adapter_config:raise ValueError('--adapter-config is only for Custom-wuji')
    if not diagnostic and not external_native and not custom:
        if args.resources is None:raise ValueError('Explicit original policy resources/training-run directory is required')
        sources.append(args.resources)
    for source in sources:
        p=Path(source).resolve(strict=True)
        if output.resolve().is_relative_to(p) or p.is_relative_to(output.resolve()):raise ValueError('Output overlaps source/resource tree')
    if not 0<args.max_control_steps<=9000:raise ValueError('max-control-steps must be in 1..9000')
    case_identity(args.scenes,args.task,args.trial,args.initial_state_version)
    spec=None if diagnostic else contract(args.profile,args.suite,args.task,args.checkpoint_step,args.execution,custom_admission['contract'] if custom else None)
    output.mkdir(parents=True);prepare_runtime(output,args.render_bundle,args.scenes,args.sonic,args.initial_state_version)
    native_admission=None
    if spec and spec.get('own_native'):
        helper=module('_own_native_v4_preparation',HERE.parent/'trained_policy.py')
        if external_native:
            if not args.external_policy_socket or args.resources or args.checkpoint:raise ValueError('Own native remote admission requires its socket and no local model paths')
            own=helper.validate_external(read(args.native_admission),spec['model'],args.suite,'fivefinger',spec['actual_checkpoint_step'])
        else:
            own=helper.admit(args.resources,spec['model'],args.suite,'fivefinger',spec['actual_checkpoint_step'])
        write(output/'own-native-admission.json',own)
    elif spec and spec.get('self_trained'):
        helper=module('_own_native_wuji_preparation',HERE/'self_trained.py')
        if external_native:
            if not args.external_policy_socket or args.resources or args.checkpoint:raise ValueError('External own-native receipt requires its socket and no local resource/checkpoint paths')
            own=helper.validate_external(read(args.native_admission),spec)
        else:
            if args.checkpoint is None:raise ValueError('Own native profile requires the actual saved checkpoint directory')
            own=helper.inspect(spec['model'],args.resources,args.checkpoint,spec['actual_checkpoint_step'],args.suite)
            helper.prepare_resources(spec['model'],args.resources,output/'policy-resources')
        write(output/'self-admission.json',own)
    elif spec and spec.get('native_v4'):
        xiaomi=spec.get('native_kind')=='xiaomi'
        if external_native:
            if not args.external_policy_socket:raise ValueError('--native-admission is only for an explicit external native worker')
            native_admission=read(args.native_admission)
            fields=dict(schema='humanoiddojo-native-xiaomi-wuji-admission-v1' if xiaomi else 'humanoiddojo-native-gr00t-wuji-admission-v1',actual_training_step=spec['actual_checkpoint_step'],suite=args.suite,model=spec['model'],state_dim=72,action_dim=104,horizon=spec['horizon'],layout_valid=True,ml_packages_imported=xiaomi,gpu_used=False)
            if any(native_admission.get(k)!=v for k,v in fields.items()) or native_admission['source_manifest_sha256']!=sha(REPO/'portable/conda_training/specialized/native_v4/provenance.json'):raise ValueError('Explicit external native CPU receipt does not match this profile/source')
            if args.resources or args.checkpoint:raise ValueError('External native paths come from the explicit receipt; omit local --resources/--checkpoint')
            write(output/'native-admission.json',native_admission)
        else:
            if not args.policy_python:raise ValueError('Native admission requires --policy-python from its model Conda environment')
            report=output/'native-admission.json'
            command=[str(executable(args.policy_python)),'-I','-B',str(HERE/('native_xiaomi.py' if xiaomi else 'native_groot.py')),'--training-run',str(args.resources.resolve()),'--step',str(spec['actual_checkpoint_step']),'--suite',args.suite,'--output',str(report)]
            if args.checkpoint:command+=['--checkpoint',str(args.checkpoint.resolve())]
            with (output/'native-admission.log').open('w') as log:
                done=subprocess.run(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),stdout=log,stderr=subprocess.STDOUT)
            if done.returncode:raise ValueError('Native CPU admission failed; inspect '+str(output/'native-admission.log'))
            native_admission=read(report)
    elif external_native:raise ValueError('Native receipt is only for the explicit native-v4 GR00T/Xiaomi profile')
    elif not diagnostic and not custom:prepare_policy_resources(spec.get('original_profile',args.profile),args.resources,output/'policy-resources')
    rate=(dict(S01=.5,S02=1.,S03=.5,S04=1.) if spec and spec['model']=='Psi0' else dict(S01=.5,S02=.5,S03=.25,S04=.5))[args.task]
    plan=dict(schema='humanoiddojo-native-wuji-plan-v1',output=str(output),suite=args.suite,task=args.task,trial=args.trial,
                scenes=str(args.scenes.resolve()),native_library=str(args.native_library.resolve(strict=True)),initial_state_version=args.initial_state_version,
                profile=None if diagnostic else args.profile,resources=str(output/'policy-resources'),
                checkpoint=None if diagnostic or args.checkpoint is None else str(args.checkpoint.resolve(strict=True)),
                checkpoint_step=40000 if diagnostic else spec['actual_checkpoint_step'],execution=None if diagnostic else args.execution,
                timeout=args.timeout,max_control_steps=args.max_control_steps,simulation_rate=rate)
    if spec and spec.get('own_native'):plan.update(resources=own['training_run'],checkpoint=own['checkpoint'],own_native_admission=own)
    if native_admission:plan.update(resources=native_admission['training_run'],checkpoint=native_admission['checkpoint'],native_admission=native_admission)
    if spec and spec.get('self_trained'):plan.update(resources=own['resources'] if external_native else str(output/'policy-resources'),checkpoint=own['checkpoint'],self_admission=own)
    if custom_admission:plan.update(custom_admission=custom_admission,resources=None,checkpoint=custom_admission['checkpoint'])
    return plan


def supervise(args):
    diagnostic=args.command=='control-preflight';plan=prepare_plan(args,diagnostic);output=Path(plan['output'])
    sim_python=executable(args.sim_python);processes=[];logs=[]
    with tempfile.TemporaryDirectory(prefix='dojo-wuji-') as sockets:
        sockets=Path(sockets);plan.update(renderer_socket=str(sockets/'render.sock'),policy_socket=str(sockets/'policy.sock'))
        plan_file=output/'plan.json';write(plan_file,plan)
        if args.prepare_only:
            return dict(status='prepared_only',plan=str(plan_file),gpu_used=False,formal_denominator=0)
        def launch(command,name,environment):
            log=(output/(name+'.log')).open('w');logs.append(log)
            proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=environment,start_new_session=True);processes.append(proc);return proc
        try:
            base=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            if not diagnostic:
                active=runtime_root(args.renderer_runtime)
                renderer=launch([str(executable(args.renderer_python)),'-I','-B',str(output/'bundle/python/training_render_server.py'),
                    '--runtime-root',str(active),'--scene-root',plan['scenes'],'--bundle-root',str(output/'bundle'),
                    '--socket',plan['renderer_socket'],'--output',str(output/'renderer'),'--gpu','0'],
                    'renderer',dict(base,CUDA_VISIBLE_DEVICES=str(args.renderer_gpu),OMNI_KIT_ACCEPT_EULA='YES'))
                if args.external_policy_socket:
                    plan['policy_socket']=str(args.external_policy_socket.resolve(strict=True));write(plan_file,plan)
                else:
                    policy_environment=dict(base,CUDA_VISIBLE_DEVICES=str(args.policy_gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
                    if plan.get('native_admission'):policy_environment.update(plan['native_admission']['environment'])
                    worker=[str(executable(args.policy_python)),'-I','-B',str(HERE.parent/'custom_policy.py'),
                        '--config',plan['custom_admission']['config_path'],'--suite',plan['suite'],'--task',plan['task'],'--socket',plan['policy_socket']] if plan.get('custom_admission') else [str(executable(args.policy_python)),'-I','-B',str(HERE/'policy_worker.py'),'--plan',str(plan_file),'--socket',plan['policy_socket']]
                    policy=launch(worker,
                        'policy',policy_environment)
                    wait_file(sockets/'policy-ready.json',policy,args.timeout)
                wait_file(output/'renderer/ready.json',renderer,args.timeout)
            command=[str(sim_python),'-I','-B',str(Path(__file__).resolve()),'_simulate','--plan',str(plan_file)]
            if diagnostic:command+=['--diagnostic-ticks',str(args.ticks)]
            sim=launch(command,'simulation',dict(base,CUDA_VISIBLE_DEVICES=''))
            try:code=sim.wait(timeout=args.timeout+(args.max_control_steps/50/plan['simulation_rate'])*3)
            except subprocess.TimeoutExpired:raise TimeoutError('Wuji rollout exceeded bounded supervisor timeout')
            if code:raise RuntimeError('Wuji worker failed; inspect '+str(output/'simulation.log'))
            return read(output/'rollout.json')
        finally:
            for process in reversed(processes):terminate(process)
            for log in logs:log.close()


def main():
    if sys.argv[1:2]==['_simulate']:
        internal=argparse.ArgumentParser();internal.add_argument('--plan',type=Path,required=True);internal.add_argument('--diagnostic-ticks',type=int)
        args=internal.parse_args(sys.argv[2:]);result=simulate(read(args.plan),diagnostic_ticks=args.diagnostic_ticks)
        print(json.dumps(result,default=plain,allow_nan=False));return 0
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('profiles',help='List exact original supported policy/task contracts')
    for name in ('run','control-preflight'):
        p=sub.add_parser(name,help='Real VLA closed loop' if name=='run' else 'CPU SONIC/stage/archive check, without VLA or renderer')
        p.add_argument('--suite',choices=['dex','tac'],required=True);p.add_argument('--task',choices=list(ALIASES),required=True)
        p.add_argument('--trial',type=int,default=0);p.add_argument('--output',type=Path,required=True)
        p.add_argument('--initial-state-version',choices=['fixed-delivery','english-assets'],default='fixed-delivery')
        for flag in ('scenes','render-bundle','sonic','sim-python','native-library'):p.add_argument('--'+flag,type=Path,required=True)
        p.add_argument('--max-control-steps',type=int,default=9000);p.add_argument('--timeout',type=float,default=600)
        p.add_argument('--prepare-only',action='store_true')
        if name=='control-preflight':p.add_argument('--ticks',type=int,default=2)
        else:
            p.add_argument('--profile',choices=list(PROFILES),required=True);p.add_argument('--resources',type=Path)
            p.add_argument('--native-admission',type=Path,help='Explicit CPU admission receipt for an external GR00T/Xiaomi native worker')
            p.add_argument('--adapter-config',type=Path,help='Explicit user model contract, adapter source and checkpoint inventory')
            p.add_argument('--checkpoint',type=Path);p.add_argument('--checkpoint-step',type=int)
            p.add_argument('--execution',choices=['h64-queue-hold-50hz','h32-queue-hold-50hz','h16-queue-hold-50hz','h30-native30hz-queue-hold50hz','custom-queue-hold-50hz'])
            p.add_argument('--policy-python',type=Path);p.add_argument('--external-policy-socket',type=Path)
            p.add_argument('--policy-gpu',default='0');p.add_argument('--renderer-gpu',default='0')
            p.add_argument('--renderer-python',type=Path,required=True);p.add_argument('--renderer-runtime',type=Path,required=True)
    p=sub.add_parser('score',help='Independently replay this explicit Wuji stage archive protocol')
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--native-library',type=Path,required=True)
    p.add_argument('--initial-state-version',choices=['fixed-delivery','english-assets'],default='fixed-delivery')
    args=parser.parse_args()
    if args.command=='profiles':result=dict(protocol=PROTOCOL,profiles=PROFILES,formal_suite_accepted=False)
    elif args.command=='score':result=replay(args.archive,args.output,args.native_library,args.initial_state_version)
    else:
        if args.command=='run' and bool(args.policy_python)==bool(args.external_policy_socket):parser.error('Choose --policy-python or --external-policy-socket')
        if args.command=='control-preflight' and not 1<=args.ticks<=150:parser.error('CPU diagnostic ticks must be in 1..150')
        result=supervise(args)
    console={k:v for k,v in result.items() if k!='snapshot'}
    print(json.dumps(console,default=plain,allow_nan=False));return 0


if __name__=='__main__':raise SystemExit(main())
