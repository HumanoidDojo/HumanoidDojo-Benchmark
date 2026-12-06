"""H01 closed-loop diagnostic with dense native state capture and frozen scoring."""
import argparse
import json
import os
import re
import shutil
from pathlib import Path
import sys
import time
import traceback

sys.path[:0] = ['/opt/control', '/bundle/python', '/bridge']
from full40 import environment, B, file_sha
sys.path[:0] = ['/repo/benchmark/sources/scoring/robocasa-tools', '/repo/benchmark/sources/evaluation/release']
import numpy as np
import mujoco
import trajectory_archive as archive
import g1_wrist_camera_mounts
# The frozen scoring export ships camera metadata separately from robosuite.
# Bind that explicit, read-only package resource before importing its consumers.
g1_wrist_camera_mounts.MOUNTS = Path('/repo/benchmark/sources/scoring-supplemental/camera_mounts')
from g1_scoring_runtime import ScoringRuntime
from sonic_policy_backend import SonicMotionEncoder, SonicPolicyBackend
from ipc import call, wait

OUT = Path('/output')
EPISODE_SEED = 1644082919423472343
_checkpoint_sha = os.environ['DOJO_CHECKPOINT_SHA256']
if not re.fullmatch(r'[0-9a-f]{64}', _checkpoint_sha):
    raise ValueError('Expected an explicit checkpoint SHA-256 for episode identity')
EPISODE_ID = 'humanoiddojo-h01-trial00-' + _checkpoint_sha[:16]
_NativeSnapshot = archive.NativeSnapshot
archive.NativeSnapshot = lambda: _NativeSnapshot(root=OUT/'native')

def write(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')

def inputs():
    mounts={line.split()[4]:line.split()[5].split(',') for line in Path('/proc/self/mountinfo').read_text().splitlines()}
    if not sys.flags.isolated or sorted(x.name for x in Path('/sys/class/net').iterdir())!=['lo']:
        raise RuntimeError('Requires isolated Python and offline container')
    for path in ['/','/repo','/bridge','/bundle','/scenes']:
        if 'ro' not in mounts.get(path,[]):raise RuntimeError('Input mount not read-only: '+path)
    env, adapter, spec, case = environment('H01', '/scenes', 0)
    if spec['model_sha256'] != '59ebac4b73969728eb6014932820c698a8ca7604841e6aaea5491a186ef8b660' or case['sha256'] != 'f7a233822d42e20c6ece885449c56238e730a909709a9edefb6d8160c5c6912a':
        raise ValueError('H01 binding differs')
    import g1_scoring_runtime
    if not str(Path(g1_scoring_runtime.__file__).resolve()).startswith('/repo/benchmark/sources/scoring/'):
        raise ValueError('Unexpected scorer source')
    return env, adapter, spec, case

def scorer(env, case):
    return ScoringRuntime(env, OUT, mode='autonomous', timeout_s=180., episode_id=EPISODE_ID,
                         case=dict(case_id=case['sha256'], episode_seed=EPISODE_SEED))

def scores(result):
    if result['scoring_version']!='phase-completion-v1-20261203':raise ValueError('Unexpected scoring version')
    required = ['task_id','status','success','execution_valid','constraints_ok','official_score','process_score','phases','terminal',
                'scoring_version','scoring_policy','rubric_sha256','thresholds','fatal_events','unavailable','terminated',
                'terminal_available','terminal_evidence','terminal_reason','finish_reason','elapsed_s']
    return {key:result[key] for key in required}

def capture(fixture=False):
    env,a,spec,case = inputs()
    controller = SonicPolicyBackend(env.model,env.data,a,sonic_root=B/'runtime_assets/sonic')
    encoder = SonicMotionEncoder(sonic_root=B/'runtime_assets/sonic')
    rec = archive.TrajectoryRecorder(env,OUT/'trajectory',identity=dict(project='HumanoidDojo',task='H01',trial=0,formal_denominator=0,checkpoint_kind=os.environ['DOJO_CHECKPOINT_KIND'],checkpoint_sha256=os.environ['DOJO_CHECKPOINT_SHA256'],checkpoint_binding_sha256=os.environ['DOJO_CHECKPOINT_BINDING_SHA256']),case=case,task_spec=spec)
    rec.capture(kind='initial',phase='preparation',global_step=0,scored_step=0)
    count = dict(global_step=0,scored_step=0,policy_calls=0,control_ticks=0)
    score = None
    terminal_exception = None
    system_error = None
    reason = 'fixture_complete' if fixture else 'timeout'
    pose = env.data.qpos[a.qa].copy()
    q=np.tile(pose[:29],(10,1)); dq=np.zeros_like(q)
    quat_slice = slice(a.rootqa+3,a.rootqa+7)
    quat=np.tile(env.data.qpos[quat_slice],(10,1))
    encoder.reset_heading(quat[0],quat[0])

    def advance(command, token, hands, phase):
        rec.control(count['control_ticks'],command,token=token,hands=hands,global_step=count['global_step'],scored_step=count['scored_step'])
        count['control_ticks']+=1
        for _ in range(10):
            a.apply_command(command); env.step()
            count['global_step']+=1
            if phase=='scored':count['scored_step']+=1
            rec.capture(kind='physics',phase=phase,global_step=count['global_step'],scored_step=count['scored_step'])
            if score is not None:
                score.capture_step(); score.tick()
                if score.finished:return
            a.check()

    try:
        for _ in range(1 if fixture else 100):
            token,_=encoder.encode_g1(q,dq,quat,env.data.qpos[quat_slice],playing=False)
            command,_=controller.step(token,pose[29:])
            advance(command,token,pose[29:],'preparation')
        rec.capture(kind='boundary',phase='scored',global_step=count['global_step'],scored_step=0)
        score=scorer(env,case);score.start()
        if fixture:
            for _ in range(2):
                token,_=encoder.encode_g1(q,dq,quat,env.data.qpos[quat_slice],playing=False)
                command,_=controller.step(token,pose[29:])
                advance(command,token,pose[29:],'scored')
        else:
            wait('/policy-ipc/ready.json');wait('/render-ipc/ready.json')
            contract=json.loads(Path('/repo/portable/psi0/contract.json').read_text())
            by_name=dict(zip(a.names,a.qa,strict=True))
            indices=[by_name[name] for name in contract['state_names']]
            rng=np.random.default_rng(EPISODE_SEED)
            while not score.finished and count['scored_step']<90000:
                if shutil.disk_usage(OUT).free<3_000_000_000:raise OSError('Insufficient task disk space for dense evidence')
                i=count['policy_calls'];now=float(env.data.time)
                packet={f'model_{n}':getattr(env.model,n).copy() for n in ('body_pos','body_quat','geom_pos','geom_quat','geom_rgba','geom_size','site_pos','site_quat','site_size','site_rgba','mat_rgba','light_pos','light_dir')}
                packet.update({f'data_{n}':getattr(env.data,n).copy() for n in ('qpos','qvel','act','mocap_pos','mocap_quat','eq_active')})
                response=call('/render-ipc',i,sim_time=now,**packet)
                if float(response['sim_time'])!=now:raise ValueError('Stale render')
                rgb=response['rgb'];state=env.data.qpos[indices].astype(np.float32)
                seed=int(rng.integers(0,2**32,dtype=np.uint64))
                rec.capture(kind='inference_state',phase='scored',global_step=count['global_step'],scored_step=count['scored_step'])
                start=time.monotonic()
                actions=call('/policy-ipc',i,rgb=rgb,state=state,instruction='Pick up the cardboard box from the table.',seed=seed)['actions']
                if actions.shape!=(30,78) or not np.isfinite(actions).all():raise ValueError('Invalid policy output')
                rec.inference(i,rgb=rgb,state=state,actions=actions,seed=seed,prompt='Pick up the cardboard box from the table.',global_step=count['global_step'],scored_step=count['scored_step'],latency_s=time.monotonic()-start)
                count['policy_calls']+=1
                # Zero-order hold 30 Hz -> 50 Hz; execute 10 control ticks, then replan.
                for index in (np.arange(10)*30//50):
                    action=actions[index]
                    command,_=controller.step(action[:64],action[64:])
                    advance(command,action[:64],action[64:],'scored')
                    if score.finished:break
                write('progress.json',dict(**count,sim_time=float(env.data.time),status='running'))
        if not score.finished:score.finish(reason)
        reason = score.snapshot().get('finish_reason') or reason
    except BaseException as error:
        system_error=repr(error)
        if score is not None:
            terminal_exception=dict(type=type(error).__name__,message=str(error))
            score.finish_exception(error)
            # Physical failure can be a valid diagnostic trial; infrastructure errors are not.
            if score.snapshot().get('execution_valid') is True:system_error=None
        else:
            system_error=repr(error)
        reason='exception'
        write('exception.json',dict(error=repr(error),traceback=traceback.format_exc()))
    finally:
        rec.close(finish_reason=reason,error=system_error)
        controller.close();encoder.close()
    if score is not None:
        result=score.snapshot();write('online-score.json',result)
        write('score-projection.json',scores(result))
    write('run.json',dict(status='failed' if system_error else 'captured',fixture=fixture,**count,termination_reason=reason,terminal_exception=terminal_exception,system_error=system_error,formal_denominator=0,episode_seed=EPISODE_SEED,policy_seed_derivation='numpy.default_rng(episode_seed).integers(0,2**32,dtype=uint64) once per replan',policy_hz=30,control_hz=50,physics_hz=500,execute_control_ticks_per_replan=10,preparation_control_ticks=1 if fixture else 100))
    if system_error:raise RuntimeError(system_error)

def replay():
    source=Path('/capture')
    run=json.loads((source/'run.json').read_text())
    reader=archive.TrajectoryReader(source/'trajectory')
    if not reader.manifest['complete']:raise ValueError('Incomplete capture')
    env,a,spec,case=inputs()
    from replay_identity import validate as validate_replay_identity
    identity_check=validate_replay_identity(reader.manifest,spec,case,
        {key:os.environ['DOJO_'+key.upper()] for key in ['checkpoint_kind','checkpoint_sha256','checkpoint_binding_sha256']},
        allow_legacy=os.environ.get('DOJO_ALLOW_LEGACY_CAPTURE')=='1')
    native=archive.NativeSnapshot();state=archive.PhysicalState(env,native,reader.manifest['state_schema'])
    score=None;physics=0;scored=0;last_step=-1;exact=0
    for frame in reader.frames():
        state.restore(frame['state'])
        if frame['kind'] in (archive.KINDS['initial'],archive.KINDS['boundary']):
            if state.pack()!=frame['state']:raise ValueError('Native state restoration differs')
            exact+=1
        if frame['kind']==archive.KINDS['boundary']:
            if score is not None:raise ValueError('Multiple scoring boundaries')
            score=scorer(env,case);score.start()
        elif frame['kind']==archive.KINDS['physics']:
            if frame['global_step']!=last_step+1 and last_step>=0:raise ValueError('Missing physics step')
            last_step=frame['global_step'];physics+=1
            if frame['phase']==archive.PHASES['scored']:
                scored+=1
                if frame['scored_step']!=scored:raise ValueError('Scored step gap')
                if score is None or score.finished:raise ValueError('Unexpected frame outside active scoring')
                score.capture_step();score.tick()
    if score is None:raise ValueError('Missing scoring boundary')
    if not score.finished:
        error=run['terminal_exception']
        if error:
            types={'RuntimeError':RuntimeError,'ValueError':ValueError,'TimeoutError':TimeoutError,'FileNotFoundError':FileNotFoundError}
            if error['type'] not in types:raise ValueError('Unsupported exception replay')
            score.finish_exception(types[error['type']](error['message']))
        else:score.finish(run['termination_reason'])
    result=score.snapshot();actual=scores(result);expected=json.loads((source/'score-projection.json').read_text())
    write('replayed-score.json',result)
    matching=actual==expected
    write('replay.json',dict(status='passed' if matching else 'failed',score_projection_equal=matching,physics_frames=physics,scored_frames=scored,exact_state_roundtrips=exact,trajectory_manifest_sha256=file_sha(source/'trajectory/manifest.json'),formal_denominator=0,requires_policy=False,requires_isaac=False,identity_check=identity_check))
    if physics!=run['global_step'] or scored!=run['scored_step'] or not matching:raise ValueError('Replay count or score differs')

def render_fixture():
    from PIL import Image
    env,a,spec,case=inputs()
    wait('/render-ipc/ready.json')
    packet={f'model_{n}':getattr(env.model,n).copy() for n in ('body_pos','body_quat','geom_pos','geom_quat','geom_rgba','geom_size','site_pos','site_quat','site_size','site_rgba','mat_rgba','light_pos','light_dir')}
    packet.update({f'data_{n}':getattr(env.data,n).copy() for n in ('qpos','qvel','act','mocap_pos','mocap_quat','eq_active')})
    response=call('/render-ipc',0,sim_time=float(env.data.time),**packet)
    rgb=response['rgb']
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8 or rgb.std()<=1 or float(response['sim_time'])!=0:raise ValueError('Invalid initial RGB')
    Image.fromarray(rgb).save(OUT/'h01-initial.png')
    write('render-fixture.json',dict(status='passed',shape=list(rgb.shape),std=float(rgb.std()),model_sha256=spec['model_sha256'],initial_sha256=case['sha256'],physics_steps=0,formal_denominator=0))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['capture','fixture','render-fixture','replay']);a=p.parse_args()
    if a.mode=='replay':replay()
    elif a.mode=='render-fixture':render_fixture()
    else:capture(fixture=a.mode=='fixture')
