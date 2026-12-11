"""Explicit new four-task Tac gripper shim: Conda VLA/RTX/SONIC/stage replay.

Original control, neural implementations and scoring rules are unchanged. The
missing legacy four-task contact helper is not claimed byte-identical to this
R06-derived observation shim. Terminal-only SR is never synthesized.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import signal
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from runtime import REPO,PUBLIC,assemble_control,load_control,environment,read,sha,collect_state46
from tactile import ContactDepth66
_policy_definition=importlib.util.spec_from_file_location('_dojo_gripper_native_profiles',HERE/'policy_worker.py')
_policies=importlib.util.module_from_spec(_policy_definition);_policy_definition.loader.exec_module(_policies)
PROFILES,spec_for,PROTOCOL=_policies.PROFILES,_policies.spec_for,_policies.PROTOCOL
SUPPORT=REPO/'portable/evaluation'
ACTIVE=REPO/'portable/xr1_h01/runtime-template/runtime/xr1-741/active'


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def recorder(env,path,identity,case,spec,native_library):
    sys.path[:0]=[str(REPO/'extensions/scoring/python'),str(ACTIVE/'releases/outcome_compact_v2_20261202')]
    from dense_reader import NativeSnapshot
    source=ACTIVE/'releases/outcome_compact_v2_20261202/trajectory_archive.py'
    if sha(source)!='951a3acdec50f4279093e5a84754567fb034afa65b2410771b8f86f7e8c61b9d':raise ValueError('Original dense recorder source changed')
    archive=module('_original_gripper_fullrate_codec',source)
    class BoundNative(NativeSnapshot):
        def __init__(self):
            super().__init__();self.source=REPO/'extensions/scoring/native/physics_snapshot.cc';self.binary=Path(native_library)
    archive.NativeSnapshot=BoundNative
    result=archive.TrajectoryRecorder(env,path,identity=identity,case=case,task_spec=spec)
    result.manifest.update(binding_protocol=PROTOCOL,control_substeps=10,
        physical_recording_schedule='all500hz-states-including-preparation',legacy_missing_helper_equivalence=False)
    return result


def simulate(plan,diagnostic=False,render_only=False):
    import numpy as np
    import mujoco
    import onnxruntime
    sys.path.insert(0,str(SUPPORT));from policy_api import send,receive
    os.environ['HUMANOIDDOJO_SCORING_NATIVE']=plan['native_library']
    output=Path(plan['output']);runtime=load_control(Path(plan['control_bundle']))
    env,adapter,asset,case=environment(runtime,plan['task'],plan['scenes'],plan['trial'])
    service=ACTIVE/'releases/outcome_compact_v2_20261202';batch=ACTIVE/'offline_eval_20261202/native_batch'
    sys.path[:0]=[str(service),str(batch)]
    from sonic_policy_backend import SonicMotionEncoder,SonicPolicyBackend
    from native_worker import settle
    from action_tools import control_actions
    config=read(plan['capture_config']);native_task=PUBLIC[plan['task']]
    from simulation_visibility import apply_live_visibility
    visibility=apply_live_visibility(env.model,mujoco,native_task)
    write(output/'live-visibility.json',visibility)
    camera=config.get('camera_overrides',{}).get(native_task)
    if camera:
        from camera_profile import apply_camera
        apply_camera(env,camera)
    encoder=SonicMotionEncoder(sonic_root=Path(plan['sonic']));controller=SonicPolicyBackend(env.model,env.data,adapter,sonic_root=Path(plan['sonic']))
    sensor=ContactDepth66(env.model,env.data)
    identity=dict(protocol=PROTOCOL,source_kind='diagnostic_rtx_single_frame' if render_only else 'diagnostic_cpu_sonic' if diagnostic else 'new_fourtask_gripper_vla_shim',
        profile=plan.get('profile'),task=plan['task'],runtime_task=native_task,trial=plan['trial'],seed=plan['seed'],
        max_control_steps=plan['max_control_steps'],formal_denominator=0,
        missing_helper_sha256='bd11e85c8105f680ed171874a635f9688dcdc760a5475fa230ad1255ef0be3f3',
        contact_shim_provenance_sha256=sha(HERE/'reference/provenance.json'),
        execution='original-collect-sync-replan10-native-timebase',renderer_rgb_mj_forward='original SharedObservation.rgb unchanged')
    identity['score_cadence']=plan['score_cadence']
    frozen=dict(task=native_task,public_task=plan['task'],trial=plan['trial'],episode_seed=case['episode_seed'],
        sha256=case['sha256'],model_sha256=asset['model_sha256'])
    record=recorder(env,output/'trajectory',identity,frozen,asset,plan['native_library'])
    record.manifest['score_cadence']=plan['score_cadence']
    counts=dict(global_step=0,scored_step=0,phase='preparation');calls=controls=0
    native_step=env.step;connection=renderer=None;error=None;reason='control_step_limit';policy_identity=None
    def step():
        native_step();counts['global_step']+=1
        if counts['phase']=='scored':counts['scored_step']+=1
        record.capture(kind='physics',phase=counts['phase'],global_step=counts['global_step'],scored_step=counts['scored_step'])
    env.step=step
    started=time.monotonic();record.capture(kind='initial',phase='preparation',global_step=0,scored_step=0)
    try:
        settle(env,adapter,encoder,controller)
        counts['phase']='scored';record.capture(kind='boundary',global_step=counts['global_step'],scored_step=0)
        if not diagnostic or render_only:
            from shared_renderer import SharedObservation
            os.environ['GUOBENCH_RENDER_SOCKET']=plan['render_socket']
            renderer=SharedObservation(env,dict(config['rendering'],task_id=native_task,save_observations=True),output/'render-observations')
        if render_only:
            from PIL import Image
            before={name:getattr(env.data,name).copy() for name in ('qpos','qvel','ctrl')};at=float(env.data.time)
            rgb=renderer.rgb()
            if float(env.data.time)!=at or any(not np.array_equal(getattr(env.data,name),value) for name,value in before.items()):raise ValueError('Camera request advanced/changed integration coordinates or controls')
            if float(rgb.std())<1:raise ValueError('RTX camera frame is blank/constant')
            image=output/'actual-policy-rgb.png';Image.fromarray(rgb).save(image)
            state=collect_state46(env,adapter);touch,presence=sensor.sample()
            np.savez_compressed(output/'actual-frame-state.npz',rgb=rgb,state46=state,tactile66=touch,presence=presence,**before,sim_time=at)
            write(output/'render-frame.json',dict(status='passed',source_kind='actual_frozen_gripper_scene',public_task=plan['task'],runtime_task=native_task,
                model_sha256=asset['model_sha256'],initial_sha256=case['sha256'],preparation_physics_steps=counts['global_step'],scored_physics_steps=0,
                original_shared_observation_sha256=sha(batch/'shared_renderer.py'),original_isaac_observation_sha256=sha(batch/'isaac_bridge.py'),
                rgb_method_mj_forward_preserved=True,qpos_qvel_ctrl_and_time_unchanged=True,
                pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),image_sha256=sha(image),mean=float(rgb.mean()),std=float(rgb.std()),minimum=int(rgb.min()),maximum=int(rgb.max()),
                shape=list(rgb.shape),dtype=str(rgb.dtype),state_dim=46,action_dim=78,tactile_shape=list(touch.shape),presence=presence.tolist(),
                neural_vla_used=False,remote_gpu_used=False,terminal_only_outcome_produced=False,formal_denominator=0,
                scope='One actual original shared-renderer frame after original CPU SONIC stance, preserving mj_forward/render camera settings. No neural policy, scored control trajectory, task success or old/new pixel equality claim.'))
            reason='renderer_single_frame'
        if not diagnostic:
            connection=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);connection.settimeout(plan['timeout']);connection.connect(plan['policy_socket'])
            send(connection,op='reset',protocol=PROTOCOL,task=plan['task'],seed=plan['seed'])
            reply=receive(connection)
            if str(reply.get('status'))!='READY':raise ValueError('Gripper model reset failed: '+str(reply.get('error')))
            policy_identity=json.loads(str(reply['identity']))
            spec=plan['contract']
            if any(policy_identity.get(key)!=spec[key] for key in ('profile','task','tactile','horizon','state_dim','action_dim')):raise ValueError('Gripper model identity differs')
            if plan['profile']=='Custom-gripper':
                if policy_identity.get('native_policy_source_sha256')!=plan['custom_admission']['adapter_sha256'] or policy_identity.get('checkpoint',{}).get('files')!=plan['custom_admission']['checkpoint_files']:raise ValueError('Custom gripper source/checkpoint differs')
            elif spec.get('own_native'):
                helper=HERE.parent/('point_policy.py' if spec.get('point_native') else 'trained_policy.py')
                loaded=policy_identity.get('native_metadata',{})
                strict=loaded.get('strict_reload',{})
                if policy_identity.get('original_policy_source_sha256')!=sha(helper) or policy_identity.get('checkpoint')!=plan['own_native_admission']['files']:raise ValueError('Own native source/checkpoint changed after admission')
                if loaded.get('actual_training_step')!=spec['actual_training_step'] or not strict:raise ValueError('Own native strict loading and actual saved step are required')
            elif spec.get('native_export') or spec.get('native_run'):
                helper=REPO/'portable/conda_training/specialized/native_v4/groot_inference.py'
                strict=policy_identity.get('native_metadata',{}).get('strict_reload',{})
                if policy_identity.get('original_policy_source_sha256')!=sha(helper) or policy_identity.get('checkpoint')!=plan['native_admission']['files']:raise ValueError('Native gripper source or checkpoint differs from explicit CPU admission')
                if strict.get('tensors')!=1049 or any(strict.get(key) is not True for key in ('all_expected_keys_loaded','all_saved_tensors_exact','all_saved_dtypes_retained','all_finite')):raise ValueError('Native gripper worker did not completely restore all1049 saved tensors')
            else:
                original=HERE.parent/'dex_tac/policy_reference'/spec['original']/'policy.py'
                if policy_identity.get('original_policy_source_sha256')!=sha(original):raise ValueError('Original native gripper policy source differs')
        while controls<plan['max_control_steps'] and not render_only:
            if diagnostic:
                root=slice(adapter.rootqa+3,adapter.rootqa+7)
                q=np.tile(env.data.qpos[adapter.qa[:29]],(10,1));dq=np.zeros_like(q);quat=np.tile(env.data.qpos[root],(10,1))
                token,_=encoder.encode_g1(q,dq,quat,env.data.qpos[root],playing=False)
                selected=np.r_[token,env.data.qpos[adapter.qa[29:]]][None]
            else:
                # Exact original shared renderer method calls mj_forward before
                # capturing state, then the original contact sampler reads it.
                rgb=renderer.rgb();state=collect_state46(env,adapter);touch,presence=sensor.sample()
                record.capture(kind='inference_state',global_step=counts['global_step'],scored_step=counts['scored_step'])
                tick=time.monotonic();send(connection,op='predict',sequence=calls,rgb=rgb,state=state,tactile=touch,presence=presence)
                reply=receive(connection)
                if 'error' in reply:raise RuntimeError(str(reply['error']))
                if int(reply.get('sequence',-1))!=calls:raise ValueError('Stale gripper action chunk')
                actions=np.asarray(reply['actions'],np.float32)
                selected=control_actions(actions,plan['contract']['policy_hz'],plan['contract']['horizon'])[:10]
                if len(selected)!=10:raise ValueError('Native action chunk must cover all ten original control ticks')
                record.inference(calls,rgb=rgb,state=state,actions=actions,seed=plan['seed'],prompt=policy_identity.get('prompt',plan['prompt']),global_step=counts['global_step'],scored_step=counts['scored_step'],latency_s=time.monotonic()-tick)
                tactile_dir=output/'trajectory/tactile';tactile_dir.mkdir(exist_ok=True);tactile_path=tactile_dir/f'{calls:06d}.npz';np.savez_compressed(tactile_path,tactile=touch,presence=presence)
                record.manifest.setdefault('tactile_blocks',[]).append(dict(path=str(tactile_path.relative_to(output/'trajectory')),bytes=tactile_path.stat().st_size,sha256=sha(tactile_path)))
                calls+=1
            for action in selected:
                if controls>=plan['max_control_steps']:break
                command,_=controller.step(action[:64],action[64:])
                record.control(controls,command,token=action[:64],hands=action[64:],global_step=counts['global_step'],scored_step=counts['scored_step'])
                for _ in range(10):adapter.apply_command(command);env.step();adapter.check()
                controls+=1
    except RuntimeError as exc:
        if 'lost balance' in str(exc):reason='original_adapter_physical_safety_stop'
        else:error=type(exc).__name__+': '+str(exc);reason='runtime_error'
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc);reason='interrupted' if isinstance(exc,KeyboardInterrupt) else 'runtime_error'
    finally:
        if connection is not None:connection.close()
        if renderer is not None:renderer.close()
        encoder.close();controller.close()
        record.manifest.update(scored_physics_frames=counts['scored_step'],integrated_physics_steps=counts['global_step'],preparation_physics_steps=counts['global_step']-counts['scored_step'])
        record.close(finish_reason=reason,error=error);env.close()
    result=dict(schema='humanoiddojo-new-gripper-fourtask-rollout-v1',protocol=PROTOCOL,case=frozen,identity=identity,
        policy=policy_identity,control_steps=controls,physics_steps=counts['scored_step'],inferences=calls,
        finish_reason=reason,error=error,trajectory_manifest_sha256=sha(output/'trajectory/manifest.json'),
        python=sys.version,numpy=np.__version__,mujoco=mujoco.__version__,onnxruntime=onnxruntime.__version__,
        capture_config_sha256=sha(plan['capture_config']),wall_seconds=time.monotonic()-started,
        terminal_only_outcome_produced=False,formal_denominator=0,closed_loop_accepted=False,
        scope='New R06-derived fourtask observation/prompt/state shim with original Full40 physical control, original shared renderer mj_forward boundary, original native neural loaders and independent original stage scoring. No legacy missing-helper/terminal SR equivalence claim.')
    write(output/'rollout.json',result)
    if error:raise RuntimeError(error)
    return result


def supervise(args):
    diagnostic=args.command!='run';render_only=args.command=='render-preflight';output=args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():raise ValueError('Output must be a new private directory')
    if not 0<args.max_control_steps<=9000 or not 0<=args.trial<20 or not 0<=args.seed<2**63:raise ValueError('Invalid control limit/trial/model RNG seed')
    external=not diagnostic and bool(args.external_policy_socket)
    remote_native=not diagnostic and bool(args.native_admission)
    if not diagnostic and not external and args.policy_python is None:raise ValueError('Local model startup requires its --policy-python')
    if remote_native and (not external or (args.profile not in ('GR00T-exported-v4-gripper-tac','GR00T-native-v4-gripper-tac') and not PROFILES.get(args.profile,{}).get('own_native')) or args.resources or args.checkpoint):raise ValueError('External native receipt requires an explicit GR00T profile/socket; omit local --resources/--checkpoint')
    if not diagnostic and args.profile=='Custom-gripper':
        if not args.adapter_config or args.resources or args.checkpoint:raise ValueError('Select explicit custom adapter config only')
        sys.path.insert(0,str(HERE.parent));from custom_policy import admit
        admission=admit(args.adapter_config,'tac',args.task);spec=admission['contract'];spec['execution']='original-collect-sync-replan10-native-timebase'
        if args.checkpoint_step is not None and args.checkpoint_step!=spec['actual_checkpoint_step']:raise ValueError('Custom checkpoint step differs from its explicit metadata')
    elif not diagnostic:
        if (not args.resources and not remote_native) or args.adapter_config:raise ValueError('Select explicit original policy resources')
        admission=None;spec=spec_for(args.profile,args.task,40000 if args.checkpoint_step is None else args.checkpoint_step)
        if spec.get('own_native'):
            if args.checkpoint or args.checkpoint_step is None:raise ValueError('Own native run requires actual --checkpoint-step and the run in --resources, without a separate checkpoint')
        elif spec.get('native_export') or spec.get('native_run'):
            if (args.checkpoint is None and not remote_native) or args.checkpoint_step is None:raise ValueError('Native GR00T export requires explicit --checkpoint and actual --checkpoint-step')
        elif args.checkpoint:raise ValueError('Original R06 profiles keep resources/model; --checkpoint is for native GR00T exports')
    else:admission=spec=None
    output.mkdir(parents=True)
    bundle,source=assemble_control(output/'control-source',args.sonic)
    native=PUBLIC[args.task];asset=read(args.scenes/native/'task.json');asset['model']=str((args.scenes/native/'model.mjb').resolve())
    asset['cases']=[dict(row,path=str((args.scenes/native/f'initial-{i:02d}.npz').resolve())) for i,row in enumerate(asset['cases'])]
    write(output/'assets-manifest.json',dict(tasks={native:asset},protocol=PROTOCOL))
    plan=dict(output=str(output),task=args.task,trial=args.trial,seed=args.seed,scenes=str(args.scenes.resolve()),sonic=str(args.sonic.resolve()),
        capture_config=str(args.capture_config.resolve(strict=True)),control_bundle=str(bundle),native_library=str(args.native_library.resolve(strict=True)),
        profile=None if diagnostic else args.profile,contract=spec,checkpoint_step=None if diagnostic else admission['contract']['actual_checkpoint_step'] if admission else spec['actual_training_step'],
        resources=None,checkpoint=None if diagnostic or args.checkpoint is None else str(args.checkpoint.resolve(strict=True)),timeout=args.timeout,max_control_steps=args.max_control_steps,prompt=asset['prompt'],custom_admission=admission,
        source=source,scene_bundle=str(args.scene_bundle.resolve()) if not diagnostic or render_only else None,score_cadence=args.score_cadence)
    sys.path.insert(0,str(SUPPORT));import execution
    if not diagnostic and spec.get('own_native'):
        helper=module('_prepare_gripper_own_native',HERE.parent/('point_policy.py' if spec.get('point_native') else 'trained_policy.py'))
        if spec.get('point_native'):
            row=helper.validate_external(read(args.native_admission),spec['model'],spec['actual_training_step']) if remote_native else helper.admit(args.resources,spec['model'],spec['actual_training_step'])
        elif remote_native:row=helper.validate_external(read(args.native_admission),spec['model'],'tac','gripper',spec['actual_training_step'])
        else:row=helper.admit(args.resources,spec['model'],'tac','gripper',spec['actual_training_step'])
        write(output/'own-native-admission.json',row)
        plan.update(resources=row['checkpoint'] if spec.get('point_native') else row['training_run'],checkpoint=row['checkpoint'],own_native_admission=row)
    elif not diagnostic and (spec.get('native_export') or spec.get('native_run')):
        report=output/'native-admission.json'
        if remote_native:
            adapter=module('_gripper_remote_native_receipt',HERE/'native_gr00t.py')
            row=adapter.validate_external_admission(read(args.native_admission),spec['actual_training_step'],profile=args.profile);write(report,row)
        else:
            command=[execution.executable(args.policy_python,'policy'),'-I','-B',str(HERE/'native_gr00t.py'),'--resources',str(args.resources.resolve(strict=True)),
                '--checkpoint',plan['checkpoint'],'--step',str(spec['actual_training_step']),'--output',str(report)]
            if spec.get('native_run'):command+=['--layout','native-run']
            with (output/'native-admission.log').open('w') as log:
                child=subprocess.run(command,env=execution.environment(gpu='',python=args.policy_python),stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout)
            if child.returncode:raise RuntimeError('Native GR00T gripper CPU admission failed; inspect '+str(output/'native-admission.log'))
        row=read(report);plan.update(resources=row['resources'],checkpoint=row['checkpoint'],native_admission=row)
    elif not diagnostic and not admission:
        # Approved source/resource aliases are private; JAX/cache files never
        # go into the read-only original policy package.
        binder=module('_gripper_verified_resource_binder',HERE.parent/'dex_tac/evaluate.py')
        binder.prepare_policy_resources(spec['original'],args.resources,output/'policy-resources');plan['resources']=str(output/'policy-resources')
    processes=[];logs=[]
    with tempfile.TemporaryDirectory(prefix='dojo-gripper-') as addresses:
        addresses=Path(addresses);plan.update(render_socket=str(addresses/'figure.sock'),policy_socket=str(addresses/'policy.sock'))
        if external:plan['policy_socket']=str(args.external_policy_socket.expanduser().absolute())
        plan_file=output/'plan.json';write(plan_file,plan)
        if args.prepare_only:return dict(status='prepared_only',plan=str(plan_file),gpu_used=False,closed_loop_accepted=False)
        def launch(command,name,python,gpu=''):
            log=(output/(name+'.log')).open('w');logs.append(log);env=execution.environment(gpu=gpu,python=python)
            if name=='policy' and (plan.get('native_admission') or plan.get('own_native_admission')):env.update((plan.get('native_admission') or plan['own_native_admission']).get('environment',{}))
            env['OMNI_KIT_ACCEPT_EULA']='YES';env['MUJOCO_GL']='disable'
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True);processes.append(child);return child
        try:
            if not diagnostic or render_only:
                renderer_request=dict(service_dir=str(ACTIVE/'releases/outcome_compact_v2_20261202'),batch_dir=str(ACTIVE/'offline_eval_20261202/native_batch'),
                    scene_bundle=plan['scene_bundle'],assets_manifest=str(output/'assets-manifest.json'),renderer_output=str(output/'renderer'),render_socket=plan['render_socket'],gpu=0)
                write(output/'renderer-request.json',renderer_request)
                launch([execution.executable(args.renderer_python,'renderer'),'-I','-B',str(SUPPORT/'renderer_worker.py'),'--request',str(output/'renderer-request.json')],'renderer',args.renderer_python,args.renderer_gpu)
            if not diagnostic and not external:
                launch([execution.executable(args.policy_python,'policy'),'-I','-B',str(HERE/'policy_worker.py'),'--plan',str(plan_file),'--socket',plan['policy_socket']],'policy',args.policy_python,args.policy_gpu)
            if not diagnostic or render_only:
                end=time.monotonic()+args.timeout
                while not ((render_only or (Path(plan['policy_socket']).is_socket() if external else (addresses/'policy-ready.json').is_file())) and (addresses/'figure.sock').is_socket()):
                    if any(p.poll() is not None for p in processes):raise RuntimeError('Renderer/model failed before readiness; inspect private logs')
                    if time.monotonic()>end:raise TimeoutError('Gripper renderer/model startup timed out')
                    time.sleep(.1)
            command=[execution.executable(args.sim_python,'simulation'),'-I','-B',str(HERE/'evaluate.py'),'_simulate','--plan',str(plan_file)]
            if diagnostic:command+=['--diagnostic']
            if render_only:command+=['--render-only']
            child=launch(command,'simulation',args.sim_python)
            if child.wait(timeout=args.timeout+args.max_control_steps/50*30):raise RuntimeError('Gripper simulation failed; inspect '+str(output/'simulation.log'))
            if render_only:return read(output/'render-frame.json')
            score_command=[execution.executable(args.sim_python,'scoring'),'-I','-B',str(HERE/'score_rollout.py'),'--archive',str(output),'--output',str(output/'stage-evidence'),'--native-library',plan['native_library']]
            # Evidence is a child of this run, not a second input rollout.
            with (output/'scoring.log').open('w') as log:done=subprocess.run(score_command,env=execution.environment(gpu='',python=args.sim_python),stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout)
            if done.returncode:raise RuntimeError('Gripper original stage replay failed; inspect '+str(output/'scoring.log'))
            return read(output/'rollout.json')
        finally:
            execution.stop_processes(processes)
            for log in logs:log.close()


def main():
    def stopped(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,stopped)
    if sys.argv[1:2]==['_simulate']:
        p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--diagnostic',action='store_true');p.add_argument('--render-only',action='store_true');a=p.parse_args(sys.argv[2:]);simulate(read(a.plan),a.diagnostic,a.render_only);return 0
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);sub.add_parser('profiles')
    for name in ('run','control-preflight','render-preflight'):
        a=sub.add_parser(name);a.add_argument('--task',choices=list(PUBLIC),required=True);a.add_argument('--trial',type=int,default=0);a.add_argument('--seed',type=int,default=0)
        for key in ('scenes','sonic','capture-config','native-library','output','sim-python'):a.add_argument('--'+key,type=Path,required=True)
        a.add_argument('--max-control-steps',type=int,default=9000 if name=='run' else 2);a.add_argument('--timeout',type=float,default=600);a.add_argument('--prepare-only',action='store_true')
        a.add_argument('--score-cadence',choices=['legacy-archive-12hz','fullrate-capture20hz'],default='legacy-archive-12hz')
        if name=='run':
            a.add_argument('--profile',choices=list(PROFILES)+['Custom-gripper'],required=True);a.add_argument('--resources',type=Path);a.add_argument('--checkpoint',type=Path);a.add_argument('--checkpoint-step',type=int);a.add_argument('--adapter-config',type=Path)
            a.add_argument('--policy-python',type=Path);a.add_argument('--external-policy-socket',type=Path);a.add_argument('--native-admission',type=Path)
        if name in ('run','render-preflight'):
            for key in ('scene-bundle','renderer-python'):a.add_argument('--'+key,type=Path,required=True)
            a.add_argument('--renderer-gpu',default='0');a.add_argument('--policy-gpu',default='0')
    a=p.parse_args()
    if a.command=='profiles':result=dict(profiles=PROFILES,custom='Custom-gripper',tasks=PUBLIC,all_native_runtime_profiles_verified=False,terminal_only_outcome_produced=False)
    else:result=supervise(a)
    print(json.dumps(result,allow_nan=False));return 0


if __name__=='__main__':raise SystemExit(main())
