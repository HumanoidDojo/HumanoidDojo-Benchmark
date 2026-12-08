"""Run a policy once and capture lossless physics; score only after simulation."""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import traceback
from fullspeed import read,write,file_sha,case_seed
from native_worker import paths,load_environment,restore


def collect(args):
    config=read(args.config);paths(config)
    import numpy as np
    from action_tools import control_actions
    from g1_humanoidbench_bridge import SonicAdapter
    from sonic_policy_backend import SonicMotionEncoder,SonicPolicyBackend
    from shared_renderer import SharedObservation
    from transport import SocketPolicy
    from trajectory_archive import TrajectoryRecorder
    from terminal_monitor import TaskTerminalMonitor,EpisodeTerminal
    ck=read(args.checkpoint);task=read(config['assets_manifest'])['tasks'][args.task]
    from scene_queue import RULE_ID
    outcome_mode=config.get('outcome_protocol')==RULE_ID
    native_rate=ck['spec'].get('native_rate_hz',30)
    horizon=ck['spec'].get('action_horizon',30)
    prompt=task['prompt']
    root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    case=task['cases'][args.trial];evidence=read(case['manifest'])
    progress=Path(args.progress) if args.progress else root/'progress.json'
    counts=dict(global_step=0,scored_step=0,policy_calls=0,phase='preparation')
    limit=args.max_control_steps*10;seed=case_seed(config['master_seed'],args.task,args.trial)
    identity=dict(checkpoint=ck['id'],task=args.task,trial=args.trial,seed=seed,
                  checkpoint_sha256=ck['checkpoint_sha256'],smoke_test=args.smoke,
                  max_control_steps=args.max_control_steps,formal_denominator=0 if args.smoke else 1)
    if outcome_mode:
        write(root/'episode_manifest.json',dict(**identity,control_hz=50,physics_dt=.002,
              ruleset=RULE_ID,initial_sha256=case['sha256'],model_sha256=task['model_sha256'],
              policy_prompt=prompt,trajectory_fps=12))
    recorder=None;terminal=None;started=time.monotonic();stop_reason='control_step_limit';error=None

    def publish(status):
        write(progress,dict(task=args.task,status=status,policy_calls=counts['policy_calls'],
            completed_control_steps=counts['scored_step']//10,max_control_steps=args.max_control_steps,
            global_physics_steps=counts['global_step'],wall_seconds=time.monotonic()-started,output=str(root),
            **(terminal.progress() if terminal else {})))

    with ExitStack() as resources:
        env=load_environment(task);resources.callback(env.close)
        adapter=SonicAdapter(env,Path(config['sonic_root']));restore(env,adapter,case)
        import mujoco as mj
        from simulation_visibility import apply_live_visibility
        write(root/'live-visibility.json',apply_live_visibility(env.model,mj,args.task))
        camera=config.get('camera_overrides',{}).get(args.task)
        if camera:
            from camera_profile import apply_camera
            apply_camera(env,camera)
        encoder=SonicMotionEncoder(sonic_root=Path(config['sonic_root']))
        controller=SonicPolicyBackend(env.model,env.data,adapter,sonic_root=Path(config['sonic_root']))
        observation_dir = root
        if outcome_mode and config.get('export_outcomes_only') and not args.smoke:
            observation_dir = Path(resources.enter_context(
                tempfile.TemporaryDirectory(prefix='.observation-', dir=root)))
        settings={**config['rendering'],'task_id':args.task,'save_observations':False}
        if (outcome_mode and not args.smoke
                and config.get('isaac_optimization',{}).get('admission')=='measured-dual-v2'):
            from optional_isaac import open_camera
            renderer=open_camera(SharedObservation,env,settings,observation_dir,Path(args.checkpoint).parent,args.trial)
        else:
            renderer=SharedObservation(env,settings,observation_dir)
        if outcome_mode and not args.smoke and ck.get('backend') == 'pi05':
            from pi05_borrow.borrow_client import install
            install(renderer, Path(args.checkpoint).parent, args.task, args.trial)
        resources.callback(renderer.close)
        if observation_dir != root:
            # The READY reply means Kit has already loaded and checked this file.
            # The recorder publishes the model used for replay by checksum.
            (observation_dir/'isaac/model.mjb').unlink(missing_ok=True)
        spec=ck['spec']
        sensor=None
        if spec.get('gripper_recipe')=='dex3_v3' and spec['use_tactile']:
            sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'offline_eval_20261202/gripper4_runtime_20261203'))
            from gripper_observation import ContactDepth
            sensor=ContactDepth(env.model,env.data)
        wire_spec=dict(spec,raw_state_dim=spec.get('wire_state_dim',spec['raw_state_dim']))
        policy=SocketPolicy(args.policy_socket,prompt,wire_spec,600);resources.callback(policy.close)
        names=spec.get('input_joint_names',ck['joint_names']);by_name=dict(zip(adapter.names,adapter.qa,strict=True))
        qa=np.array([by_name[n.removeprefix('g1_')] for n in names]);assert len(qa)==43
        if outcome_mode:
            from compact_recorder import CompactRecorder as SampledRecorder
            recorder=SampledRecorder(env,root/'trajectory',identity=identity,case=evidence,task_spec=task,
                                     codec=dict(mode='xor',level=9,bit_exact=True,compression='zstd'))
        else:recorder=TrajectoryRecorder(env,root/'trajectory',identity=identity,case=evidence,task_spec=task)
        write(root/'policy.json',ck)
        write(root/'runtime.json',dict(controller=controller.provenance,adapter=adapter.provenance,
            physical_step_dt=.002,control_hz=50,policy_action_hz=native_rate,execute_steps_per_replan=10,
            video=False,viewer=False,online_quality_scoring=False,outcome_ruleset=RULE_ID if outcome_mode else None))
        recorder.capture(kind='initial',phase='preparation',global_step=0,scored_step=0)
        native_step=env.step

        def step():
            native_step()
            counts['global_step']+=1
            if counts['phase']=='scored':counts['scored_step']+=1
            recorder.capture(kind='physics',phase=counts['phase'],global_step=counts['global_step'],scored_step=counts['scored_step'])
            if terminal is not None:terminal.capture_step()

        env.step=step
        try:
            pose=env.data.qpos[adapter.qa].copy();q=np.tile(pose[:29],(10,1));dq=np.zeros_like(q)
            root_quat=slice(adapter.rootqa+3,adapter.rootqa+7);quats=np.tile(env.data.qpos[root_quat],(10,1))
            encoder.reset_heading(quats[0],quats[0]);controller.history.clear();controller.last_action[:]=0
            controller.policy_ticks=0;controller.previous_time=None
            control_index=0;publish('PREPARING')
            for _ in range(100):
                token,_=encoder.encode_g1(q,dq,quats,env.data.qpos[root_quat],playing=False)
                command,_=controller.step(token,pose[29:]);recorder.control(control_index,command,token=token,hands=pose[29:],global_step=counts['global_step'],scored_step=0)
                control_index+=1
                for _ in range(10):adapter.apply_command(command);env.step();adapter.check()
            counts['phase']='scored'
            recorder.capture(kind='boundary',phase='scored',global_step=counts['global_step'],scored_step=0)
            if outcome_mode:
                from outcome_monitor import OutcomeMonitor
                terminal=OutcomeMonitor(env,root,identity,evidence,task)
                terminal.check()
            else:terminal=TaskTerminalMonitor(env)
            first_rgb=renderer.rgb()
            if args.barrier:
                barrier=Path(args.barrier);write(barrier/f'{args.task}.ready.json',dict(task=args.task,ready=True))
                publish('READY')
                deadline=time.monotonic()+1200
                while not (barrier/'GO').exists():
                    if time.monotonic()>deadline:raise TimeoutError('Eight-task start barrier timed out')
                    time.sleep(.2)
            publish('COLLECTING');rng=np.random.default_rng(seed);heartbeat=0.
            while counts['scored_step']<limit:
                rgb=first_rgb if counts['policy_calls']==0 else renderer.rgb()
                state=env.data.qpos[qa].astype('<f4')
                if spec['raw_state_dim']==46:
                    from sonic_policy_backend import native_gravity_direction
                    gravity=native_gravity_direction(env.data.qpos[adapter.rootqa+3:adapter.rootqa+7])
                    state=np.asarray(np.r_[state,gravity],dtype='<f4')
                if state.shape!=(spec['raw_state_dim'],):raise ValueError('Native policy state layout differs')
                sample_seed=int(rng.integers(0,2**63))
                recorder.capture(kind='inference_state',phase='scored',global_step=counts['global_step'],scored_step=counts['scored_step'])
                observation=np.concatenate((state,sensor.sample())) if sensor is not None else state
                tick=time.monotonic();actions=policy(rgb,observation,sample_seed);latency=time.monotonic()-tick
                recorder.inference(counts['policy_calls'],rgb=rgb,state=state,actions=actions,seed=sample_seed,
                    prompt=prompt,global_step=counts['global_step'],scored_step=counts['scored_step'],latency_s=latency)
                counts['policy_calls']+=1
                for row in control_actions(actions,native_rate,horizon)[:10]:
                    if counts['scored_step']>=limit:break
                    command,_=controller.step(row[:64],row[64:]);recorder.control(control_index,command,
                        token=row[:64],hands=row[64:],global_step=counts['global_step'],scored_step=counts['scored_step'])
                    control_index+=1
                    for _ in range(10):
                        adapter.apply_command(command);env.step()
                        if outcome_mode:
                            if not all(np.isfinite(v).all() for v in (env.data.qpos,env.data.qvel,env.data.ctrl)):
                                raise RuntimeError('Nonfinite MuJoCo state')
                        else:adapter.check()
                if time.monotonic()>=heartbeat:publish('COLLECTING');heartbeat=time.monotonic()+1
        except EpisodeTerminal as exc:
            stop_reason=exc.reason
            write(root/'termination.json',dict(reason=exc.reason,native_functional_evidence=exc.snapshot,
                physical_step=counts['scored_step'],quality_scoring_deferred=not outcome_mode))
        except KeyboardInterrupt:
            stop_reason='manual'
            raise
        except RuntimeError as exc:
            if 'lost balance' in str(exc) and counts['phase']=='scored':stop_reason='physical_safety_stop: '+str(exc)
            else:error=f'{type(exc).__name__}: {exc}';stop_reason='collection_error';(root/'error.log').write_text(traceback.format_exc())
        except BaseException as exc:
            error=f'{type(exc).__name__}: {exc}';stop_reason='collection_error';(root/'error.log').write_text(traceback.format_exc())
        finally:
            recorder.close(finish_reason=stop_reason,error=error)
            result=None
            if outcome_mode and terminal is not None:
                reason='system_error' if error else 'deadline' if counts['scored_step']>=limit else 'manual'
                result=terminal.close(reason)
            status='COLLECTION_ERROR' if error else 'COLLECTED'
            write(root/'collection.json',dict(identity=identity,status=status,stop_reason=stop_reason,error=error,
                **counts,recording='lossless physical states; no video',task_success=(result['status']=='SUCCESS'
                if result and result['status'] in ('SUCCESS','FAILURE') else None),scoring_deferred=not outcome_mode,
                outcome_status=result['status'] if result else None,
                elapsed_wall_seconds=time.monotonic()-started,trajectory_manifest_sha256=file_sha(root/'trajectory/manifest.json')))
            publish(status)
    if error:raise RuntimeError(error)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--task',required=True);p.add_argument('--trial',type=int,default=0);p.add_argument('--output',required=True)
    p.add_argument('--policy-socket',required=True);p.add_argument('--progress');p.add_argument('--barrier')
    p.add_argument('--max-control-steps',type=int,default=9000);p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    def stop(signum,frame):raise KeyboardInterrupt('Collector stopped')
    signal.signal(signal.SIGTERM,stop);collect(a)


if __name__=='__main__':main()
