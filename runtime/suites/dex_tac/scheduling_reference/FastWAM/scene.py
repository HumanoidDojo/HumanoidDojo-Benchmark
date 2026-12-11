"""Isaac RTX + frozen MuJoCo + SONIC + FastWAM without TAC, S04 training scene."""
import argparse,json,os,sys,time,threading,uuid
from pathlib import Path
from contextlib import contextmanager
import numpy as np
from action_queue import CompleteActionQueue
from common import evaluation_condition,HERE,SCENES,TELEOP,TASKS,DEFAULT_SIM_RATE,atomic_npz,write_json,action_index

@contextmanager
def heartbeat(adapter):
 stop=threading.Event();errors=[];snapshot=adapter.snapshot().copy()
 def exchange():
  try:
   while not stop.is_set():adapter.transport.exchange(snapshot);stop.wait(.005)
  except BaseException as e:errors.append(e);stop.set()
 t=threading.Thread(target=exchange);t.start()
 try:yield
 finally:
  stop.set();t.join(timeout=20)
  if t.is_alive():raise TimeoutError('DDS heartbeat did not stop')
  if errors:raise errors[0]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--task',choices=TASKS,required=True);p.add_argument('--run',type=Path,required=True)
 p.add_argument('--headless',action='store_true');p.add_argument('--auto-start',action='store_true')
 p.add_argument('--duration',type=float,default=60);p.add_argument('--trials',type=int,default=1)
 p.add_argument('--sim-rate',type=float)
 p.add_argument('--execution-mode',choices=['queue_hold','async_replan'],default='queue_hold')
 p.add_argument('--episode',type=int,default=0);p.add_argument('--replan-frames',type=int,default=12)
 p.add_argument('--trial-plan',type=Path)
 p.add_argument('--pose-port',type=int,default=19756);p.add_argument('--prepare-only',action='store_true')
 a=p.parse_args()
 from trial_plan import make_plan,seed_generators
 plan=json.loads(a.trial_plan.read_text()) if a.trial_plan else make_plan(os.environ.get('DEX_MODEL_VARIANT','tactile'),a.task,a.trials,episode=a.episode)
 if len(plan['trials'])!=a.trials:p.error('Trial plan length mismatch')
 if a.sim_rate is None:a.sim_rate=DEFAULT_SIM_RATE[a.task]
 if not .25<=a.sim_rate<=1.:p.error('sim-rate must be in [0.25,1]')
 os.environ['DEX_SIM_RATE']=str(a.sim_rate)
 original_affinity=os.sched_getaffinity(0)
 frequencies={}
 for cpu in original_affinity:
  path=Path(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/base_frequency')
  if path.is_file():frequencies[cpu]=int(path.read_text())
 fast_affinity={cpu for cpu,freq in frequencies.items() if freq==max(frequencies.values())} if frequencies else original_affinity
 if a.trials<1 or a.duration<=0 or not 0<=a.episode<50 or not 1<=a.replan_frames<=29:p.error('Invalid episode, trials, duration or replan interval')
 if a.headless and not (a.auto_start or a.prepare_only):p.error('--headless requires --auto-start')
 env=renderer=pub=ctx=sonic=viewer=physics_threads=None;execution=None;trials=[];scoring_run=scoring=None;trial_record=None;persist_trial=None
 try:
  from frozen_scene import FrozenScene,FrozenAdapter
  sys.path[:0]=[str(TELEOP/'wuji_runtime/robocasa-tools'),str(TELEOP/'runtime/humanoidbench')]
  from isolated_sonic import SonicProcess
  sonic_root=Path(os.environ['SONIC_ROOT']);sys.path.insert(0,str(sonic_root))
  from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message,build_command_message
  import zmq
  from PIL import Image
  env=FrozenScene(a.task,a.episode);adapter=FrozenAdapter(env)
  env.tactile_every_step=False
  from physics_threads import PhysicsThreads
  if a.task=='S03':
   os.sched_setaffinity(0,fast_affinity)
   physics_threads=PhysicsThreads(4);physics_threads.bind(env.data)
   os.sched_setaffinity(0,original_affinity)
  keys=[]
  if not a.headless:
   from viewport_process import ProcessViewport
   viewer=ProcessViewport(env,keys,a.run)
  def pump(refresh=True):
   if (a.run/'stop').exists() or 'ESCAPE' in keys or (viewer and not viewer.is_running()):raise KeyboardInterrupt()
   if (a.run/'camera_failure.json').exists():raise RuntimeError((a.run/'camera_failure.json').read_text())
   # Isaac is offscreen. capture() pumps Kit when a policy image is needed;
   # app.update() here would render the entire RTX scene twice per control frame.
   if viewer and refresh:viewer.sync()
  # The camera worker owns Kit/RTX. Initial capture is outside active physics.
  atomic_npz(a.run/'render_request.npz',integration=env.integration_state(),state=env.training_state(),
   tactile=env.tactile.copy(),episode=a.episode,epoch='preview',frame=0,request_id=-1)
  deadline=time.monotonic()+300
  while not (a.run/'observation.npz').exists():
   pump();time.sleep(.01)
   if time.monotonic()>deadline:raise TimeoutError('Isolated camera startup timed out')
  with np.load(a.run/'observation.npz') as z:first={k:z[k].copy() for k in ('rgb','state','tactile')}
  atomic_npz(a.run/'sample.npz',**first);Image.fromarray(first['rgb']).save(a.run/'first_observation.png')
  write_json(a.run/'scene_ready.json',dict(evaluation_condition=evaluation_condition(a.task),task=a.task,training_episode=a.episode,scene_reset_index=env.reset_index,model_sha256=env._model_hash,physics='MuJoCo 3.3.1',renderer='Isaac Sim 5.1 RTX',window='none' if a.headless else 'MuJoCo',isaac_headless=True))
  if a.prepare_only:return
  from scoring_process import ProcessScoringRun
  scoring_run=ProcessScoringRun(a.run,a.duration,task=a.task)
  def persist_trial(reason,interrupted=False,status='completed'):
   nonlocal trial_record
   if trial_record is None:return
   trial_record['control_wall_seconds']=time.monotonic()-trial_start_wall
   report=scoring.finish(reason,interrupted=interrupted) if scoring else None
   if viewer and scoring:viewer.set_scoring(scoring.latest)
   trial_record.update(control_frames=frame,physics_steps=env.physics_steps,
    simulated_seconds=float(env.data.time)-trial_start_sim,wall_seconds=time.monotonic()-trial_start_wall,
    reason=reason,timings=timings,scoring=report)
   trials.append(trial_record);trial_record=None
   write_json(a.run/'result.json',dict(status=status,task=a.task,trials=trials,
    scoring_enabled=bool(scoring_run),task_success_evaluated=any((t.get('scoring') or {}).get('evaluation_valid',False) for t in trials),scoring_summary='scoring/summary.json' if scoring_run else None))
  ctx=zmq.Context();pub=ctx.socket(zmq.PUB);pub.setsockopt(zmq.LINGER,0);pub.bind(f'tcp://127.0.0.1:{a.pose_port}')
  execution=(a.run/'execution.jsonl').open('w',buffering=1);trials=[];request_id=0
  for trial in range(a.trials):
   if viewer:viewer.set_status('RESETTING' if trial else 'LOADING',plan['trials'][trial]['trial'],plan['trials'][-1]['trial'])
   entry=plan['trials'][trial];episode=entry['training_episode'];trial_seed=entry['seed']
   seed_generators(trial_seed)
   env.reset(episode);env.trial_seed=trial_seed;adapter=FrozenAdapter(env);epoch=uuid.uuid4().hex
   env.live_epoch=epoch;env.control_frame=0
   if physics_threads:physics_threads.bind(env.data)
   frame=0;timings=dict(camera_s=0.,physics_and_dds_s=0.,display_s=0.)
   trial_start_sim=float(env.data.time);trial_start_wall=time.monotonic()
   trial_record=dict(evaluation_condition=evaluation_condition(a.task),trial=entry['trial'],seed=trial_seed,training_episode=episode,scene_reset_index=env.reset_index,epoch=epoch,simulation_rate=a.sim_rate)
   trial_record.update(max_hand_clip_rad=0.,clipped_control_frames=0,execution_mode=a.execution_mode,action_horizon=32,inference_waits=0,inference_wait_wall_seconds=0.,hold_control_frames=0,physics_paused_during_inference=False)
   pelvis=env.model.body('g1_pelvis').id
   trial_record['stability']=dict(min_pelvis_height_m=float(env.data.xpos[pelvis,2]),max_pelvis_tilt_deg=0.)
   scoring=scoring_run.new_trial(env,entry['trial'],episode,epoch) if scoring_run else None
   env.scoring=scoring
   if viewer and scoring:viewer.set_scoring(scoring.latest)
   sonic=SonicProcess(sonic_root,a.run/f'sonic_{epoch}',input_type='zmq_manager',teleop=True,pico=False,
    zmq_port=a.pose_port,feedback_port=a.pose_port+1,inference_backend='cpu',tracking_loss='stop',pipeline_dds=True)
   adapter.transport=sonic;frame=0;chunk=None;origin=0;pred_id=-1;pending=False;last_request=-10000;pending_since=None
   action_queue=CompleteActionQueue()
   timings=dict(camera_s=0.,physics_and_dds_s=0.,display_s=0.,max_control_lag_s=0.)
   def wait_for(predicate,timeout=180,tick=pump):
    end=time.monotonic()+timeout
    with heartbeat(adapter):
     while not predicate():
      if time.monotonic()>end:raise TimeoutError('Controller/policy readiness timeout')
      tick();time.sleep(.005)
   def request():
    nonlocal pending,last_request,request_id,pending_since
    capture_start=time.perf_counter()
    obs=dict(integration=env.integration_state(),state=env.training_state(),tactile=env.tactile.copy(),episode=episode,seed=trial_seed)
    timings['camera_s']+=time.perf_counter()-capture_start
    atomic_npz(a.run/'render_request.npz',**obs,epoch=epoch,frame=frame,request_id=request_id)
    request_id+=1;pending=True;last_request=frame;pending_since=time.monotonic()
   def result():
    nonlocal chunk,origin,pred_id,pending
    path=a.run/'prediction.npz'
    if not path.exists():return False
    with np.load(path,allow_pickle=False) as z:
     ident=int(z['request_id']);source_frame=int(z['frame'])
     if str(z['epoch'])!=epoch or ident<=pred_id:return False
     candidate=z['action'].copy();latency=float(z['inference_s']);camera_s=float(z['camera_s']) if 'camera_s' in z else 0.
    if candidate.shape!=(32,104) or not np.isfinite(candidate).all():raise ValueError('Invalid prediction')
    if a.execution_mode=='queue_hold':
     if not pending or source_frame!=last_request:raise ValueError('Prediction does not match pending observation')
     action_queue.accept(candidate,ident,source_frame,frame)
     waited=time.monotonic()-pending_since
     if frame>0:
      trial_record['inference_waits']+=1;trial_record['inference_wait_wall_seconds']+=waited
      execution.write(json.dumps(dict(event='queue_refill',epoch=epoch,frame=frame,source_frame=source_frame,wait_wall_s=waited,physics_advanced=frame>source_frame,hold_frames=frame-source_frame))+'\n')
    else:action_index(frame,source_frame)
    chunk,origin,pred_id,pending=candidate,source_frame,ident,False
    execution.write(json.dumps(dict(event='prediction',epoch=epoch,frame=frame,source_frame=origin,request_id=ident,inference_s=latency,execution_start_frame=frame if a.execution_mode=='queue_hold' else origin))+'\n');return True
   def send(row):
    bounds=env.model.actuator_ctrlrange[env.hand_act];hands=np.clip(row[64:],*bounds.T);error=float(np.max(np.abs(row[64:]-hands)))
    # The training environment saturates position targets at its archived
    # actuator limits. Preserve that behavior; a finite overshoot is not a
    # system failure. Invalid/nonfinite chunks are rejected in result().
    trial_record['max_hand_clip_rad']=max(trial_record['max_hand_clip_rad'],error)
    if error>1e-7:trial_record['clipped_control_frames']+=1
    pub.send(pack_pose_message(dict(token_state=row[:64].reshape(1,64),frame_index=np.array([frame],np.int64)),topic='pose',version=4))
    return hands,error
   try:
    wait_for(lambda:'Init Done' in sonic.log_text,90);sonic.init_done=True
    if viewer:viewer.set_status('READY',plan['trials'][trial]['trial'],plan['trials'][-1]['trial'])
    print(f'{a.task} episode {episode} ready: S start, R reset, Esc exit',flush=True)
    if not a.auto_start:
     wait_for(lambda:any(k in ('S','R','ESCAPE') for k in keys),86400)
     if 'ESCAPE' in keys:raise KeyboardInterrupt()
     if 'R' in keys:
      keys.clear();persist_trial('user_reset',interrupted=True);continue
    keys.clear()
    if viewer:viewer.set_status('STARTING',plan['trials'][trial]['trial'],plan['trials'][-1]['trial'])
    request();wait_for(result,300)
    last_boot=0
    def startup():
     nonlocal last_boot
     pump()
     if time.monotonic()-last_boot>.02:
      pub.send(build_command_message(start=False,stop=False,planner=False));send(chunk[0]);pub.send(build_command_message(start=True,stop=False,planner=False));last_boot=time.monotonic()
    wait_for(lambda:'transitioning to CONTROL state' in sonic.log_text,60,startup);sonic.started=True
    if viewer:viewer.set_status('RUNNING',plan['trials'][trial]['trial'],plan['trials'][-1]['trial'])
    if scoring:scoring.start()
    # Restrict only this control thread, after starting its workers, to the
    # fastest core class on hybrid CPUs. Restore before creating the next trial.
    os.sched_setaffinity(0,fast_affinity)
    trial_record['control_cpu_affinity']=sorted(fast_affinity)
    started=trial_start_sim=float(env.data.time);wall=trial_start_wall=time.monotonic();reason='duration'
    sonic.wall_anchor=wall;sonic.sim_anchor=started
    timings={k:0. for k in timings}
    while frame<round(a.duration*50):
     loop_start=time.perf_counter()
     pump(refresh=False)
     if 'ESCAPE' in keys:raise KeyboardInterrupt()
     if 'R' in keys:keys.clear();reason='user_reset';break
     result()
     holding=False
     if a.execution_mode=='queue_hold':
      # Never block the control loop for inference. After row 31, observe and
      # request the next chunk, holding the final target until it arrives.
      if action_queue.empty and not pending:request()
      if pending and time.monotonic()-pending_since>5.:raise TimeoutError('Policy observation/inference exceeded 5 seconds while physics continued')
      row,index,holding=action_queue.pop_or_hold()
      if holding:trial_record['hold_control_frames']+=1
      hands,error=send(row)
     else:
      if not pending and frame-last_request>=a.replan_frames:request()
      index=action_index(frame,origin);hands,error=send(chunk[index])
     physics_start=time.perf_counter();pre_physics_s=physics_start-loop_start
     for _ in range(20):
      adapter.step(hands)
     env.refresh_tactile()
     physics_wall_s=time.perf_counter()-physics_start
     timings['physics_and_dds_s']+=physics_wall_s
     log_start=time.perf_counter()
     execution.write(json.dumps(dict(event='action',epoch=epoch,frame=frame,chunk_row=index,prediction=pred_id,holding_last_action=holding,source_frame=origin,hand_clip_rad=error,tactile_max=float(env.tactile.max()),sim_time=float(env.data.time)))+'\n')
     # Preserve the original post-step kinematic refresh for SONIC, without
     # updating USD/RTX until request() actually needs a new policy image.
     display_start=time.perf_counter();log_io_s=display_start-log_start
     if scoring:
      previous=scoring.latest;scoring.publish()
      if viewer and scoring.latest is not previous:viewer.set_scoring(scoring.latest)
     env._kinematics();pump()
     stability=trial_record['stability']
     stability['min_pelvis_height_m']=min(stability['min_pelvis_height_m'],float(env.data.xpos[pelvis,2]))
     stability['max_pelvis_tilt_deg']=max(stability['max_pelvis_tilt_deg'],float(np.degrees(np.arccos(np.clip(env.data.xmat[pelvis].reshape(3,3)[2,2],-1.,1.)))))
     timings['display_s']+=time.perf_counter()-display_start
     frame+=1;env.control_frame=frame
     lag=time.monotonic()-(sonic.wall_anchor+(float(env.data.time)-sonic.sim_anchor)/a.sim_rate)
     timings['max_control_lag_s']=max(timings['max_control_lag_s'],lag)
     if lag>.1:
      execution.write(json.dumps(dict(event='clock_lag',epoch=epoch,frame=frame,lag_s=lag,pre_physics_s=pre_physics_s,physics_wall_s=physics_wall_s,log_io_s=log_io_s,display_wall_s=time.perf_counter()-display_start,loop_wall_s=time.perf_counter()-loop_start))+'\n')
     if lag>.25:raise RuntimeError(f'Control clock lag {lag:.3f}s exceeds Office limit 0.25s; evaluation invalid')
     if scoring and scoring.finished:reason=scoring.runtime.reason;break
    sonic.wall_anchor=None
    persist_trial(reason)
   finally:
    os.sched_setaffinity(0,original_affinity)
    env.scoring=None
    if sonic:sonic.close();sonic=None
  if viewer:viewer.set_status('COMPLETE',plan['trials'][-1]['trial'],plan['trials'][-1]['trial'])
 except KeyboardInterrupt:
  if persist_trial:persist_trial('user_stop',interrupted=True,status='stopped')
  write_json(a.run/'result.json',dict(status='stopped',task=a.task,trials=trials,scoring_enabled=bool(scoring_run),task_success_evaluated=any((t.get('scoring') or {}).get('evaluation_valid',False) for t in trials),scoring_summary='scoring/summary.json' if scoring_run else None))
 except BaseException:
  import traceback
  error=traceback.format_exc();score_error=None
  try:
   if persist_trial:persist_trial('runtime_error',interrupted=True,status='failed')
  except BaseException:score_error=traceback.format_exc()
  write_json(a.run/'failure.json',dict(error=error,scoring_finalization_error=score_error));print(error,flush=True)
  if sonic:sonic.close()
  if viewer:viewer.close()
  if execution:execution.flush()
  sys.stdout.flush();sys.stderr.flush();os._exit(1)
 finally:
  if sonic:sonic.close()
  if viewer:viewer.close()
  if env:env.close()
  if physics_threads:physics_threads.close()
  if pub is not None:pub.close()
  if ctx is not None:ctx.term()
  if execution:execution.close()
  # Kit's close may exit with 0; failure.json is checked by the parent as well.
if __name__=='__main__':main()
