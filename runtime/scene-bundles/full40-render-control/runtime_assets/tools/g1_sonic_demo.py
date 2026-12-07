"""Run the existing local GEAR-SONIC controller inside native RoboCasa."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pty
import signal
import socket
import subprocess
import threading
import time
import numpy as np

HERE=Path(__file__).resolve().parent
DEFAULT_ROOT=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')


class TeleopStopped(RuntimeError):
    pass


class SceneReset(Exception):
    """End this controller session and reload the scene from its original seed."""


class BenchmarkFinished(Exception):
    """A latched task result was shown; end without classifying a new failure."""


def sonic_process_environment(root, base_env=None):
    """Keep the Unitree C/C++ DDS libraries paired, even in a ROS terminal.

    LD_LIBRARY_PATH overrides the executable's RUNPATH. ROS Humble's ddsc
    must not be combined with Unitree's ddscxx: their serialization ABI differs.
    Both SDK entry points configure DDS on lo explicitly; inherited robot/ROS
    interface overrides must not leak into these simulation-only children.
    """
    env = dict(os.environ if base_env is None else base_env)
    architecture = {'amd64': 'x86_64', 'arm64': 'aarch64'}.get(os.uname().machine, os.uname().machine)
    library_dir = Path(root)/'gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/lib'/architecture
    for name in ('libddsc.so.0', 'libddscxx.so.0'):
        if not (library_dir/name).is_file():
            raise FileNotFoundError(f'Missing paired Unitree DDS runtime: {library_dir/name}')
    directory = str(library_dir.resolve())
    inherited = [p for p in env.get('LD_LIBRARY_PATH', '').split(':') if p and p != directory]
    env['LD_LIBRARY_PATH'] = ':'.join([directory, *inherited])
    env.pop('CYCLONEDDS_URI', None)
    env.pop('CYCLONEDDS_HOME', None)
    return env


def should_render_live(now, last_render, lag):
    """Target 25 Hz on the 50 Hz control loop; back off only while far behind.

    15--40 ms lag used to force the display down to 10 Hz indefinitely. Let
    control catch up during intervening steps without starving visual feedback.
    Above 80 ms use 10 Hz; the existing 250 ms stop remains unchanged.
    """
    age = now-last_render
    return age >= .04-1e-9 and (lag < .08 or (age >= .1-1e-9 and lag < .2))


def should_capture_live(sim_time, last_image, lag):
    """Keep fresh camera groups under moderate lag without overrunning control.

    CaptureStream still enforces the requested camera_fps. Recover at up to
    25 Hz below 80 ms lag, or 10 Hz below 180 ms; recovery takes the main
    viewer's drawing slot rather than rendering both in the same step.
    """
    age = sim_time-last_image
    return (lag < .020 or (age >= .04-1e-9 and lag < .08)
            or (age >= .1-1e-9 and lag < .18))


def wait_benchmark_result(viewer, sonic, controller, capture, benchmark, keys, previews=None):
    """Freeze physics, not qpos constraints; keep display and DDS responsive."""
    if viewer is None:
        return False
    if not (np.isfinite(controller.data.qpos).all() and np.isfinite(controller.data.qvel).all()):
        return False
    import glfw
    last_render = 0.
    heartbeat = True
    while viewer.is_running():
        if glfw.KEY_R in keys:
            keys.clear()
            return True
        if any(k in (glfw.KEY_ESCAPE, glfw.KEY_SPACE, glfw.KEY_O) for k in keys):
            keys.clear()
            return False
        keys.clear()
        if heartbeat and hasattr(sonic, '_exchange_once'):
            try:
                sonic._exchange_once(controller.snapshot(), pace=False)
            except Exception as exc:
                # A late DDS/headset stop must never overwrite a settled score.
                heartbeat = False
                print(f'Benchmark result retained; terminal DDS stopped: {exc}', flush=True)
        if capture:
            try:
                capture.announce('benchmark_finished')
            except Exception as exc:
                print(f'Benchmark result retained; terminal capture stopped: {exc}', flush=True)
                capture = None
        viewer.status = (f'A05 {benchmark.status}: {benchmark.reason}\n'
                         'Left Grip+A: save clip | Left Grip+B: discard clip\n'
                         'Save clip before R: retry / Esc: exit')
        if previews:
            previews.status = benchmark.status
        now = time.monotonic()
        draw = now-last_render >= .05
        viewer.sync(render=draw)
        if hasattr(viewer, 'sync_closeup'):
            viewer.sync_closeup(busy=draw)
        if draw:
            last_render = now
        time.sleep(.002 if heartbeat else .02)
    return False


def receive(sock,size):
    data=bytearray()
    while len(data)<size:
        chunk=sock.recv(size-len(data))
        if not chunk: raise RuntimeError('SONIC DDS worker disconnected')
        data.extend(chunk)
    return bytes(data)


class SonicProcess:
    def __init__(self,root,out,input_type='keyboard',teleop=False,zmq_host='127.0.0.1',
                 zmq_port=15556,feedback_port=15557,pico=False,tracking_loss='stop',pose_trace=False,
                 pico_pitch_mode='upstream', inference_backend='tensorrt', pipeline_dds=False, scene_reset_button=False):
        self.root=root;self.out=out
        self.scene_reset_request = out/'scene_reset_request.json' if pico and scene_reset_button else None
        self.worker=self.policy=self.sock=None
        self.master=None;self.log_text='';self.lock=None
        self.wall_anchor=self.sim_anchor=None
        self.teleop=teleop;self.started=False;self.init_done=False;self.teleop_status=None
        self.pipeline_dds=pipeline_dds
        self._dds_pending=False
        self._dds_sent_at=None
        self._dds_last_reply=None
        self._dds_last_reply_at=None
        self.input_selected=None;self.input_since=time.monotonic()
        self.tracking_loss=tracking_loss
        self.on_tracking_wait=self.on_tracking_resume=None
        self.tracking_waits=[]
        self.on_pose_pause=self.on_pose_resume=None
        self.pose_pauses=[]
        self._native_pose_pause=None
        self.pico=None;self.pico_log=None
        deploy=root/'gear_sonic_deploy'
        if inference_backend not in ('tensorrt', 'hybrid', 'cpu'):
            raise ValueError('Unknown SONIC inference backend: '+str(inference_backend))
        from sonic_cpu_backend import ensure_backend
        executable=ensure_backend(root, inference_backend)
        self.inference_backend=inference_backend
        python=root/'.venv_sim/bin/python'
        files=[executable,python,deploy/'policy/release/model_decoder.onnx',
               deploy/'policy/release/model_encoder.onnx',
               deploy/'policy/release/observation_config.yaml',
               deploy/'planner/target_vel/V2/planner_sonic.onnx']
        for file in files:
            if not file.exists():raise FileNotFoundError(f'Missing local SONIC component: {file}')
        runtime_env = sonic_process_environment(root)
        for entry in Path('/proc').iterdir():
            if not entry.name.isdecimal():continue
            try:argv=(entry/'cmdline').read_bytes().split(b'\0')
            except (OSError,ProcessLookupError):continue
            names=[Path(a.decode(errors='replace')).name for a in argv if a]
            if names and (names[0]=='g1_deploy_onnx_ref' or 'run_sim_loop.py' in names):
                raise RuntimeError(f'Another SONIC/DDS simulation is running (PID {entry.name}); close it first')
        out.mkdir(parents=True,exist_ok=True)
        from g1_sim_pause import SimulationPauseControl
        self.pause_control=SimulationPauseControl(out/'simulation_pause')
        runtime_env['G1_SIM_PAUSE_DIR']=str(self.pause_control.directory)
        (out/'inference_backend.json').write_text(json.dumps({
            'backend': inference_backend, 'executable': str(executable),
            'encoder_decoder': 'TensorRT GPU' if inference_backend == 'tensorrt' else 'ONNX Runtime CPU FP32',
            'planner': 'ONNX Runtime CPU' if inference_backend == 'cpu' else 'TensorRT GPU',
            'control_period_s': .02,
        }, indent=2))
        (out/'dds_runtime.json').write_text(json.dumps({
            'library_directory': runtime_env['LD_LIBRARY_PATH'].split(':')[0],
            'interface': 'lo',
            'cleared_inherited_variables': [key for key in ('CYCLONEDDS_URI', 'CYCLONEDDS_HOME')
                                            if key in os.environ],
        }, indent=2))
        self.lock=open(HERE/'.g1_sonic.lock','w')
        try:fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('A RoboCasa SONIC instance is already running')
        self.worker_log=open(out/'dds.log','w')
        self.policy_log=open(out/'sonic.log','w')
        try:
            self.sock,peer=socket.socketpair()
            self.sock.settimeout(15)
            worker_args=[str(python),str(HERE/'g1_sonic_dds_worker.py'),
                '--fd',str(peer.fileno()),'--sonic-root',str(root)]
            if teleop:worker_args+=['--teleop-host',zmq_host,'--teleop-port',str(zmq_port)]
            self.worker=subprocess.Popen(worker_args,pass_fds=(peer.fileno(),),
                stdout=self.worker_log,stderr=subprocess.STDOUT,env=runtime_env)
            peer.close()
            if receive(self.sock,5)!=b'READY':raise RuntimeError('Invalid DDS handshake')
            self.sock.settimeout(.5)
            self.master,slave=pty.openpty()
            args=[str(executable),'lo','policy/release/model_decoder.onnx','reference/example/',
                  '--obs-config','policy/release/observation_config.yaml',
                  '--encoder-file','policy/release/model_encoder.onnx',
                  '--planner-file','planner/target_vel/V2/planner_sonic.onnx',
                  '--input-type',input_type,'--disable-crc-check','--zmq-out-port',str(feedback_port),
                  '--zmq-host',zmq_host,'--zmq-port',str(zmq_port)]
            self.policy=subprocess.Popen(args,cwd=deploy,stdin=slave,stdout=slave,
                                         stderr=slave,start_new_session=True,env=runtime_env)
            os.close(slave)
            self.reader=threading.Thread(target=self.read_log,daemon=True);self.reader.start()
            if pico:
                self.pico_log=open(out/'pico.log','w')
                pico_args=[str(root/'.venv_teleop/bin/python'),'-u',
                    str(HERE/'g1_sonic_pico.py'),'--sonic-root',str(root),
                    '--port',str(zmq_port),'--feedback-port',str(feedback_port),
                    '--hand-input-log',str((out/'hand_inputs.jsonl').resolve()),
                    '--pose-alignment-log',str((out/'pose_alignment.jsonl').resolve()),
                    '--pico-pitch-mode',pico_pitch_mode]
                if self.scene_reset_request is not None:
                    pico_args += ['--scene-reset-request', str(self.scene_reset_request.resolve())]
                if pose_trace:pico_args+=['--trace-file',str((out/'pose_timing.jsonl').resolve())]
                self.pico=subprocess.Popen(pico_args,
                    cwd=root,stdout=self.pico_log,stderr=subprocess.STDOUT,start_new_session=True)
                self.pico_reader=threading.Thread(target=self.read_pico_notices,daemon=True)
                self.pico_reader.start()
        except BaseException:
            self.close();raise

    def read_log(self):
        try:
            while True:
                raw=os.read(self.master,65536)
                if not raw:break
                text=raw.decode(errors='replace').replace('\r','')
                self.policy_log.write(text);self.policy_log.flush()
                self.log_text=(self.log_text+text)[-200000:]
                if 'Init Done' in self.log_text:
                    self.init_done=True
        except OSError:pass

    def key(self,value):
        if self.policy.poll() is not None:raise RuntimeError('SONIC exited; see '+str(self.out/'sonic.log'))
        os.write(self.master,value.encode())

    def consume_scene_reset(self):
        """Consume a local request once; a fresh session owns a fresh file path."""
        path = getattr(self, 'scene_reset_request', None)
        if path is None:
            return False
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False

    def read_pico_notices(self):
        # Body tracking rejection must be visible in the launching terminal,
        # including while physics is waiting for the four-button start edge.
        # Reading the SDK log happens off the feedback/physics thread.
        try:
            with (self.out/'pico.log').open(errors='replace') as log:
                while True:
                    line=log.readline()
                    if line:
                        if line.startswith('[PICO tracking]'):
                            print(line.rstrip(),flush=True)
                    elif self.pico.poll() is not None:
                        break
                    else:
                        time.sleep(.05)
        except OSError:
            pass

    def _exchange_once(self,state,pace=True):
        if self.pico is not None and self.pico.poll() is not None:
            error='PICO streamer exited; see '+str(self.out/'pico.log')
            try:
                pico_text = (self.out/'pico.log').read_text(errors='replace')
                if 'Address already in use' in pico_text or 'PICO input port ' in pico_text:
                    error += '; PICO input port is already in use. Restart with --restart-existing.'
                tracking_errors=[line for line in pico_text.splitlines() if 'TrackingInputError:' in line]
                if tracking_errors:
                    error += '; '+tracking_errors[-1]
            except OSError:
                pass
            if self.pico.returncode:raise RuntimeError(error)
            raise TeleopStopped(error)
        if self.policy is not None and self.policy.poll() is not None:
            raise RuntimeError('SONIC exited; see '+str(self.out/'sonic.log'))
        if pace and self.wall_anchor is not None:
            delay=self.wall_anchor+state[0]-self.sim_anchor-time.monotonic()
            if delay>0:time.sleep(min(delay,.02))
        size=225 if self.teleop else 219
        payload=np.asarray(state,dtype='<f8').tobytes()
        if getattr(self, 'pipeline_dds', False) and self.started:
            # DDS commands are already asynchronous latest-value messages.
            # Keep one state request in flight so its serialization/publication
            # overlaps physics, rather than waiting for each 500 Hz round trip.
            if self._dds_pending:
                result=np.frombuffer(receive(self.sock,size*8),dtype='<f8').copy()
                measured_since=self._dds_sent_at
            else:
                if self._dds_last_reply is None:
                    raise RuntimeError('DDS pipeline requires a synchronous activation reply')
                result=self._dds_last_reply.copy()
                measured_since=self._dds_last_reply_at
            sent_at=time.monotonic()
            self.sock.sendall(payload)
            self._dds_sent_at=sent_at
            self._dds_pending=True
            # Replies describe an earlier snapshot. Conservatively age both
            # motor and tracking freshness by the full in-flight duration.
            elapsed=max(0., time.monotonic()-measured_since)
            result[215:218]+=elapsed
            if self.teleop:result[219:221]+=elapsed
        else:
            sent_at=time.monotonic()
            self.sock.sendall(payload)
            result=np.frombuffer(receive(self.sock,size*8),dtype='<f8').copy()
            self._dds_last_reply=result.copy()
            self._dds_last_reply_at=sent_at
        if not np.isfinite(result).all():raise RuntimeError('Nonfinite SONIC motor command')
        if self.teleop:
            self.teleop_status=result[219:225]
            if self.teleop_status[3]:raise TeleopStopped('Remote stop received')
        return result

    def exchange(self,state):
        result=self._exchange_once(state)
        if self.teleop and self.started:
            selected=int(self.teleop_status[2]);now=time.monotonic()
            mode=int(self.teleop_status[5])
            age=float(self.teleop_status[0 if selected else 1])
            if mode==4:
                return self._wait_native_pose_pause(state)
            if selected!=self.input_selected:
                self.input_selected=selected;self.input_since=now
            if age>1. and now-self.input_since>1.:
                if self.tracking_loss=='stop':
                    raise TeleopStopped('Teleoperation tracking stream lost for more than 1 second; simulation stopped')
                result=self._wait_for_tracking(state,age)
        return result

    def _wait_native_pose_pause(self,state):
        """Keep physics on this exact snapshot until native computation resumes."""
        from g1_sim_pause import fresh_resume_command
        gate=getattr(self,'pause_control',None)
        if gate is None:
            raise RuntimeError('Native strict-pause backend is required for Menu pause')
        frozen=np.asarray(state).copy()
        start=time.monotonic()
        event=dict(sim_time_s=float(state[0]),resumed=False,control='native_full_pause',
                   physics_frozen=True,history_frozen=True)
        self.pose_pauses.append(event)
        def exchange_frozen():
            # A UI callback can outlive the queued DDS reply. Drain that reply
            # before judging input freshness; neither exchange advances physics.
            if getattr(self,'_dds_pending',False):
                self._exchange_once(frozen,pace=False)
            return self._exchange_once(frozen,pace=False)
        def pump():
            if self.on_pose_pause:self.on_pose_pause()
            return exchange_frozen()
        class ResumeInterrupted(Exception):
            pass
        def resume_pump(update_view=True):
            command=pump() if update_view else exchange_frozen()
            mode=int(self.teleop_status[5])
            current_selected=int(self.teleop_status[2])
            age=float(self.teleop_status[0 if current_selected else 1])
            if mode<0 and self.tracking_loss=='stop':
                raise TeleopStopped('Menu pause manager heartbeat lost; simulation remains frozen')
            if (mode<0 or mode==4 or current_selected!=selected
                    or age>(.2 if current_selected else .1)):
                raise ResumeInterrupted()
            return command
        try:
            while True:
                event['native_pause_ack']=gate.transition(True,pump)
                print('Menu 暂停：token 编码、策略推理、控制历史与物理仿真均已冻结。',flush=True)
                resume_seen=None
                while True:
                    pump();gate.verify_held()
                    now=time.monotonic();mode=int(self.teleop_status[5])
                    selected=int(self.teleop_status[2]);age=float(self.teleop_status[0 if selected else 1])
                    if mode<0 and self.tracking_loss=='stop':
                        raise TeleopStopped('Menu pause manager heartbeat lost; simulation remains frozen')
                    if mode<0 or mode==4:
                        resume_seen=None
                    else:
                        if resume_seen is None:resume_seen=now
                        if self.tracking_loss=='stop' and now-resume_seen>1. and age>1.:
                            raise TeleopStopped('Teleoperation tracking stream lost after Menu resume; simulation remains frozen')
                        # Require an input received after resume, not a cached pre-pause pose.
                        if age<=(.2 if selected else .1) and now-age>resume_seen:
                            break
                    time.sleep(.002)
                try:
                    event['native_resume_ack']=gate.transition(False,resume_pump)
                    command=fresh_resume_command(event['native_resume_ack'],resume_pump)
                    # UI/capture callbacks may block. Finish them while the first
                    # native action is held, then recheck input before release.
                    if self.on_pose_resume:self.on_pose_resume()
                    command=fresh_resume_command(event['native_resume_ack'],lambda:resume_pump(False))
                except ResumeInterrupted:
                    event['interrupted_resumes']=event.get('interrupted_resumes',0)+1
                    continue
                print('Menu 恢复：已收到新的姿态和原生控制输出，继续物理仿真。',flush=True)
                gate.commit_resume(event['native_resume_ack'])
                break
            event.update(resumed=True,hold_sim_time_s=0.,first_resumed_command_verified=True)
            self.input_selected=selected;self.input_since=time.monotonic()
            return command
        finally:
            event['wait_seconds']=time.monotonic()-start
            if self.wall_anchor is not None:self.wall_anchor+=event['wait_seconds']

    def _wait_for_tracking(self,state,age):
        """Pause a physics substep, keeping DDS, input monitoring and the UI alive.

        No motor command from the wait is applied to MuJoCo. Resume only after
        a fresh selected input and shift the wall clock by the paused duration.
        """
        start=time.monotonic()
        event=dict(sim_time_s=float(state[0]),input_age_s=float(age),resumed=False)
        self.tracking_waits.append(event)
        print('遥操作数据中断：保留仿真窗口，暂停物理推进并等待新数据；恢复后自动继续。',flush=True)
        try:
            while True:
                if self.on_tracking_wait:self.on_tracking_wait()
                time.sleep(.002)
                result=self._exchange_once(state,pace=False)
                selected=int(self.teleop_status[2])
                age=self.teleop_status[0 if selected else 1]
                # Use the same freshness limits as the collector, rather than
                # resuming on a still-old packet just under the 1-second guard.
                if int(self.teleop_status[5])!=4 and age<=(.2 if selected else .1):
                    event['resumed']=True
                    self.input_selected=selected;self.input_since=time.monotonic()
                    break
        finally:
            event['wait_seconds']=time.monotonic()-start
            if self.wall_anchor is not None:self.wall_anchor+=event['wait_seconds']
        if self.on_tracking_resume:self.on_tracking_resume()
        print('遥操作数据已恢复，继续当前场景；采集请重新按左 Grip+A 开始新段。',flush=True)
        return result

    def wait_for(self,text,controller,timeout=60,on_wait=None):
        start=time.monotonic()
        while text not in self.log_text:
            if timeout is not None and time.monotonic()-start>timeout:
                raise TimeoutError(f'SONIC did not report {text!r}; see {self.out}/sonic.log')
            controller.exchange();time.sleep(.005)
            if on_wait:on_wait()

    def activate(self,controller,on_wait=None,timeout=None):
        controller.transport=self
        self.wait_for('Init Done',controller,on_wait=on_wait)
        self.init_done=True
        if self.teleop:
            print('等待遥操作：PICO 按 A+B+X+Y 标定并启动，A+X 进入全身跟随；'
                  '外部发送器请发送 SONIC start 命令。',flush=True)
        else:self.key(']')
        if getattr(self, 'scene_reset_request', None) is not None:
            print('场景重置：右摇杆长按 1 秒（与窗口 R 相同）；重置后重新按四键标定启动。', flush=True)
        self.wait_for('transitioning to CONTROL state',controller,
                      timeout=timeout if self.teleop else 60,on_wait=on_wait)
        self.started=True
        self.wall_anchor=time.monotonic();self.sim_anchor=controller.data.time

    def close(self, *, keep_pico=False):
        """Stop control; optionally retain PICO so a completed clip can be saved."""
        if not keep_pico and self.pico is not None and self.pico.poll() is None:
            os.killpg(self.pico.pid,signal.SIGTERM)
            try:self.pico.wait(timeout=3)
            except subprocess.TimeoutExpired:os.killpg(self.pico.pid,signal.SIGKILL);self.pico.wait()
        for process in (self.policy,self.worker):
            if process is not None and process.poll() is None:
                process.terminate()
                try:process.wait(timeout=3)
                except subprocess.TimeoutExpired:process.kill();process.wait()
        if self.master is not None:
            os.close(self.master);self.master=None
        if hasattr(self,'reader'):self.reader.join(timeout=1)
        if not keep_pico and hasattr(self,'pico_reader'):self.pico_reader.join(timeout=1)
        if self.sock is not None:self.sock.close();self.sock=None
        for name in ('worker_log','policy_log','pico_log','lock'):
            if keep_pico and name in ('pico_log','lock'):continue
            file=getattr(self,name,None)
            if file is not None:file.close()


def initialize_pose(env,backoff):
    """Set initial state once, before SONIC starts; never pin the floating base."""
    import mujoco
    from robosuite.controllers.g1_sonic_controller import DEFAULT_Q,INITIAL_HAND_CLOSURE
    c=env.robots[0].composite_controller;b=c.balance;d=c.data;m=c.model
    yaw=b.state()['rpy'][2]
    d.qpos[b.qadr]=DEFAULT_Q;d.qvel[:]=0;d.ctrl[:]=0;d.qacc_warmstart[:]=0
    # Fold the fingers during the initial whole-body posture transition so the
    # open thumb does not sweep into the hip. Reopen under PD control afterward.
    for side in ('left','right'):
        hand=c.hand_pose(side,1.)*INITIAL_HAND_CLOSURE
        d.qpos[c.qids[side+'_gripper']]=hand;c.targets[side+'_gripper'][:]=hand
    c.initial_hand_hold_until=d.time+1.
    d.qpos[b.free_qadr:b.free_qadr+2]-=backoff*np.array([np.cos(yaw),np.sin(yaw)])
    d.qpos[b.free_qadr+2]=.8
    mujoco.mj_forward(m,d)
    feet=[m.geom(f'robot0_{side}_ankle_roll_link_collision_{i}').id
          for side in ('left','right') for i in range(4)]
    bottom=min(d.geom_xpos[i,2]-m.geom_size[i,0] for i in feet)
    floor_height=env.get_initial_floor_height() if hasattr(env,'get_initial_floor_height') else 0.
    d.qpos[b.free_qadr+2]+=floor_height+.001-bottom
    mujoco.mj_forward(m,d)


def check_state(c):
    state=c.balance.state()
    if not all(np.isfinite(value).all() for value in (c.data.qpos,c.data.qvel,c.data.ctrl)):
        raise RuntimeError('Nonfinite simulation state')
    if state['position'][2]<.35 or np.max(np.abs(state['rpy'][:2]))>.8:
        raise RuntimeError('G1 lost balance; simulation stopped')
    return state


def configure_bottle_camera(camera,env):
    """Frame the selected grasp station while keeping the viewer inside the room."""
    if not getattr(env,'spawn_bottle',None):return
    state=env.robots[0].composite_controller.balance.state()
    yaw=state['rpy'][2]
    camera.lookat[:]=state['position']+np.array([.3*np.cos(yaw),.3*np.sin(yaw),.15])
    camera.distance=1.8;camera.elevation=-35
    # A straight rear view of the far station would sit behind the glass wall.
    camera.azimuth=np.rad2deg(yaw)+(35 if env.spawn_side=='far' else 0)


def record_failure(c,report,output_dir,exc):
    """Keep the triggering state even when the session will be reset."""
    report['error']=str(exc)
    report['failure_state']=c.balance.state()
    report['failure_arms']={side:dict(
        position_deg=np.rad2deg(c.data.qpos[c.qids[side]]),
        velocity_rad_s=c.data.qvel[c.vids[side]].copy(),
        torque_nm=c.data.ctrl[c.aids[side]].copy(),
        constraint_torque_nm=c.data.qfrc_constraint[c.vids[side]].copy(),
        bias_torque_nm=c.data.qfrc_bias[c.vids[side]].copy()) for side in ('left','right')}
    np.savez_compressed(output_dir/'failure_physics.npz',
        qpos=c.data.qpos,qvel=c.data.qvel,ctrl=c.data.ctrl,time=c.data.time,
        qacc=c.data.qacc,qfrc_constraint=c.data.qfrc_constraint,
        last_command=c.last_command if c.last_command is not None else np.empty(0))
    if c.last_command is not None:report['last_motor_targets']=c.last_command[:215].reshape(43,5)[:,0]


def run(env,sonic,args):
    import mujoco
    from g1_dex3_demo import camera_settings,ContactAudit
    c=env.robots[0].composite_controller
    benchmark = measurements = observer = None
    benchmark_store = getattr(args, '_benchmark_store', None)
    if getattr(args, '_benchmark_enabled', False):
        from g1_a05_benchmark import A05Benchmark, A05Observer
        from g1_a05_measurements import A05Measurements
        initial_state = c.balance.state()
        if (getattr(env, 'scene_variant', '') != 'realism_refinement_v2_rigid_20261020'
                or env.task_id != 'A05' or c.model.nu != 43
                or np.linalg.norm(initial_state['position'][:2]-[7.85, 7.9]) > .02
                or abs(np.arctan2(np.sin(initial_state['rpy'][2]-np.pi/2),
                                 np.cos(initial_state['rpy'][2]-np.pi/2))) > np.deg2rad(1)):
            raise ValueError('Standard A05 benchmark requires its original rigid scene/spawn; '
                             'use --no-a05-benchmark for custom practice')
        scene_hash = hashlib.sha256(env.scene_path.read_bytes()).hexdigest()
        if scene_hash != env.scene_provenance['scene_sha256']:
            raise ValueError('A05 scene XML changed since import; standard benchmark requires the verified scene')
        benchmark = A05Benchmark(args._benchmark_config, attempt_id=benchmark_store.allocate(),
                                 run_id=benchmark_store.run_id)
        measurements = A05Measurements(c.model, c.data, c, benchmark.config)
        observer = A05Observer(measurements, benchmark)
        env.benchmark_observer = observer
    viewer=renderer=writer=previews=None
    keys=[];side='right';hands={s:np.zeros(7) for s in ('left','right')}
    if not (args.validate or args.headless):
        import glfw
        from g1_viewer import G1Viewer
        # SONIC paces physics on its own 50 Hz clock; display vsync must not
        # block that same thread waiting for the monitor's refresh.
        viewer=G1Viewer(c.model,c.data,keys.append,vsync=False,
                        tactile=args.tactile_view,tactile_scale=args.tactile_scale,
                        fast_render=getattr(args,'preview_quality','fast')=='fast')
        if benchmark is not None:
            viewer.benchmark_provider = benchmark.public_status
        glfw.set_window_size(viewer.window,960,720)
        glfw.set_window_title(viewer.window,'RoboCasa | GEAR-SONIC | G1 + Dex3-1')
        viewer.help_text=('GEAR-SONIC + G1 + Dex3-1 (THREE fingers / hand)\n'
            'Hold W/S: forward/back  A/D: steer  Q/E: turn  ,/.: strafe\n'
            'Space: stop  R: reset scene  N/P: next/previous motion set  1-8: style\n'
            'N then 1: squat  -/=: height  P then 1: walk\n'
            '9/0: speed  F1/F2: right/left hand  F3/F4: open/close\n'
            'F5: resume external hand commands  Esc: exit\n')
        if sonic.teleop:
            viewer.help_text=('SONIC TELEOP | G1 + Dex3-1 (THREE fingers / hand)\n'
                'PICO A+B+X+Y: start / stop | A+X: full-body follow\n'
                'Left stick click: head + wrist tracking | Triggers: grasp\n'
                'Tap left Menu in POSE: native pose pause | Tap again: resume\n'
                'Left stick: move | Right stick: turn\n'
                'Left Grip+A: record/save clip | Left Grip+B: discard clip\n'
                'R: reset scene, then recalibrate with A+B+X+Y\n'
                'Esc / Space / O: stop simulation and exit\n')
        camera_settings(viewer.cam,env)
        viewer.cam.lookat[2]-=.2
        viewer.cam.distance=2.1
        configure_bottle_camera(viewer.cam,env)
        if hasattr(env,'configure_viewer_camera'):env.configure_viewer_camera(viewer.cam)
        viewer.help_text+='F6: show / hide tactile map (normal force N)\n'
        if getattr(args, 'closeup_view', True):
            viewer.help_text+='F7: close-up  F8: view  F9: lock/follow  F10: recenter\n'
        if args.camera_markers:
            from g1_camera_preview import CameraMarkers
            viewer.scene_overlay=CameraMarkers(c.model,c.data)
            viewer.help_text+='Cameras: HEAD yellow | LEFT cyan | RIGHT magenta (arrows = view direction)\n'
        viewer.status='Loading SONIC; please wait...'
        viewer.sync()
    if args.video:
        import imageio.v2 as imageio
        renderer=mujoco.Renderer(c.model,height=480,width=640)
        camera=mujoco.MjvCamera();camera_settings(camera,env)
        configure_bottle_camera(camera,env)
        if hasattr(env,'configure_viewer_camera'):env.configure_viewer_camera(camera)
        opt=mujoco.MjvOption();opt.geomgroup[0]=0
        writer=imageio.get_writer(args.output_dir/'sonic_demo.mp4',fps=25)
    report={'status':'failed','controller':'GEAR-SONIC TensorRT + DDS',
            'imported_scene':getattr(env,'scene_provenance',None),
            'spawn':dict(side=getattr(env,'spawn_side','block'),
                         bottle=getattr(env,'spawn_bottle',None),
                         moved_chair=getattr(env,'spawn_moved_chair',None),
                         initial_root=c.balance.state()),
            'joint_protection':c.balance.limit_profile,
            'physics_options':dict(solver=mujoco.mjtSolver(c.model.opt.solver).name,
                jacobian=mujoco.mjtJacobian(c.model.opt.jacobian).name,
                iterations=int(c.model.opt.iterations),tolerance=float(c.model.opt.tolerance),
                timestep_s=float(c.model.opt.timestep)),
            'environment':env.__class__.__name__,'phases':{},'max_right_hand_closure_rad':0.}
    last_phase=None;previous_root=c.data.xpos[c.balance.root].copy()
    audit=ContactAudit(env)
    last_render=0.;max_lag=0.
    stage_timing={}
    capture=None;reset_requested=False
    def persist_benchmark():
        if benchmark is not None and benchmark.terminal:
            value = benchmark_store.save(benchmark, provenance={
                'scene': env.scene_provenance, 'simulation_epoch': getattr(capture, 'simulation_epoch', None),
                'teleop_source': args.teleop_source, 'control_output': str(args.output_dir)},
                measurement_timing={'measurements': measurements.timings, 'observer_total': observer.timings,
                                    'capture': capture.diagnostics() if capture else None,
                                    'closeup': (viewer.closeup_window.diagnostics()
                                                if viewer and viewer.closeup_window else None)})
            report['benchmark'] = value
            return value

    def finish_benchmark(status, reason):
        if benchmark is not None:
            benchmark.finish(status, reason)
            return persist_benchmark()

    def wait_after_benchmark_exception():
        nonlocal reset_requested
        if benchmark is not None and benchmark.terminal:
            reset_requested = wait_benchmark_result(viewer, sonic, c, capture, benchmark, keys, previews)
            if reset_requested:
                report.update(status='reset', reason='R: retry after benchmark result')
                if capture:
                    capture.announce('resetting', force=True)

    def show_benchmark_result():
        value = persist_benchmark()
        print(f'A05 benchmark {value["status"]}: {value["reason"]}; '
              f'score={value["score"]}; result={value["result_path"]}', flush=True)
        if wait_benchmark_result(viewer, sonic, c, capture, benchmark, keys, previews):
            raise SceneReset()
        raise BenchmarkFinished()

    def timed_stage(name,start):
        elapsed=time.monotonic()-start
        stats=stage_timing.setdefault(name,dict(count=0,total_s=0.,max_s=0.))
        stats['count']+=1;stats['total_s']+=elapsed;stats['max_s']=max(stats['max_s'],elapsed)
    def waiting_view(tracking=False,pose_pause=False):
        nonlocal last_render
        if benchmark is not None:
            if pose_pause:
                benchmark.pause('menu')
            elif tracking:
                finish_benchmark('ABORTED_SYSTEM', 'tracking_lost')
                if benchmark.terminal:
                    # Leave SONIC's input wait immediately so the terminal
                    # result loop owns the frozen scene, including R retry.
                    raise TeleopStopped('Tracking lost during benchmark')
        if capture:capture.announce('pose_paused' if pose_pause else 'tracking_wait' if tracking else 'waiting')
        if viewer:
            if not viewer.is_running() or any(k in (glfw.KEY_ESCAPE,glfw.KEY_SPACE,glfw.KEY_O) for k in keys):
                raise TeleopStopped('Simulation closed while waiting for input')
            if glfw.KEY_R in keys:raise SceneReset()
            keys.clear()
            viewer.status=('MENU: SONIC + physics paused | tap again to resume | R: reset | Esc: exit'
                           if pose_pause else 'Tracking lost: scene paused; waiting to reconnect | R: reset | Esc: exit'
                           if tracking else 'Waiting for PICO body tracking / A+B+X+Y to start'
                           if args.teleop_source=='pico' else
                           'Waiting for external SONIC start command' if sonic.teleop else
                           'Loading SONIC; please wait...')
            now=time.monotonic();draw=now-last_render>=.05
            if previews:
                previews.status='MENU PAUSED' if pose_pause else 'TRACKING PAUSED' if tracking else 'WAITING FOR START'
            viewer.sync(render=draw)
            viewer.sync_closeup(busy=draw)
            if draw:last_render=now
    sonic.on_tracking_wait=lambda:waiting_view(tracking=True)
    def resume_benchmark():
        if benchmark is not None:
            benchmark.resume()
        if capture:
            capture.announce('failed' if benchmark is not None and benchmark.terminal else 'running', force=True)
    sonic.on_tracking_resume=resume_benchmark
    sonic.on_pose_pause=lambda:waiting_view(pose_pause=True)
    sonic.on_pose_resume=resume_benchmark
    try:
        if args.publish_data:
            from g1_capture_stream import CaptureStream
            capture=CaptureStream(c.model,c.data,args.sonic_root,args.output_dir,
                tactile_port=args.tactile_port,camera_port=args.capture_camera_port,
                camera=args.capture_camera,camera_fps=args.capture_camera_fps,
                wrist_cameras=args.capture_wrist_cameras,teleop_required=sonic.teleop)
            if benchmark is not None:
                capture.benchmark_provider = benchmark.public_status
        if viewer and (args.camera_preview or benchmark is not None):
            from g1_camera_preview import CameraPreviewPanel
            previews=CameraPreviewPanel(viewer,capture,show_cameras=args.camera_preview)
        if viewer and getattr(args, 'closeup_view', True):
            from g1_closeup_view import task_target_body
            try:
                viewer.attach_closeup(task_target_body(c.model, env),
                                      max_fps=getattr(args, 'closeup_fps', 10.))
            except Exception as exc:
                report['closeup_error'] = str(exc)
                print(f'Close-up unavailable; continuing teleoperation: {exc}', flush=True)
        # Creating an OpenGL context can take seconds. Start DDS feedback and
        # policy execution only after display/video initialization is finished.
        sonic.activate(c,on_wait=waiting_view,timeout=args.wait_timeout)
        if benchmark is not None:
            started = time.monotonic()
            benchmark.start(measurements.initial())
            benchmark_store.started(benchmark, env.scene_provenance)
            # Startup result initialization is outside simulated task time.
            if sonic.wall_anchor is not None:
                sonic.wall_anchor += time.monotonic()-started
        if capture:capture.announce('running',force=True)
        print('SONIC active: native RoboCasa physics + G1 + Dex3-1.',flush=True)
        with audit:
            steps=int((args.duration or (35 if args.validate else 86400))*50)
            for step in range(steps):
                t=step/50
                # The planner needs actual policy history; enabling it before
                # CONTROL makes the upstream keyboard handler time out.
                if step==25 and not sonic.teleop:sonic.key('\n')
                if step==200 and not sonic.teleop and ('Planner enabled' not in sonic.log_text or
                                  'Planner initialization timeout' in sonic.log_text):
                    raise RuntimeError('SONIC planner failed to start; see sonic.log')
                phase='interactive'
                if args.validate:
                    # Stay in the kitchen aisle: short backward walk, then crouch.
                    phase='stand' if t<5 else 'walk_back' if t<9 else 'stop' if t<12 else 'squat' if t<23 else 'stand_up' if t<30 else 'hand'
                    if phase!=last_phase:
                        if last_phase:report['phases'][last_phase]=check_state(c)
                        print('SONIC phase:',phase,flush=True)
                        if phase=='walk_back':sonic.key('1')
                        elif phase=='stop':sonic.key('r')
                        elif phase=='squat':sonic.key('n')
                        elif phase=='stand_up':sonic.key('p')
                        elif phase=='hand':
                            c.manual_hands.add('right');hands['right']=c.hand_pose('right',1)
                    if phase=='walk_back' and step%5==0:sonic.key('s')
                    if phase=='squat':
                        if step==13*50:sonic.key('1')
                        # Upstream changes height by 0.1 m per key press.
                        if step in (14*50,15*50):sonic.key('-')
                    if step==24*50:sonic.key('1')
                    if step==33*50:hands['right']=np.zeros(7)
                elif viewer:
                    if not viewer.is_running():break
                    if any(k in (glfw.KEY_ESCAPE,) for k in keys):break
                    if glfw.KEY_R in keys:raise SceneReset()
                    if sonic.teleop:
                        if any(k in (glfw.KEY_SPACE,glfw.KEY_O) for k in keys):
                            raise TeleopStopped('Local stop requested')
                        keys.clear()
                    for key in keys:
                        if key==glfw.KEY_ESCAPE:break
                        if key in (glfw.KEY_F1,glfw.KEY_F2):side='right' if key==glfw.KEY_F1 else 'left'
                        elif key in (glfw.KEY_F3,glfw.KEY_F4):
                            c.manual_hands.add(side);hands[side]=c.hand_pose(side,float(key==glfw.KEY_F4))
                        elif key==glfw.KEY_F5:c.manual_hands.discard(side)
                        elif key==glfw.KEY_SPACE:sonic.key('r')
                        elif key==glfw.KEY_ENTER:sonic.key('\n')
                        elif 32<=key<=126 and chr(key).lower() not in 'wasd,.o':sonic.key(chr(key).lower())
                    keys.clear()
                    if step%5==0 and not sonic.teleop:
                        for ch in 'wasd,.':
                            if glfw.get_key(viewer.window,ord(ch.upper()))==glfw.PRESS:sonic.key(ch)
                last_phase=phase;audit.phase=phase
                action=c.create_action(right_hand=hands['right'],left_hand=hands['left'])
                started=time.monotonic()
                env.step(action);audit.sample()
                if benchmark is not None and benchmark.terminal:
                    show_benchmark_result()
                state=check_state(c)
                timed_stage('physics_with_sonic_pacing',started)
                camera_recovered=False
                if capture:
                    started=time.monotonic()
                    lag=started-(sonic.wall_anchor+c.data.time-sonic.sim_anchor)
                    # Contact work can keep lag above 20 ms indefinitely.
                    # Give new camera images a bounded recovery cadence;
                    # tactile still samples every step, JPEG stays off-thread.
                    camera_drawn=capture.sample(allow_camera=should_capture_live(
                        c.data.time,capture.last_image,lag))
                    camera_recovered=bool(camera_drawn and lag>=.020)
                    if camera_recovered:capture.camera_recovery_frames+=1
                    timed_stage('capture',started)
                    lag=time.monotonic()-(sonic.wall_anchor+c.data.time-sonic.sim_anchor)
                    max_lag=max(max_lag,lag)
                    if lag>.25:
                        raise RuntimeError('Simulation fell over 250 ms behind SONIC; see stage_timing in report.json')
                if phase=='hand':
                    closure=float(np.linalg.norm(c.data.qpos[c.qids['right_gripper']]))
                    report['max_right_hand_closure_rad']=max(report['max_right_hand_closure_rad'],closure)
                root=state['position']
                if viewer:
                    viewer.cam.lookat[:]+=root-previous_root
                    viewer.status=f'Body: SONIC | Hand: {side.upper()} | pelvis {root[2]:.3f} m'
                    if sonic.teleop:
                        modes={0:'OFF',1:'POSE',2:'PLANNER',3:'FROZEN ARMS',4:'POSE PAUSE',5:'VR HEAD + WRISTS'}
                        status=sonic.teleop_status
                        mode=modes.get(int(status[5]),'EXTERNAL')
                        viewer.status=f'SONIC TELEOP: {mode} | pelvis {root[2]:.3f} m | packets {int(status[4])}'
                    now=time.monotonic()
                    lag=now-(sonic.wall_anchor+c.data.time-sonic.sim_anchor)
                    max_lag=max(max_lag,lag)
                    # Share the rendering budget: on a camera recovery step
                    # only poll the viewer. Its next draw uses the fresh RGB.
                    # Never change SONIC's independent 50 Hz clock.
                    draw=not camera_recovered and should_render_live(now,last_render,lag)
                    started=time.monotonic()
                    closeup_drawn=False
                    if draw:
                        # Under sustained camera recovery there are no idle
                        # slots. At most once per 250 ms, exchange a recent
                        # main-view frame for a due close-up. Never skip main
                        # unless close-up actually drew, and retain last_render.
                        closeup_drawn=viewer.sync_closeup(lag=lag,live=True,
                                                         borrow_main_age=now-last_render)
                        if closeup_drawn:timed_stage('closeup_draw',started)
                        now=time.monotonic()
                        lag=now-(sonic.wall_anchor+c.data.time-sonic.sim_anchor)
                        draw=not closeup_drawn and should_render_live(now,last_render,lag)
                    started=time.monotonic()
                    if previews:previews.status='LIVE'
                    viewer.sync(render=draw)
                    timed_stage('viewer_draw' if draw else 'viewer_poll',started)
                    if draw:last_render=now
                    lag=time.monotonic()-(sonic.wall_anchor+c.data.time-sonic.sim_anchor)
                    started=time.monotonic()
                    if not closeup_drawn:
                        closeup_drawn=viewer.sync_closeup(lag=lag,busy=draw or camera_recovered,live=True)
                        if closeup_drawn:timed_stage('closeup_draw',started)
                    lag=time.monotonic()-(sonic.wall_anchor+c.data.time-sonic.sim_anchor)
                    max_lag=max(max_lag,lag)
                    if lag>.25:raise RuntimeError('Simulation cannot keep pace with SONIC; reduce rendering load')
                if writer and step%2==0:
                    camera.lookat[:]=root+[0,0,.15]
                    renderer.update_scene(c.data,camera=camera,scene_option=opt)
                    writer.append_data(renderer.render())
                previous_root=root.copy()
            if benchmark is not None and not benchmark.terminal:
                finish_benchmark('FAILED', 'user_stop')
            report['phases'][last_phase]=check_state(c)
        report.update(physics_time=float(c.data.time),body_target_clips=c.body_target_clips,
                      arm_target_clips=c.arm_target_clips,
                      max_gui_physics_lag_s=max_lag,
                      dds_messages=int(c.last_command[218]),max_penetration=audit.worst,
                      arm_motion=audit.arm_motion,warnings=c.data.warning.number.copy())
        if args.validate:
            phases=report['phases']
            distance=np.linalg.norm(phases['walk_back']['position'][:2]-phases['stand']['position'][:2])
            drop=phases['stand']['position'][2]-phases['squat']['position'][2]
            report.update(walk_distance_m=float(distance),squat_drop_m=float(drop))
            assert distance>.15,'SONIC did not walk'
            assert drop>.10,'SONIC did not crouch'
            assert phases['stand_up']['position'][2]>.65,'SONIC did not stand back up'
            assert report['max_right_hand_closure_rad']>1.,'Dex3 fingers did not close'
            assert np.linalg.norm(c.data.qpos[c.qids['right_gripper']])<.4,'Dex3 fingers did not reopen'
            for stats in audit.arm_motion.values():
                assert stats['hardware_violation_rad']<np.deg2rad(.5),'Arm hardware limit exceeded'
            assert audit.worst.get('self_contact',{}).get('depth_m',0)<.0015,'Excessive self penetration'
            assert not np.any(c.data.warning.number),'MuJoCo numerical warning'
        report['status']=('passed' if benchmark is None or benchmark.status == 'SUCCEEDED' else 'failed')
    except BenchmarkFinished:
        report['status'] = 'passed' if benchmark.status == 'SUCCEEDED' else 'failed'
    except SceneReset:
        finish_benchmark('FAILED', 'manual_reset')
        reset_requested=True
        report.update(status='reset',reset_trigger='keyboard',reason='R: scene reset requested')
        if capture:capture.announce('resetting',force=True)
        restart=('随后重新按 A+B+X+Y 标定启动。' if args.teleop_source=='pico' else
                 '随后请由外部发送器重新发送 SONIC start 命令。' if sonic.teleop else
                 '随后重新初始化 SONIC 并恢复键盘控制。')
        print('场景重置：正在结束当前控制会话，恢复初始场景；'+restart,flush=True)
    except TeleopStopped as exc:
        reason = str(exc)
        user_stop = reason in ('Remote stop received', 'Local stop requested') or reason.startswith('Simulation closed')
        finish_benchmark('FAILED' if user_stop else 'ABORTED_SYSTEM',
                         'user_stop' if user_stop else 'tracking_or_transport_lost')
        report.update(status='stopped',reason=str(exc))
        print('SONIC teleop stopped:',exc,flush=True)
        if not user_stop:
            wait_after_benchmark_exception()
    except BaseException as exc:
        fallen = 'G1 lost balance' in str(exc)
        finish_benchmark('FAILED' if fallen else 'ABORTED_SYSTEM', 'robot_fall' if fallen else type(exc).__name__)
        record_failure(c,report,args.output_dir,exc)
        if benchmark is None:
            raise
        print(f'A05 benchmark stopped: {exc}; result retained.', flush=True)
        wait_after_benchmark_exception()
    finally:
        if benchmark is not None:
            if benchmark.status in ('RUNNING', 'PAUSED'):
                finish_benchmark('ABORTED_SYSTEM', 'unexpected_session_end')
            persist_benchmark()
            env.benchmark_observer = None
        if previews:
            report['camera_preview']={'source':previews.source,'draws':previews.draws,
                                      'display_max_fps':25,'layout':'single_window',
                                      'main_render_quality':getattr(args,'preview_quality','fast')}
            report['wrist_preview']=report['camera_preview']  # Older report readers.
            previews.close()
        if viewer and viewer.closeup_window is not None:
            report['closeup'] = viewer.closeup_window.diagnostics()
        if capture:
            # A tracking stop also ends capture, even though it does not reset
            # the scene. The collector's freshness gate covers a lost PUB event.
            if capture.simulation_state!='resetting':
                try:
                    capture.announce('failed' if report['status']=='failed' else 'stopped',force=True)
                except Exception as exc:
                    report['capture_end_notification_error']=str(exc)
            report['simulation_epoch']=capture.simulation_epoch
            report['capture_queue_drops']=capture.dropped
            report['capture_camera_frames']=capture.camera_frames
            report['capture_camera_frames_by_view']={k:capture.camera_frames for k in capture.camera_metadata}
            report['capture_camera_budget_skips']=capture.camera_budget_skips
            report['capture_camera_recovery_frames']=capture.camera_recovery_frames
            report['capture_camera_max_interval_sim_s']=capture.camera_max_interval_sim_s
            capture.close()
        report['stage_timing']={k:{**v,'mean_s':v['total_s']/v['count']} for k,v in stage_timing.items()}
        report.update(physics_time=float(c.data.time),warnings=c.data.warning.number.copy(),
                      body_target_clips=c.body_target_clips,arm_target_clips=c.arm_target_clips,
                      arm_limit_brakes=c.arm_limit_brakes,
                      wrist_recovery_events=c.wrist_recovery_events,
                      active_wrist_recoveries=c.wrist_recovery_started,
                      max_gui_physics_lag_s=max_lag)
        if c.last_command is not None:report['dds_messages']=int(c.last_command[218])
        report['teleop_source']=args.teleop_source
        report['tracking_loss_policy']=sonic.tracking_loss
        report['tracking_waits']=sonic.tracking_waits
        report['pose_pauses']=sonic.pose_pauses
        if sonic.teleop_status is not None:report['teleop_status']=sonic.teleop_status
        report['max_penetration']=audit.worst
        report['arm_motion']=audit.arm_motion
        (args.output_dir/'report.json').write_text(json.dumps(report,indent=2,default=lambda v:v.tolist()))
        if writer:writer.close()
        if renderer:renderer.close()
        if viewer:viewer.close()
    if args.validate:print('SONIC validation passed:',args.output_dir/'report.json',flush=True)
    return reset_requested


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sonic-root',type=Path,default=Path(os.environ.get('SONIC_ROOT',DEFAULT_ROOT)))
    parser.add_argument('--env',default='G1Dex3PickPlace')
    parser.add_argument('--layout',type=int,default=1,
                        help='RoboCasa layout; T001: 100/101; reference apartment: 102')
    parser.add_argument('--style',type=int,default=None,
                        help='T001: 100/101/102; apartment: 103; defaults selected by layout')
    parser.add_argument('--apartment-task',choices=['A02','A03','A05'],
                        help='Rigid apartment task spawn/instruction (default A05); A01/A04 removed with cloth/towel')
    parser.add_argument('--apartment-cloth-physics',choices=['task','full'],
                        help='Layout 102: task (default) filters fixed/fixed contacts; rigid package has no cloth in either mode')
    parser.add_argument('--a05-benchmark', action=argparse.BooleanOptionalAction, default=None,
                        help='Online A05 evaluation (automatically enabled for layout102/style103/A05); disable for free practice')
    parser.add_argument('--benchmark-config', type=Path, default=HERE/'configs/a05_benchmark_v1.json',
                        help='Versioned A05 completion/quality thresholds')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--input-type',choices=['keyboard','manager','zmq','zmq_manager'],default='keyboard')
    parser.add_argument('--teleop-source',choices=['pico','external'],
                        help='Use SONIC live teleoperation; pico starts the installed XRoboToolkit manager')
    parser.add_argument('--zmq-host',default='127.0.0.1')
    parser.add_argument('--zmq-port',type=int,default=15556)
    parser.add_argument('--feedback-port',type=int,default=15557)
    parser.add_argument('--pose-trace',action='store_true',help='Log local PICO SDK/pose/send timing for diagnosis')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--tactile-view',action=argparse.BooleanOptionalAction,default=True,
                        help='Show 33 tactile points per hand and live normal-force maps; F6 toggles')
    parser.add_argument('--tactile-scale',type=float,default=5.,help='Red color saturation in N (recorded values are not clipped)')
    parser.add_argument('--camera-preview','--wrist-preview',dest='camera_preview',
                        action=argparse.BooleanOptionalAction,default=True,
                        help='Embed head and both wrist views in the simulation window (GUI only)')
    parser.add_argument('--preview-quality',choices=['fast','full'],default='fast',
                        help='Main window quality: fast disables shadows/reflections; recorded camera images are unchanged')
    parser.add_argument('--closeup-view',action=argparse.BooleanOptionalAction,default=True,
                        help='Separate low-load interaction close-up (GUI only); F7 toggles')
    parser.add_argument('--closeup-fps',type=float,default=10.,
                        help='Close-up maximum FPS, 1 to 15 (default 10); backs off under load')
    parser.add_argument('--camera-markers',action=argparse.BooleanOptionalAction,default=True,
                        help='Mark the head and wrist camera poses in the main viewer only')
    parser.add_argument('--wait-timeout',type=float,help='Optional timeout waiting for remote start')
    parser.add_argument('--tracking-loss',choices=['wait','stop'],default='stop',
                        help='Default: stop after tracking is lost for 1 second; wait keeps the scene paused until recovery')
    parser.add_argument('--spawn-side',choices=['auto','block','near','far'],default='auto',
                        help='One G1: near/far long edge for bottles in layout 0; auto uses near in layout 0, otherwise block')
    parser.add_argument('--spawn-backoff',type=float,default=None,
                        help='Extra distance away from the table in meters (default: 0 for bottle stations, 0.3 otherwise)')
    parser.add_argument('--validate',action='store_true');parser.add_argument('--video',action='store_true')
    parser.add_argument('--duration',type=float)
    parser.add_argument('--publish-data',action='store_true',help='Publish tactile and camera streams for the LeRobot exporter')
    parser.add_argument('--tactile-port',type=int,default=15558)
    parser.add_argument('--capture-camera-port',type=int,default=15555)
    parser.add_argument('--capture-camera',default='robot0_head',help='Primary ego_view camera (head by default)')
    parser.add_argument('--capture-wrist-cameras',action=argparse.BooleanOptionalAction,default=True,
                        help='Publish both wrists alongside the primary camera')
    parser.add_argument('--capture-camera-fps',type=int,default=50,help='Per-camera target FPS (default: 50); 0 disables images; tactile remains 50 Hz')
    parser.add_argument('--output-dir',type=Path,default=HERE/'g1-sonic-test')
    args=parser.parse_args(argv)
    if not np.isfinite(args.closeup_fps) or not 1 <= args.closeup_fps <= 15:
        parser.error('--closeup-fps must be between 1 and 15')
    imported_t001 = args.layout in (100,101)
    imported_apartment = args.layout == 102
    if args.style is None:args.style = 103 if imported_apartment else (100 if imported_t001 else 1)
    if imported_t001:
        if args.env == 'G1Dex3PickPlace':args.env = 'G1T001Scene'
        if args.env != 'G1T001Scene' or args.style not in (100,101,102):
            parser.error('T001 layouts 100/101 require G1T001Scene and --style 100, 101 or 102')
        if args.spawn_side != 'auto':
            parser.error('T001 uses its source scene spawn; omit --spawn-side (near/far/block belong to G1Dex3PickPlace)')
    elif imported_apartment:
        if args.env == 'G1Dex3PickPlace':args.env = 'G1ReferenceApartmentScene'
        if args.env != 'G1ReferenceApartmentScene' or args.style != 103:
            parser.error('Apartment layout 102 requires G1ReferenceApartmentScene and --style 103')
        if args.spawn_side != 'auto':
            parser.error('Apartment uses its task spawn; omit --spawn-side and use --apartment-task A02, A03 or A05')
        if args.apartment_task is None:args.apartment_task = 'A05'
        if args.apartment_cloth_physics is None:args.apartment_cloth_physics = 'task'
    elif args.env == 'G1T001Scene' or args.style in (100,101,102):
        parser.error('T001 environment/styles require --layout 100 or 101')
    elif args.env == 'G1ReferenceApartmentScene' or args.style == 103:
        parser.error('Apartment environment/style requires --layout 102')
    if args.apartment_task is not None and not imported_apartment:
        parser.error('--apartment-task requires --layout 102')
    if args.apartment_cloth_physics is not None and not imported_apartment:
        parser.error('--apartment-cloth-physics requires --layout 102')
    benchmark_scene = imported_apartment and args.style == 103 and args.apartment_task == 'A05'
    if args.a05_benchmark and not benchmark_scene:
        parser.error('--a05-benchmark requires --layout 102 --style 103 --apartment-task A05')
    args._benchmark_enabled = benchmark_scene if args.a05_benchmark is None else args.a05_benchmark
    args._benchmark_store = None
    if args._benchmark_enabled:
        from g1_a05_benchmark import load_config
        args._benchmark_config = load_config(args.benchmark_config)
    if args.spawn_side in ('near','far') and (args.layout != 0 or args.env != 'G1Dex3PickPlace'):
        parser.error('--spawn-side near/far requires --env G1Dex3PickPlace --layout 0')
    bottle_spawn = args.env == 'G1Dex3PickPlace' and args.layout == 0 and args.spawn_side != 'block'
    if args.spawn_backoff is None:args.spawn_backoff = 0. if (bottle_spawn or imported_t001 or imported_apartment) else .3
    if not np.isfinite(args.spawn_backoff) or args.spawn_backoff < 0:
        parser.error('--spawn-backoff must be finite and nonnegative')
    if not np.isfinite(args.tactile_scale) or args.tactile_scale <= 0:
        parser.error('--tactile-scale must be finite and positive')
    if not 0<=args.capture_camera_fps<=50:parser.error('--capture-camera-fps must be in [0,50]')
    if args.teleop_source:args.input_type='zmq_manager'
    elif args.input_type=='zmq_manager':args.teleop_source='external'
    if args.teleop_source and args.validate:parser.error('--validate exercises keyboard mode; use the teleop protocol test for VR')
    if args.teleop_source=='pico' and args.zmq_host not in ('127.0.0.1','localhost'):
        parser.error('The local PICO streamer needs --zmq-host 127.0.0.1; use --teleop-source external for a remote sender')
    if args.validate and args.duration is not None and args.duration<35:
        parser.error('--validate needs at least 35 seconds to complete all phases')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    deploy=args.sonic_root/'gear_sonic_deploy'
    source_files=['target/release/g1_deploy_onnx_ref','policy/release/model_encoder.onnx',
                  'policy/release/model_decoder.onnx','policy/release/observation_config.yaml',
                  'planner/target_vel/V2/planner_sonic.onnx','g1/g1_29dof_with_hand.xml']
    provenance={'sonic_root':str(args.sonic_root),'upstream':'https://github.com/NVlabs/GR00T-WholeBodyControl',
                'revision':subprocess.check_output(['git','-C',str(args.sonic_root),'rev-parse','HEAD'],text=True).strip(),
                'local_changes':subprocess.check_output(['git','-C',str(args.sonic_root),'status','--short'],text=True),
                'files':{p:hashlib.sha256((deploy/p).read_bytes()).hexdigest() for p in source_files},
                'dds_interface':'lo','body_motor_order':'Unitree: left leg, right leg, waist, left arm, right arm',
                'hand_motor_order':'thumb 0/1/2, index 0/1, middle 0/1',
                'body_dynamics':'SONIC deployment: damping=.05, armature=.01, frictionloss=.2 (wrists=.1)',
                'arm_command_filter':'SONIC native PD + feedforward; targets passed through; native model joint constraints and motor effort limits',
                'wrist_workspace_recovery':'Disabled: no demonstration workspace or 150 ms wrist recovery timer',
                'arm_limit_response':'Native MuJoCo joint constraints; no local angle-triggered scene reset; R remains available',
                'hand_control':'rate 1.5 rad/s, kp=6, kd=.15, maximum torque=.6 Nm',
                'initial_hand_pose':'thumbs fully tucked, other fingers 50 percent closed for the first simulated second, then opens through PD',
                'control_frequency_hz':50,
                'environment':args.env,'layout':args.layout,'style':args.style,'seed':args.seed,
                'apartment_task':args.apartment_task,
                'apartment_cloth_physics':args.apartment_cloth_physics,
                'spawn_side':args.spawn_side,'spawn_backoff_m':args.spawn_backoff,
                'input_type':args.input_type,'teleop_source':args.teleop_source,
                'tracking_loss_policy':args.tracking_loss,
                'pose_trace':args.pose_trace,
                'teleop_endpoint':f'tcp://{args.zmq_host}:{args.zmq_port}',
                'feedback_port':args.feedback_port,
                'capture':{'enabled':args.publish_data,'tactile_port':args.tactile_port,
                           'camera_port':args.capture_camera_port,'camera':args.capture_camera,
                           'camera_fps':args.capture_camera_fps,'tactile_hz':50,
                           'wrist_cameras':args.capture_wrist_cameras,
                           'views':{'ego_view':args.capture_camera,**(
                               {'left_wrist':'robot0_left_eye_in_hand','right_wrist':'robot0_eye_in_hand'}
                               if args.capture_wrist_cameras else {})}}}
    os.environ['MUJOCO_GL']='egl' if (args.validate or args.headless) else 'glfw'
    if args.validate or args.headless:os.environ['PYOPENGL_PLATFORM']='egl'
    else:os.environ.pop('PYOPENGL_PLATFORM',None)
    import robosuite
    import robocasa
    original_output=args.output_dir
    reset_index=0
    while True:
        args.output_dir.mkdir(parents=True,exist_ok=True)
        (args.output_dir/'provenance.json').write_text(json.dumps(
            {**provenance,'scene_reset_index':reset_index},indent=2))
        # Rebuild from the same seed: restore objects, fixtures, robot, task
        # state, sensor clocks and the SONIC/PICO history as one session.
        env=robosuite.make(args.env,robots='G1Dex3',layout_ids=args.layout,style_ids=args.style,seed=args.seed,
            **({'spawn_side':args.spawn_side} if args.env == 'G1Dex3PickPlace' else {}),
            **({'task_id':args.apartment_task,'cloth_physics':args.apartment_cloth_physics}
               if imported_apartment else {}),
            controller_configs={'type':'G1_SONIC_DEX3','body_parts':{},'sonic_root':str(args.sonic_root)},control_freq=50,
            horizon=10000000,has_renderer=False,has_offscreen_renderer=False,
            use_camera_obs=False,initialization_noise=None)
        sonic=None
        try:
            env.reset();env.hard_reset=False
            initialize_pose(env,args.spawn_backoff)
            if args._benchmark_enabled and args._benchmark_store is None:
                from g1_benchmark_results import BenchmarkResults
                args._benchmark_store = BenchmarkResults(original_output, args._benchmark_config,
                    {**provenance, 'imported_scene': env.scene_provenance})
                print('A05 benchmark: 5 x 20 points, 50/25/25 weights; '
                      '180 simulated seconds; quality thresholds are candidates.\n'
                      f'Results: {args._benchmark_store.root}', flush=True)
            if hasattr(env,'scene_provenance'):
                (args.output_dir/'provenance.json').write_text(json.dumps(
                    {**provenance,'scene_reset_index':reset_index,'imported_scene':env.scene_provenance},indent=2))
                print(f'Imported scene: {env.scene_metadata["scene_id"]}; '
                      f'layout {args.layout}, style {args.style}; R restores the scene.',flush=True)
            if imported_apartment:
                cloth = env.cloth_physics_profile
                print(f'Apartment cloth physics: {cloth["requested_profile"]}; '
                      f'dynamic: {", ".join(cloth["active_cloth"]) or "none"}; '
                      f'fixed: {", ".join(cloth["fixed_cloth"]) or "none"}.',flush=True)
                if cloth['fixed_cloth']:
                    print('Fixed cloth keeps its source shape, texture and collision surface, '
                          'but cannot be moved in this profile.',flush=True)
                if cloth['active_cloth']:
                    print('WARNING: full-density dynamic cloth is retained; '
                          '50 Hz real-time SONIC is not guaranteed for this cloth profile.',flush=True)
            if getattr(env,'spawn_bottle',None):
                print(f'G1 bottle station: {env.spawn_side}; facing {env.spawn_bottle}; '
                      f'chair moved aside: {env.spawn_moved_chair}; R restores this station.',flush=True)
            print('G1 joint protection: SONIC native joint ranges and motor effort limits; R resets the scene.',flush=True)
            print('Starting local SONIC on loopback; model loading / initialization...',flush=True)
            sonic=SonicProcess(args.sonic_root,args.output_dir,args.input_type,
                               teleop=bool(args.teleop_source),zmq_host=args.zmq_host,
                               zmq_port=args.zmq_port,feedback_port=args.feedback_port,
                               pico=args.teleop_source=='pico',tracking_loss=args.tracking_loss,
                               pose_trace=args.pose_trace)
            requested=run(env,sonic,args)
        finally:
            if sonic:sonic.close()
            env.close()
        if not requested:break
        # Preserve reports/videos across manual resets and launches.
        while True:
            reset_index+=1
            candidate=original_output/'resets'/f'{reset_index:03d}'
            try:candidate.mkdir(parents=True,exist_ok=False)
            except FileExistsError:continue
            args.output_dir=candidate
            break


if __name__=='__main__':main()
