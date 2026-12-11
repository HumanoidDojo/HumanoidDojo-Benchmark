"""Industry-style persistent trials using official GR00T, SONIC and Wuji20."""
import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid
from types import SimpleNamespace
import numpy as np
from common import TELEOP
os.environ['HUMANOIDBENCH_ROOT'] = str(TELEOP / 'runtime/humanoidbench')
sys.path[:0] = [str(TELEOP / 'wuji_runtime/robocasa-tools'), os.environ['HUMANOIDBENCH_ROOT']]
import zmq
from g1_inspire.fullbody_teleop import Session
import g1_inspire.fullbody_teleop as scene_setup
from g1_sonic_demo import SonicProcess, SceneReset, TeleopStopped
from trial_control import TrialControl, write_json


def atomic_npz(path, **fields):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **fields)
    tmp.replace(path)


def wait_controller(sonic, adapter, predicate, pump, *, timeout=None):
    """Keep DDS fresh while physics is frozen, independent of UI/camera startup."""
    stop = threading.Event()
    errors = []

    def exchange():
        try:
            while not stop.is_set():
                adapter.exchange()
                stop.wait(.005)
        except Exception as exc:
            errors.append(exc)
            stop.set()

    thread = threading.Thread(target=exchange, name='s02-startup-dds')
    thread.start()
    started = time.monotonic()
    try:
        while not predicate() and not stop.is_set():
            if timeout is not None and time.monotonic() - started > timeout:
                raise TimeoutError(f'Controller/policy startup exceeded {timeout}s; see {sonic.out}')
            pump()
            stop.wait(.005)
    finally:
        stop.set()
        thread.join()
    if errors:
        raise errors[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--headless', action='store_true')
    p.add_argument('--duration', type=float, default=180.)
    p.add_argument('--trials', type=int, default=10)
    p.add_argument('--auto-start', action='store_true')
    p.add_argument('--no-open-dashboard', action='store_true')
    p.add_argument('--replan-frames', type=int, default=24)
    p.add_argument('--pose-port', type=int, default=17556)
    p.add_argument('--prepare-only', action='store_true')
    a = p.parse_args()
    if not 1 <= a.replan_frames <= 32 or a.trials < 1 or a.duration <= 0:
        p.error('replan-frames must be 1..32; trials/duration must be positive')
    os.environ['GROOT_RUN_DIR'] = str(a.run)
    sonic_root = Path(os.environ['SONIC_ROOT'])
    sys.path.insert(0, str(sonic_root))
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message, build_command_message
    s = Session(SimpleNamespace(output=a.run / 'scene', update_latest=False, headless=True,
        policy_smoke=True, scene='tabletop_grill', task='S02', hand_model='wuji', sonic_root=sonic_root))
    viewer = ctx = pub = panel = progress = None
    control = TrialControl(a.run, a.trials)
    frame = 0
    request_id = 0  # Monotonic across resets; paired with a fresh UUID epoch.
    preview_id = 0
    last_preview = 0.
    log = (a.run / 'execution.jsonl').open('w', buffering=1)
    try:
        scene_setup.HELP = 'Deployment: S starts GR00T when ready | R resets scene + SONIC | Esc exits'
        s.setup()
        m, d = s.env.model, s.env.data
        if m.nu != 69 or len(s.adapter.hand_ids) != 40:
            raise ValueError('Not Wuji20 assembly')
        write_json(a.run / 'scene_ready.json', dict(model=str(s.model_path), nq=m.nq, nv=m.nv))

        def snapshot():
            gravity = d.xmat[s.adapter.pelvis].reshape(3, 3).T @ np.array([0., 0., -1.])
            state = np.r_[d.qpos[s.adapter.qa], d.qpos[s.adapter.hand_qa], gravity].astype(np.float32)
            return dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), state=state, frame=frame,
                        sim_time=float(d.time), epoch=control.epoch, unix_s=time.time())

        if a.prepare_only:
            control.epoch = 'prepare'
            atomic_npz(a.run / 'render_request.npz', request_id=0, **snapshot())
            return
        from g1_scoring_panel import ScoringPanel
        from deployment_panel import DeploymentProgress
        panel = ScoringPanel(a.run, open_browser=not (a.headless or a.no_open_dashboard))
        write_json(a.run / 'dashboard.json', dict(url=panel.url))
        if not a.headless:
            from g1_humanoidbench_display import IsolatedTeleopViewer
            from g1_inspire.render_environment import child_environment
            from groot_viewer import GrootViewer
            display_args = SimpleNamespace(humanoidbench_root=os.environ['HUMANOIDBENCH_ROOT'],
                scene='tabletop_grill', task='S02', teleop_source='zmq_manager',
                camera_preview=True, capture_camera_fps=10, capture_wrist_cameras=False,
                camera_mode='live', controller_name='GR00T + SONIC')
            with child_environment(desktop=True):
                viewer = IsolatedTeleopViewer(s.env, display_args, viewer_type=GrootViewer)

        def pump(phase=None):
            nonlocal last_preview, preview_id
            if (a.run / 'stop').exists():
                raise TeleopStopped('Launcher stopped')
            control.poll()
            if progress is not None:
                progress.publish()
            now = time.monotonic()
            if now - last_preview >= .1 and control.epoch:
                atomic_npz(a.run / 'preview_request.npz', request_id=preview_id, **snapshot())
                preview_id += 1
                last_preview = now
            if viewer:
                viewer.sync(control.epoch or '', phase or ('running' if control.phase == 'running' else 'waiting'),
                            sonic=s.sonic if control.phase == 'running' else None)

        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        pub.setsockopt(zmq.LINGER, 0)
        pub.bind(f'tcp://127.0.0.1:{a.pose_port}')
        while True:
            # Scene/model/window stay allocated. Only the per-trial native SONIC restarts.
            frame = 0
            s.env.reset()
            s.adapter.initialize()
            control.before_controller({'epoch': uuid.uuid4().hex}, s.env, pump)
            progress = DeploymentProgress(s.env, a.run, panel, control)
            observer = None
            error = None
            reset = False
            pred_id = -1
            chunk = None
            origin = 0
            pending = False
            last_request = -100000

            def request():
                nonlocal request_id, pending, last_request
                atomic_npz(a.run / 'render_request.npz', request_id=request_id, **snapshot())
                pending = True
                last_request = frame
                request_id += 1

            def result():
                nonlocal chunk, origin, pred_id, pending
                path = a.run / 'prediction.npz'
                if not path.exists():
                    return False
                with np.load(path, allow_pickle=False) as z:
                    ident = int(z['request_id'])
                    if str(z['epoch']) != control.epoch or ident <= pred_id:
                        return False
                    candidate = z['action'].copy()
                    source_frame = int(z['frame'])
                    latency = float(z['inference_s'])
                if candidate.shape != (64, 104) or not np.isfinite(candidate).all():
                    raise ValueError('Invalid action104 chunk')
                if not 0 <= frame - source_frame < 64:
                    raise RuntimeError('Policy prediction expired before arrival; physics stopped')
                chunk, origin, pred_id, pending = candidate, source_frame, ident, False
                log.write(json.dumps(dict(event='prediction', epoch=control.epoch, frame=frame,
                    observation_frame=origin, request_id=ident, inference_s=latency,
                    age_frames=frame-origin)) + '\n')
                return True

            def send_action(row, index):
                bounds = m.actuator_ctrlrange[s.adapter.hand_ids]
                hand = row[64:]
                if np.any(hand < bounds[:, 0]-1e-4) or np.any(hand > bounds[:, 1]+1e-4):
                    raise ValueError('Predicted Wuji target outside physical joint limits')
                s.adapter.hand_targets[:] = np.clip(hand, *bounds.T)
                pub.send(pack_pose_message(dict(token_state=row[:64].reshape(1, 64),
                    frame_index=np.array([index], dtype=np.int64)), topic='pose', version=4))

            try:
                pump()
                sonic = s.sonic = SonicProcess(sonic_root, a.run / f'sonic_{control.epoch}',
                    input_type='zmq_manager', teleop=True, pico=False, zmq_port=a.pose_port,
                    feedback_port=a.pose_port+1, inference_backend='cpu', tracking_loss='stop', pipeline_dds=False)
                sonic.start_requested = sonic.trial_started = sonic.trial_finished = False
                sonic.controller = s.adapter
                control.sonic = sonic
                s.adapter.transport = sonic
                control.publish('loading')
                wait_controller(sonic, s.adapter, lambda: 'Init Done' in sonic.log_text, pump, timeout=90)
                sonic.init_done = True
                # Ready requires both SONIC and the trained-view RTX renderer.
                wait_controller(sonic, s.adapter, lambda: (a.run / 'renderer_ready.json').exists(), pump, timeout=300)
                control.publish('ready')
                print(f'SONIC ready: trial {len(control.trials)+1}/{a.trials}; S starts GR00T, R resets.', flush=True)
                if a.auto_start:
                    sonic.start_requested = True
                wait_controller(sonic, s.adapter, lambda: sonic.start_requested, pump)
                control.start_trial(sonic)
                sonic.trial_started = True
                request()
                wait_controller(sonic, s.adapter, result, pump, timeout=300)
                last_boot = 0.

                def startup():
                    nonlocal last_boot
                    pump()
                    if time.monotonic() - last_boot > .02:
                        pub.send(build_command_message(start=False, stop=False, planner=False))
                        send_action(chunk[0], 0)
                        pub.send(build_command_message(start=True, stop=False, planner=False))
                        last_boot = time.monotonic()

                wait_controller(sonic, s.adapter, lambda: 'transitioning to CONTROL state' in sonic.log_text,
                                startup, timeout=60)
                sonic.started = True
                sonic.wall_anchor = time.monotonic()
                sonic.sim_anchor = d.time
                control.trials[-1]['status'] = 'running'
                control.publish('running')
                progress.start()
                observer = progress.observer
                start = float(d.time)
                while d.time - start < a.duration:
                    pump()
                    result()
                    if not pending and frame-last_request >= a.replan_frames:
                        request()
                    offset = frame-origin
                    if offset >= 64:
                        raise RuntimeError('Policy/camera exceeded the 64-frame action buffer; physics stopped')
                    row = chunk[offset]
                    send_action(row, frame)
                    for _ in range(round(.02/m.opt.timestep)):
                        s.adapter.apply_command(s.adapter.exchange())
                        s.env.step()
                    s.adapter.check()
                    status = observer.update()
                    log.write(json.dumps(dict(event='action', epoch=control.epoch, frame=frame,
                        sim_time=float(d.time), prediction=pred_id, chunk_offset=offset,
                        hand_target=row[64:].tolist())) + '\n')
                    if frame % 25 == 0:
                        write_json(a.run / 'status.json', dict(status='running', epoch=control.epoch,
                            frame=frame, sim_time=float(d.time), observation=status))
                    frame += 1
                    # Industry semantics: scoring never ends a trial early.
            except SceneReset:
                control.publish('resetting')
                reset = True
            except (TeleopStopped, KeyboardInterrupt):
                control.publish('stopping')
                raise
            except Exception as exc:
                error = exc
                print(f'Trial stopped: {type(exc).__name__}: {exc}', flush=True)
            finally:
                pub.send(build_command_message(start=False, stop=True, planner=False))
                if observer is not None:
                    outcome = dict(observer.status(), epoch=control.epoch, frames=frame)
                    write_json(a.run / f'result_{len(control.trials):03d}.json', outcome)
                    write_json(a.run / 'result.json', outcome)
                    control.trials[-1]['observation'] = outcome
                if s.sonic is not None:
                    s.sonic.close()
                    control.finish_trial(s.sonic)
                    s.sonic = None
                    s.adapter.transport = None
                elif error is not None:
                    control.publish('finished')
                if error is not None:
                    control.error = str(error)
                    if control.trials and control.trials[-1]['epoch'] == control.epoch:
                        control.trials[-1].update(status='failed', error=str(error))
                    control.publish()
                progress.publish(True)
            if reset:
                continue
            if a.auto_start:
                if error:
                    raise error
                if len(control.trials) >= a.trials:
                    break
                continue
            try:
                control.hold_result(pump, None, error=error)
            except SceneReset:
                continue
    except (KeyboardInterrupt, TeleopStopped):
        control.publish('stopping')
        print('Stopped by operator', flush=True)
    finally:
        if pub:
            pub.close()
        if ctx:
            ctx.term()
        if viewer:
            viewer.close()
        if panel:
            if progress:
                progress.publish(True)
            panel.close()
        s.close()
        log.close()


if __name__ == '__main__':
    main()
