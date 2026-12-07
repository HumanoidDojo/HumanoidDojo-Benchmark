"""G1 SONIC/PICO in aligned humanoidbench scenes; MuJoCo physics, Isaac RTX."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import uuid

import numpy as np

from g1_humanoidbench_bridge import SonicAdapter, ControlCadence, encode_state, send_latest, validate_exports
from g1_sonic_demo import SonicProcess, SceneReset, TeleopStopped, DEFAULT_ROOT
from g1_scene_appearance import add_appearance_argument, apply_mujoco as apply_scene_appearance
from g1_scoring_runtime import resolve_execution_limits, add_scoring_arguments, resolve_scoring_timeout

HERE = Path(__file__).resolve().parent
SCENES = ('office', 'retail', 'factory', 'reference_apartment', 'three_bedroom_v10')


def record_timing(timings, stage, elapsed):
    values = timings.setdefault(stage, {'calls': 0, 'total_s': 0., 'max_s': 0., 'last_s': 0.})
    values['calls'] += 1
    values['total_s'] += elapsed
    values['max_s'] = max(values['max_s'], elapsed)
    values['last_s'] = elapsed


def check_scene_reset(sonic, session):
    """Use the same reset path in active, waiting, paused and result UI pumps."""
    if sonic is not None and sonic.consume_scene_reset():
        session['reset_trigger'] = 'pico_right_stick_hold'
        raise SceneReset()


def hold_completed_scene(pump, scoring, *, sleep=time.sleep):
    """Keep UI, capture heartbeats and the settled dashboard live, without stepping."""
    print('结果已保留：场景冻结；左 Grip+A 保存片段，左 Grip+B 丢弃；右摇杆长按 1 秒 / R 重置（未保存片段自动丢弃），Esc 或关闭窗口退出。', flush=True)
    while True:
        pump('benchmark_finished')
        scoring.publish()
        sleep(.05)


def hold_terminal_result(ui, requested, scoring):
    """Interactive failures require an explicit reset/exit to resume physics."""
    if ui is None:
        return False
    result = scoring.snapshot()
    failed = (result.get('status') in ('failed', 'invalid') or result.get('terminated') is True
              or result.get('constraints_ok') is False)
    return bool(requested or failed or result.get('finish_reason') == 'terminal_pending_review')


class RenderProcess:
    def __init__(self, args, camera_fd=None, *, backend='isaac'):
        self.backend = backend
        from g1_humanoidbench_viewer import ReturnedImages
        self.returned_images = (ReturnedImages() if args.camera_preview and not args.headless
                                and args.capture_camera_fps else None)
        self.sock, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        for sock in (self.sock, peer):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1_000_000)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1_000_000)
        self.log = open(args.output_dir/('isaac.log' if backend == 'isaac' else 'mujoco_cameras.log'), 'w')
        self.latest_heartbeat = time.monotonic()
        self.ready = False
        self.dropped = 0
        self.diagnostics = {}
        executable = str(args.isaac_python) if backend == 'isaac' else sys.executable
        script = 'g1_humanoidbench_isaac.py' if backend == 'isaac' else 'g1_humanoidbench_mujoco_cameras.py'
        cmd = [executable, '-u', str(HERE/script),
               '--humanoidbench-root', str(args.humanoidbench_root), '--scene', args.scene,
               '--task', args.task, '--state-fd', str(peer.fileno()),
               '--output-dir', str(args.output_dir), '--render-hz', str(args.render_hz),
               '--capture-camera-fps', str(args.capture_camera_fps)]
        cmd += ['--factory-background-physics', args.factory_background_physics]
        cmd += ['--appearance-profile', getattr(args, 'appearance_profile', 'original')]
        # Isaac is always a background render service. --headless on this
        # launcher controls the MuJoCo operator window, not the render backend.
        cmd.append('--headless')
        if not args.capture_wrist_cameras:
            cmd.append('--no-capture-wrist-cameras')
        if backend == 'isaac' and getattr(args, 'capture_exo_camera', False):
            cmd.append('--capture-exo-camera')
        fds = [peer.fileno()]
        if camera_fd is not None:
            cmd += ['--camera-fd', str(camera_fd)]
            fds.append(camera_fd)
        if self.returned_images is not None:
            cmd += ['--return-images-fd', str(self.returned_images.peer.fileno())]
            fds.append(self.returned_images.peer.fileno())
        try:
            self.process = subprocess.Popen(cmd, pass_fds=fds, stdout=self.log, stderr=subprocess.STDOUT)
        except BaseException:
            self.sock.close()
            self.log.close()
            if self.returned_images:
                self.returned_images.close()
            raise
        finally:
            peer.close()
            if self.returned_images:
                self.returned_images.peer.close()

    def poll(self, status='running'):
        if self.process.poll() is not None:
            message = f'{self.backend} renderer exited ({self.process.returncode}); see {self.log.name}'
            if self.process.returncode:
                raise RuntimeError(message)
            raise TeleopStopped(message)
        while True:
            try:
                raw = self.sock.recv(65536, socket.MSG_DONTWAIT)
            except BlockingIOError:
                break
            message = json.loads(raw)
            if message.get('error'):
                raise RuntimeError(self.backend+': '+message['error'])
            if message.get('ready'):
                self.ready = True
                self.latest_heartbeat = time.monotonic()
            if message.get('heartbeat'):
                self.latest_heartbeat = time.monotonic()
                self.diagnostics = message
        if self.returned_images and self.returned_images.error:
            raise RuntimeError(self.backend+' RGB return failed: '+self.returned_images.error)
        timeout = 180 if status in ('waiting', 'resetting') else 5
        if self.ready and time.monotonic()-self.latest_heartbeat > timeout:
            raise RuntimeError(f'{self.backend} renderer heartbeat lost for {timeout} seconds')

    def send(self, env, epoch, status, sequence):
        if not send_latest(self.sock, encode_state(env, epoch, status, sequence)):
            self.dropped += 1

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.sock.close()
        self.log.close()
        if self.returned_images:
            self.returned_images.close()


class DataPublisher:
    def __init__(self, env, args):
        from g1_tactile import SimTactile
        self.env = env
        self.camera_mode = getattr(args, 'camera_mode', 'live')
        self._sample_sequence = 0
        self.scene_recording = None
        if self.camera_mode == 'deferred':
            from g1_scene_recording import write_manifest
            self.scene_recording = getattr(env, '_deferred_scene_recording', None)
            if self.scene_recording is None:
                self.scene_recording = write_manifest(env, args)
                env._deferred_scene_recording = self.scene_recording
        from g1_contact_visibility import make_contact_visibility
        visibility = make_contact_visibility(env)
        self.tactile = SimTactile(env.model, env.data, collision_mesh_prefix='g1_', contact_visibility=visibility)
        self.sock, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        if self.camera_mode == 'deferred':
            for endpoint in (self.sock, peer):
                endpoint.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1_000_000)
                endpoint.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1_000_000)
            self.camera_sock = camera_peer = None
        else:
            self.camera_sock, camera_peer = socket.socketpair()
        self.log = open(args.output_dir/'capture_stream.log', 'w')
        self.dropped = 0
        cmd = [str(args.sonic_root/'.venv_data_collection/bin/python'), '-u',
               str(HERE/'g1_humanoidbench_stream.py'), '--tactile-fd', str(peer.fileno()),
               '--tactile-port', str(args.tactile_port),
               '--camera-port', str(args.capture_camera_port)]
        fds = [peer.fileno()]
        if camera_peer is not None:
            cmd += ['--camera-fd', str(camera_peer.fileno())]
            fds.append(camera_peer.fileno())
        if self.camera_mode == 'deferred':
            cmd += ['--camera-mode', 'deferred']
        self.process = None
        try:
            self.process = subprocess.Popen(cmd, pass_fds=fds,
                                            stdout=self.log, stderr=subprocess.STDOUT)
            self.sock.settimeout(15)
            if self.sock.recv(32) != b'READY':
                raise RuntimeError('Data publisher failed to initialize')
            self.sock.settimeout(None)
        except BaseException:
            self.close()
            raise
        finally:
            peer.close()
            if camera_peer is not None:
                camera_peer.close()

    def sample(self, epoch, status, teleop, sequence=None, sonic_init_done=None):
        if self.process.poll() is not None:
            raise RuntimeError(f'Data publisher exited; see {self.log.name}')
        packet = self.tactile.sample()
        packet.update(simulation_epoch=epoch, simulation_state=status, teleop_required=teleop)
        if sonic_init_done is not None:
            packet['sonic_init_done'] = bool(sonic_init_done)
        packet.update(collection_scene=self.env.scene,
                      collection_task=(self.env.task or {}).get('id'),
                      contact_information_scope=getattr(self.env, 'contact_information_scope', 'all'),
                      collection_appearance_profile=getattr(self.env, 'scene_appearance', {}).get('profile', 'original'))
        quality = getattr(self.env, '_motion_quality_capture', None)
        if quality and quality.get('episode_id') == epoch:
            packet['motion_quality'] = quality
        manifest = getattr(self.env, 'spatial_randomization', None)
        if manifest and manifest.get('manifest_path'):
            from g1_spatial_case_io import case_summary
            packet['spatial_randomization'] = case_summary(manifest)
        if self.camera_mode == 'deferred':
            from g1_scene_recording import scene_snapshot, check_packet_size
            sequence = self._sample_sequence if sequence is None else sequence
            path, digest, recording = self.scene_recording
            packet['scene_snapshot'] = scene_snapshot(self.env, epoch, status, sequence, path, digest)
            packet['camera_mode'] = 'deferred'
            packet['camera_metadata'] = recording['camera_metadata']
            self._sample_sequence = sequence + 1
        payload = json.dumps(packet, allow_nan=False).encode()
        if self.camera_mode == 'deferred':
            check_packet_size(payload, self.sock)
        if not send_latest(self.sock, payload):
            self.dropped += 1

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.sock.close()
        if self.camera_sock is not None:
            self.camera_sock.close()
        self.log.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--humanoidbench-root', type=Path,
                   default=Path(os.environ.get('HUMANOIDBENCH_ROOT', '/home/wbc/projects/humanoidbench')))
    p.add_argument('--humanoidbench-scene', '--scene', dest='scene', choices=SCENES,
                   default='reference_apartment')
    p.add_argument('--task', help='Source catalog ID: H01-H10, O01-O10, R01-R10 or I01-I10')
    p.add_argument('--factory-background-physics', choices=('task_selective', 'fixed', 'full'), default='task_selective',
                   help='Factory: task_selective keeps only task physics; fixed is legacy rack mode; full restores all dynamics')
    p.add_argument('--list-tasks', action='store_true')
    p.add_argument('--sonic-root', type=Path, default=Path(os.environ.get('SONIC_ROOT', DEFAULT_ROOT)))
    p.add_argument('--sonic-backend', choices=('hybrid', 'cpu', 'tensorrt'), default='hybrid',
                   help='hybrid isolates encoder/decoder on CPU, retaining the asynchronous GPU planner; '
                        'cpu runs all inference on CPU; tensorrt is the original GPU path')
    p.add_argument('--isaac-python', type=Path)
    p.add_argument('--renderer', choices=['isaac'], default='isaac')
    p.add_argument('--camera-mode', choices=('live', 'deferred'), default='live',
                   help='live: render Isaac during capture; deferred: publish complete scene states and render saved episodes afterwards')
    p.add_argument('--teleop-source', choices=['pico', 'external', 'keyboard'], default='pico')
    p.add_argument('--pico-pitch-mode', choices=('calibrated', 'upstream'), default='upstream',
                   help='Preserve the coherent SDK skeleton; calibrated is a retired compatibility alias')
    p.add_argument('--restart-existing', action='store_true',
                   help='Close this project\'s previous simulation and orphaned children before starting')
    p.add_argument('--zmq-host', default='127.0.0.1')
    p.add_argument('--zmq-port', type=int, default=15556)
    p.add_argument('--feedback-port', type=int, default=15557)
    p.add_argument('--tracking-loss', choices=['stop', 'wait'], default='wait',
                   help='wait freezes simulation and keeps the window open until tracking recovers; '
                        'stop closes the session after input is stale for one second')
    p.add_argument('--wait-timeout', type=float)
    p.add_argument('--pose-trace', action='store_true')
    p.add_argument('--publish-data', action='store_true')
    p.add_argument('--tactile-port', type=int, default=15558)
    p.add_argument('--capture-camera-port', type=int, default=15555)
    p.add_argument('--capture-camera-fps', type=int, default=20)
    p.add_argument('--capture-wrist-cameras', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--capture-exo-camera', action=argparse.BooleanOptionalAction, default=False,
                   help='Record an additional fixed third-person Isaac view; ego policy input is unchanged')
    p.add_argument('--contact-information-scope', choices=('all', 'camera_task', 'camera'), default='all',
                   help='all keeps full task/G1 contact observations for complete scoring (default); '
                        'camera_task keeps task-object contacts plus visible G1 contacts; '
                        'camera only reads head/wrist capture frusta; camera modes may leave quality scores unavailable')
    p.add_argument('--render-hz', type=float, default=30)
    p.add_argument('--headless', action='store_true', help='Hide the MuJoCo control window; Isaac always renders in the background')
    p.add_argument('--hold-on-completion', action=argparse.BooleanOptionalAction, default=True,
                   help='Keep the GUI and final score open; R resets, Esc exits. Headless runs exit normally.')
    p.add_argument('--inprocess-viewer', action='store_true',
                   help='Debug only: render the control window in the physics process')
    p.add_argument('--camera-preview', action=argparse.BooleanOptionalAction, default=True,
                   help='Show head/wrist MuJoCo and Isaac RGB side by side in the control window')
    p.add_argument('--duration', type=float, help='Physics duration in seconds after SONIC activation')
    p.add_argument('--spawn', type=float, nargs=3, metavar=('X', 'Y', 'YAW_RAD'),
                   help='Optional initial robot pose; keeps authored task objects unchanged')
    p.add_argument('--spatial-randomization', action=argparse.BooleanOptionalAction, default=True,
                   help='Resample spatial initial states on every episode (default: enabled)')
    p.add_argument('--randomization-seed', type=int,
                   help='Optional master seed to reproduce a reset sequence; omitted uses fresh entropy')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--physics-preflight', action='store_true', help='Check physics/PD throughput without starting SONIC, PICO, or renderers')
    p.add_argument('--validate', action='store_true', help='CPU asset/control/IPC validation; does not start SONIC or Isaac')
    p.add_argument('--render-smoke-test', action='store_true',
                   help='Render frozen MuJoCo snapshots for 3 seconds, without SONIC/PICO')
    add_appearance_argument(p, random_per_reset=True)
    add_scoring_arguments(p)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    args.humanoidbench_root = args.humanoidbench_root.resolve()
    args.sonic_root = args.sonic_root.resolve()
    sys.path.insert(0, str(args.humanoidbench_root))
    from humanoidbench.env import SceneEnv
    from humanoidbench.tasks import catalog
    from g1_humanoidbench_tasks import spec, configure
    tasks = catalog()
    if args.list_tasks:
        for row in tasks:
            if args.scene in row['scenes']:
                print(f"{row['id']}  {row['instruction']}")
        return
    if args.task is None:
        args.task = {'office': 'O01', 'retail': 'R01', 'factory': 'I01',
                     'reference_apartment': 'H05', 'three_bedroom_v10': 'H05'}[args.scene]
    try:
        selected_task = spec(args.scene, args.task, factory_background_physics=args.factory_background_physics)
    except ValueError as exc:
        p.error(str(exc))
    override_status = selected_task.get('local_override_status', {'status': 'none'})
    if override_status['status'] == 'skipped_source_changed':
        print(f'{args.scene}/{args.task}: source environment updated; ignoring the previous '
              'revision\'s local task overrides and using the current authored scene.', flush=True)
    for name, value in [('render-hz', args.render_hz), ('duration', args.duration),
                        ('wait-timeout', args.wait_timeout)]:
        if value is not None and (not np.isfinite(value) or value <= 0):
            p.error(f'--{name} must be positive and finite')
    if not 0 <= args.capture_camera_fps <= 50:
        p.error('--capture-camera-fps must be in [0, 50]')
    if args.camera_mode == 'deferred' and args.render_smoke_test:
        p.error('--render-smoke-test requires --camera-mode live')
    if args.appearance_profile == 'random' and args.camera_mode != 'deferred':
        p.error('--appearance-profile random requires --camera-mode deferred')
    if args.spawn is not None and not np.isfinite(args.spawn).all():
        p.error('--spawn must contain finite X Y YAW_RAD')
    if args.spawn is not None and args.spatial_randomization:
        p.error('--spawn requires --no-spatial-randomization; randomized spawns use the authored center')
    if args.randomization_seed is not None and args.randomization_seed < 0:
        p.error('--randomization-seed must be nonnegative')
    try:
        limits = resolve_execution_limits(args.max_control_steps, scoring_timeout=args.scoring_timeout)
        args.max_control_steps, args.scoring_timeout = limits['max_control_steps'], limits['scoring_timeout']
    except ValueError as exc:
        p.error(str(exc))
    if not 0 <= args.scoring_port <= 65535:
        p.error('--scoring-port must be in [0,65535]')
    if args.teleop_source == 'pico' and args.zmq_host not in ('127.0.0.1', 'localhost'):
        p.error('Local PICO needs --zmq-host 127.0.0.1; use --teleop-source external for a remote sender')
    ports = [args.zmq_port, args.feedback_port, args.tactile_port, args.capture_camera_port]
    if len(set(ports)) != 4 or any(not 1024 <= port <= 65535 for port in ports):
        p.error('SONIC, feedback, tactile and camera ports must be distinct in [1024,65535]')
    args.isaac_python = (args.isaac_python or args.humanoidbench_root/'.isaac-venv/bin/python').absolute()
    args.output_dir = (args.output_dir or HERE/'g1-humanoidbench-teleop'/
                       f'{args.scene}_{args.task}_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}').resolve()
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        p.error('Output directory is not empty; choose a new directory to preserve previous recordings and cases')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from appearance_randomization import ResetAppearance
    appearance_resets = ResetAppearance(args.appearance_profile, seed=args.randomization_seed)
    args.appearance_profile_requested = args.appearance_profile
    args.appearance_profile = appearance_resets.current
    if args.validate:
        from check_g1_humanoidbench import validate
        result = validate(args.humanoidbench_root, args.sonic_root, [args.scene],
                          factory_background_physics=args.factory_background_physics)
        result['appearance_profile_requested'] = getattr(args, 'appearance_profile', 'original')
        result['appearance_validation_scope'] = 'source asset validation; appearance rendering not executed'
        (args.output_dir/'validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.physics_preflight:
        from g1_humanoidbench_camera_mounts import attach_camera_mounts
        from g1_humanoidbench_perf import measure_physics, require_realtime
        validate_exports(args.humanoidbench_root, args.scene)
        with SceneEnv(args.scene, robot=True, task=args.task) as test_env:
            configure(test_env, factory_background_physics=args.factory_background_physics)
            attach_camera_mounts(test_env, appearance_profile=getattr(args, 'appearance_profile', 'original'))
            appearance = apply_scene_appearance(test_env, getattr(args, 'appearance_profile', 'original'))
            test_adapter = SonicAdapter(test_env, args.sonic_root)
            result = measure_physics(test_env, test_adapter, args.spawn)
            result['scene_appearance'] = appearance
        (args.output_dir/'physics_preflight.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        require_realtime(result)
        return
    report = {'scene': args.scene, 'task': args.task, 'task_instruction': selected_task['instruction'],
              'local_task_override': override_status,
              'pico_pitch_mode': 'upstream' if args.teleop_source == 'pico' else 'not_applicable',
              'pico_pitch_mode_requested': args.pico_pitch_mode if args.teleop_source == 'pico' else 'not_applicable',
              'tracking_loss_policy': args.tracking_loss,
              'sonic_inference_backend': args.sonic_backend,
              'physics': 'MuJoCo', 'renderer': 'Isaac Sim RTX' if args.camera_mode == 'live' else 'deferred (not started)', 'renderer_headless': True,
              'camera_mode': args.camera_mode,
              'contact_information_scope': args.contact_information_scope,
              'control_window': 'none' if args.headless else 'MuJoCo', 'status': 'failed',
              'camera_preview': ('MuJoCo + Isaac RTX' if args.camera_mode == 'live' else 'MuJoCo; Isaac deferred') if args.camera_preview and not args.headless else 'disabled',
              'spatial_randomization_enabled': args.spatial_randomization,
              'randomization_master_seed': args.randomization_seed,
              'appearance_profile': args.appearance_profile_requested,
              'mode': 'frozen render smoke test' if args.render_smoke_test else 'SONIC '+args.teleop_source,
              'output_dir': str(args.output_dir), 'sessions': []}
    env = adapter = renderer = mujoco_renderer = data = sonic = ui = hand_log = None
    deferred_recording = None
    scoring = scoring_panel = None
    epoch, sequence, status = uuid.uuid4().hex, 0, 'waiting'
    active_timings = None
    # Camera startup pumps events before the first episode is created.
    session = {}
    teleop = args.teleop_source != 'keyboard'
    try:
        if not args.render_smoke_test:
            from g1_sonic_instances import prepare_simulation
            prepare_simulation(args.sonic_root, restart=args.restart_existing,
                               pico_port=args.zmq_port if args.teleop_source == 'pico' else None)
        aligned = validate_exports(args.humanoidbench_root, args.scene)
        (args.output_dir/'imported_tasks.json').write_text(json.dumps(
            {'source_root': str(args.humanoidbench_root), 'tasks': tasks, 'selected': selected_task,
             'source_sha256': aligned['source_sha256'], 'mjcf_sha256': aligned['mjcf_sha256']['scene_g1.xml']},
            ensure_ascii=False, indent=2))
        # Fail before starting any DDS or headset processes on machines without a GPU.
        if args.camera_mode == 'live':
            smi = shutil.which('nvidia-smi')
            gpu = subprocess.run([smi, '-L'], capture_output=True, text=True, timeout=10) if smi else None
            if gpu is None or gpu.returncode != 0:
                raise RuntimeError('NVIDIA GPU is unavailable in this environment; Isaac RTX requires a working NVIDIA driver. CPU validation: --validate')
            if not args.isaac_python.is_file():
                raise FileNotFoundError(args.isaac_python)
        env = SceneEnv(args.scene, robot=True, task=args.task)
        env.contact_information_scope = args.contact_information_scope
        configure(env, factory_background_physics=args.factory_background_physics)
        from g1_humanoidbench_camera_mounts import attach_camera_mounts
        attach_camera_mounts(env, appearance_profile=getattr(args, 'appearance_profile', 'original'))
        report['scene_appearance'] = apply_scene_appearance(
            env, getattr(args, 'appearance_profile', 'original'))
        appearance_resets.compile_variants(env)
        report['wrist_camera_profile'] = env.wrist_camera_profile
        report['physics_profile'] = env.task.get('physics_profile', {'factory_background_physics': 'not_applicable'})
        for name in ('source_inventory', 'part_contact_profile', 'fixed_world_camera'):
            if env.task.get(name):
                report[name] = env.task[name]
        report['model_dimensions'] = {'nq': env.model.nq, 'nv': env.model.nv, 'ngeom': env.model.ngeom}
        report['model_dimensions'].update(nflex=env.model.nflex, nflexvert=env.model.nflexvert,
                                          nflexelem=env.model.nflexelem)
        report['physics_timestep_s'] = float(env.model.opt.timestep)
        report['control_exchange_hz'] = 500
        if env.model.nflex:
            print(f'Soft-body physics: {env.model.nflexvert} vertices / {env.model.nflexelem} elements; '
                  f'physics timestep {env.model.opt.timestep*1000:g} ms; SONIC I/O 500 Hz.', flush=True)
        profile = env.task.get('physics_profile', {})
        if profile.get('mode') == 'compact_dynamic_regions':
            nearby = env.proximity_collision.diagnostics()
            print(f"Task compact physics: {args.scene}/{args.task}; "
                  f"{len(profile['active_props'])} dynamic mechanisms; "
                  f"{len(nearby['active_collision_guards'])} nearby static collision objects enabled; "
                  f"nearby stock uses proximity-enabled static collision, preferred total <={nearby['preferred_total']} "
                  "(excluding G1/fixed structures; imminent contacts override the budget).", flush=True)
        if profile.get('mode') == 'operation_regions':
            print(f"Task region physics: {args.scene}/{args.task}; "
                  f"{len(profile['active_props'])} physical mechanisms; "
                  f"{len(profile['visual_only_props'])} visual-only mechanisms; "
                  "source, destination and push corridor included.", flush=True)
        inventory = env.task.get('source_inventory')
        if inventory:
            print(f"Source inventory: {len(inventory['retained'])} trays × 2 pieces; "
                  f"{len(inventory['removed'])} excess pieces removed from physics and rendering.", flush=True)
        if env.task.get('part_contact_profile'):
            print(f"Part contacts: {env.task['part_contact_profile']['version']}; "
                  "detailed robot grasp and simplified scenery support.", flush=True)
        adapter = SonicAdapter(env, args.sonic_root)
        adapter.initialize(args.spawn)
        if not args.render_smoke_test:
            from g1_humanoidbench_perf import measure_physics, require_realtime
            result = measure_physics(env, adapter, args.spawn)
            report['physics_preflight'] = result
            print(f"Physics preflight: mean {result['mean_cycle_ms']:.1f} ms / "
                  f"p95 {result['p95_cycle_ms']:.1f} ms per 20 ms simulation cycle.", flush=True)
            require_realtime(result)
        report['sonic_model'] = adapter.provenance
        if adapter.grasp_assist.enabled:
            print('抓取辅助吸附已开启：握手并接触杯子后保持，张手自动释放；本回合为辅助抓取模式。', flush=True)
        if args.camera_mode == 'deferred':
            from g1_scene_recording import write_manifest
            deferred_recording = write_manifest(env, args)
            env._deferred_scene_recording = deferred_recording
            report['deferred_render_manifest'] = str(deferred_recording[0])
            report['deferred_render_manifest_sha256'] = deferred_recording[1]
        from g1_spatial_randomization import SpatialRandomizer, SpatialRandomizationError
        from g1_spatial_case_io import atomic_json, save_case, case_summary
        randomizer = (SpatialRandomizer(env, seed=args.randomization_seed)
                      if args.spatial_randomization else None)
        if not args.render_smoke_test:
            from g1_scoring_panel import ScoringPanel
            scoring_panel = ScoringPanel(args.output_dir, port=args.scoring_port,
                                         open_browser=args.scoring_open_browser, enabled=args.scoring_panel)
            report['scoring_panel_url'] = scoring_panel.url
            print('评分与失败原因面板：'+str(scoring_panel.url or '仅保存评分记录'), flush=True)

        def reset_case():
            nonlocal epoch, status, scoring, adapter, ui, mujoco_renderer
            if scoring is not None and not scoring.finished:
                scoring.finish('manual_reset')
            selected_profile = appearance_resets.select()
            if selected_profile != args.appearance_profile:
                # Appearance assets are compiled into the model. Recreate all
                # model-dependent consumers only at a frozen reset boundary.
                if ui is not None:
                    ui.close()
                    ui = None
                if mujoco_renderer is not None:
                    mujoco_renderer.close()
                    mujoco_renderer = None
                attach_camera_mounts(env, appearance_profile=selected_profile)
                apply_scene_appearance(env, selected_profile)
                args.appearance_profile = selected_profile
                adapter = SonicAdapter(env, args.sonic_root)
                if randomizer is not None:
                    randomizer.model, randomizer.data = env.model, env.data
                    randomizer._descendants.clear()
                if data is not None:
                    from g1_tactile import SimTactile
                    from g1_contact_visibility import make_contact_visibility
                    visibility = make_contact_visibility(env)
                    data.tactile = SimTactile(env.model, env.data, collision_mesh_prefix='g1_', contact_visibility=visibility)
                if not args.headless:
                    if args.inprocess_viewer:
                        from g1_humanoidbench_viewer import MuJoCoTeleopViewer
                        ui = MuJoCoTeleopViewer(env, args)
                    else:
                        from g1_humanoidbench_display import IsolatedTeleopViewer
                        ui = IsolatedTeleopViewer(env, args)
                if ui and args.camera_preview and args.capture_camera_fps:
                    mujoco_renderer = RenderProcess(args, backend='mujoco')
            if appearance_resets.random:
                print(f'回合 {appearance_resets.reset_index + 1} 随机环境风格：{selected_profile} '
                      '(original/midday/evening 各 1/3)', flush=True)
            report['scene_appearance'] = env.scene_appearance
            epoch, status = uuid.uuid4().hex, 'waiting'
            if randomizer is None:
                env.reset()
                adapter.initialize(args.spawn)
                env.spatial_randomization = None
                if scoring_panel is not None:
                    from g1_scoring_runtime import ScoringRuntime
                    scoring = ScoringRuntime(env, args.output_dir, panel=scoring_panel,
                        mode='teleop', thresholds_path=args.scoring_thresholds,
                        motion_quality_config=args.motion_quality_config, quality_reference=args.quality_reference,
                        timeout_s=args.scoring_timeout, max_control_steps=args.max_control_steps, episode_id=epoch, defer_sealing=True)
                return None
            try:
                manifest = randomizer.reset(adapter=adapter)
            except SpatialRandomizationError as exc:
                failure = getattr(exc, 'manifest', {'error': str(exc)})
                atomic_json(args.output_dir/'randomization'/f'failed_{epoch}.json', failure)
                raise
            manifest['simulation_epoch'] = epoch
            manifest['controller'] = adapter.provenance
            summary = save_case(env, manifest, args.output_dir)
            if scoring_panel is not None:
                from g1_scoring_runtime import ScoringRuntime
                scoring = ScoringRuntime(env, args.output_dir, panel=scoring_panel,
                    mode='teleop', thresholds_path=args.scoring_thresholds,
                    motion_quality_config=args.motion_quality_config, quality_reference=args.quality_reference,
                    timeout_s=args.scoring_timeout, max_control_steps=args.max_control_steps, episode_id=epoch, case=manifest, defer_sealing=True)
            limits = randomizer.config['robot']
            delta = manifest['robot_delta']
            print(f"Spatial reset {summary['case_id']}: seed={summary['episode_seed']}; "
                  f"G1 radius <={100*limits['radius_m']:g} cm, yaw +/-{limits['yaw_deg']:g} deg; "
                  f"actual dx={100*delta['dx_m']:+.1f} cm, dy={100*delta['dy_m']:+.1f} cm, "
                  f"yaw={np.rad2deg(delta['yaw_rad']):+.1f} deg; "
                  f'appearance={args.appearance_profile}; camera/dynamics fixed.', flush=True)
            return summary

        if args.render_smoke_test:
            reset_case()
        if not args.render_smoke_test and args.sonic_backend != 'tensorrt':
            from sonic_cpu_backend import ensure_backend
            print('Preparing SONIC CPU encoder/decoder (first build may take a moment)...', flush=True)
            report['sonic_executable'] = str(ensure_backend(args.sonic_root, args.sonic_backend))
            print(f'SONIC inference: {args.sonic_backend}; encoder/decoder on CPU; '
                  f'asynchronous planner on {"CPU" if args.sonic_backend == "cpu" else "GPU"}.', flush=True)
        if not args.headless:
            if args.inprocess_viewer:
                from g1_humanoidbench_viewer import MuJoCoTeleopViewer
                ui = MuJoCoTeleopViewer(env, args)
            else:
                from g1_humanoidbench_display import IsolatedTeleopViewer
                ui = IsolatedTeleopViewer(env, args)
            report['control_window_process'] = 'physics' if args.inprocess_viewer else 'isolated'
        if args.publish_data:
            data = DataPublisher(env, args)
        if args.camera_mode == 'live':
            renderer = RenderProcess(args, data.camera_sock.fileno() if data else None)
        if ui and args.camera_preview and args.capture_camera_fps:
            mujoco_renderer = RenderProcess(args, backend='mujoco')
        # Parent must not retain the renderer's stream endpoint (EOF detection).
        if data and data.camera_sock is not None:
            data.camera_sock.close()

        def pump(new_status=None, active_sonic=None):
            nonlocal sequence, status
            check_scene_reset(sonic, session)
            if new_status is not None:
                status = new_status
            timings = active_timings if status == 'running' else None
            started = time.perf_counter()
            if renderer:
                renderer.poll(status)
                renderer.send(env, epoch, status, sequence)
            if mujoco_renderer:
                mujoco_renderer.poll(status)
                mujoco_renderer.send(env, epoch, status, sequence)
            if timings is not None:
                record_timing(timings, 'render_transport', time.perf_counter()-started)
            started = time.perf_counter()
            if data:
                data.sample(epoch, status, teleop and not args.render_smoke_test,
                            sequence=sequence, sonic_init_done=bool(sonic and sonic.init_done))
            if timings is not None:
                record_timing(timings, 'data_publish', time.perf_counter()-started)
            started = time.perf_counter()
            if ui:
                ui.sync(epoch, status, renderer.returned_images if renderer else None, active_sonic,
                        mujoco_images=mujoco_renderer.returned_images if mujoco_renderer else None)
            if timings is not None:
                record_timing(timings, 'viewer', time.perf_counter()-started)
            sequence += 1

        print(f'MuJoCo teleop: {args.scene} / {args.task}: {selected_task["instruction"]}\n'
              f'{"Loading background renderers; head/left-wrist/right-wrist images compare MuJoCo and Isaac RTX." if args.camera_mode == "live" else "Deferred capture: complete scene states; Isaac rendering starts only after capture."}\n'
              f'Logs: {args.output_dir}', flush=True)
        start = time.monotonic()
        while (renderer is not None and not renderer.ready) or (mujoco_renderer is not None and not mujoco_renderer.ready):
            if time.monotonic()-start > 180:
                raise TimeoutError('Isaac startup exceeded 180 seconds; see isaac.log')
            try:
                pump()
            except SceneReset:
                reset_case()
            time.sleep(.02)
        if args.render_smoke_test:
            # Explicitly a rendering/transport check, never a teleoperation claim.
            start = time.monotonic()
            while time.monotonic()-start < (args.duration or 3):
                pump('running')
                time.sleep(.02)
            if not renderer.diagnostics or renderer.diagnostics.get('sequence', -1) < 0:
                raise RuntimeError('Isaac smoke test received no synchronized frame')
            if renderer.diagnostics.get('pose_error_m', 1) > 1e-5:
                raise RuntimeError('Isaac smoke test pose synchronization error exceeds 1e-5 m')
            if (data or renderer.returned_images) and args.capture_camera_fps and renderer.diagnostics.get('image_groups', 0) == 0:
                raise RuntimeError('Isaac smoke test produced no complete camera group')
            report['status'] = 'render_smoke_complete'
        else:
            while True:
                session = {}
                from g1_realtime_gc import RealtimeGCGuard
                from g1_humanoidbench_realtime_cpu import RealtimeCpuAffinity
                realtime_gc = RealtimeGCGuard()
                realtime_cpu = RealtimeCpuAffinity()
                try:
                    case = reset_case()
                    report.pop('error', None)
                    session = {'epoch': epoch, 'initial_qpos': env.data.qpos.tolist(),
                               'appearance_profile': args.appearance_profile,
                               'appearance_reset_index': appearance_resets.reset_index}
                    if case is not None:
                        session['spatial_randomization'] = case
                    active_timings = {}
                    session['stage_timing'] = active_timings
                    report['sessions'].append(session)
                    session_dir = args.output_dir/'sessions'/f'{len(report["sessions"]):03d}'
                    sonic = SonicProcess(args.sonic_root, session_dir, input_type='keyboard' if not teleop else 'zmq_manager',
                                         teleop=teleop, zmq_host=args.zmq_host, zmq_port=args.zmq_port,
                                         feedback_port=args.feedback_port, pico=args.teleop_source == 'pico',
                                         tracking_loss=args.tracking_loss, pose_trace=args.pose_trace,
                                         pico_pitch_mode=args.pico_pitch_mode,
                                         inference_backend=args.sonic_backend, pipeline_dds=True, scene_reset_button=True)
                    hand_log = open(session_dir/'hand_servo.jsonl', 'w', buffering=1)
                    last_hand_record = -float('inf')
                    sonic.on_tracking_wait = lambda: pump('tracking_wait', sonic)
                    sonic.on_tracking_resume = lambda: pump('running', sonic)
                    sonic.on_pose_pause = lambda: pump('pose_paused', sonic)
                    sonic.on_pose_resume = lambda: pump('running', sonic)
                    # Initialize scoring while the simulation clock is frozen,
                    # before activate() anchors SONIC's real-time deadline.
                    if scoring is not None:
                        scoring.start()
                    if scoring is None or not scoring.finished:
                        # SONIC, DDS and display workers already exist. Restrict
                        # only this control thread on hybrid CPUs, so workers
                        # retain their own scheduler affinity and no control
                        # deadline includes the sysfs/affinity setup work.
                        session['realtime_cpu'] = realtime_cpu.begin()
                        sonic.activate(adapter, on_wait=lambda: pump('waiting', sonic), timeout=args.wait_timeout)
                        realtime_gc.begin()
                        status = 'running'
                    else:
                        status = 'benchmark_finished'
                    remainder = 0.
                    cadence = ControlCadence()
                    command = None
                    session['control_exchange_hz'] = 500
                    session['dds_transport'] = 'one in-flight request; commands delayed by at most one 2 ms exchange under normal load'
                    session['physics_timestep_s'] = float(env.model.opt.timestep)
                    session['control_exchanges'] = session['physics_steps'] = 0
                    while ((args.duration is None or env.data.time < args.duration-1e-9)
                           and not (scoring is not None and scoring.finished)):
                        cycle_start = time.perf_counter()
                        cycle_anchor = sonic.wall_anchor
                        pump(active_sonic=sonic)
                        if not teleop and .5 <= env.data.time < .52:
                            sonic.key('\n')
                        remainder += .02
                        nstep = int((remainder+1e-12)/env.model.opt.timestep)
                        remainder -= nstep*env.model.opt.timestep
                        exchange_s = physics_s = capture_s = 0.
                        for _ in range(nstep):
                            if scoring is not None and scoring.finished:
                                break
                            # DDS exchange/pacing and motor PD follow the original runner.
                            # SceneEnv.step retains magnets, ink and pedal mechanisms.
                            if cadence.due(env.data.time):
                                started = time.perf_counter()
                                exchange_anchor = sonic.wall_anchor
                                command = adapter.exchange()
                                if scoring is not None and sonic.teleop_status is not None:
                                    scoring.set_teleop_control_mode(sonic.teleop_status[5])
                                # Keep DDS at the controller's 500 Hz even when
                                # soft-body physics needs smaller substeps.
                                exchange_s += max(0., time.perf_counter()-started
                                                  -max(0., sonic.wall_anchor-exchange_anchor))
                                session['control_exchanges'] += 1
                            started = time.perf_counter()
                            adapter.apply_command(command)
                            env.step()
                            physics_s += time.perf_counter()-started
                            if scoring is not None:
                                capture_started = time.perf_counter()
                                scoring.capture_step()
                                capture_s += time.perf_counter()-capture_started
                            session['physics_steps'] += 1
                            if scoring is not None and scoring.finished:
                                break
                        record_timing(active_timings, 'dds_exchange_with_pacing', exchange_s)
                        record_timing(active_timings, 'physics_and_motor_pd', physics_s)
                        record_timing(active_timings, 'scoring_capture_step', capture_s)
                        if scoring is not None:
                            scoring_started = time.perf_counter()
                            scoring.tick()
                            record_timing(active_timings, 'task_scoring', time.perf_counter()-scoring_started)
                            if scoring.finished:
                                # No physics/motor command may run after a terminal
                                # score. Seal evidence only after SONIC is closed.
                                break
                        try:
                            adapter.check()
                        except RuntimeError as error:
                            if scoring is None:
                                raise
                            from g1_scoring_runtime import exception_reason
                            _, invalid = exception_reason(error)
                            if invalid:
                                raise
                            # A recognized physical failure follows the same
                            # frozen result path as observer-detected failure.
                            scoring.finish_exception(error)
                            break
                        if env.data.time-last_hand_record >= .1:
                            diagnostics_started = time.perf_counter()
                            from g1_pose_alignment import robot_posture
                            hand_record = adapter.hand_diagnostics()
                            hand_record['unix_s'] = time.time()
                            hand_record['mono_s'] = time.monotonic()
                            hand_record['posture'] = robot_posture(adapter)
                            hand_record['body'] = adapter.body_diagnostics()
                            hand_log.write(json.dumps(hand_record)+'\n')
                            last_hand_record = float(env.data.time)
                            record_timing(active_timings, 'hand_diagnostics',
                                          time.perf_counter()-diagnostics_started)
                        lag = time.monotonic()-(sonic.wall_anchor+env.data.time-sonic.sim_anchor)
                        record_timing(active_timings, 'control_cycle', max(0., time.perf_counter()-cycle_start
                                      -max(0., sonic.wall_anchor-cycle_anchor)))
                        session['max_physics_lag_s'] = max(session.get('max_physics_lag_s', 0), lag)
                        if lag > .25:
                            error = RuntimeError('MuJoCo physics is over 250 ms behind SONIC; simulation stopped '
                                               f'(last cycle: physics {physics_s*1000:.1f} ms, '
                                               f'DDS/pacing {exchange_s*1000:.1f} ms, '
                                               f'capture {capture_s*1000:.1f} ms, '
                                               f'scoring tick {active_timings.get("task_scoring", {}).get("last_s", 0)*1000:.1f} ms, '
                                               f'data {active_timings.get("data_publish", {}).get("last_s", 0)*1000:.1f} ms, '
                                               f'UI {active_timings.get("viewer", {}).get("last_s", 0)*1000:.1f} ms; '
                                               f'{nstep} physics steps at {env.model.opt.timestep*1000:g} ms, '
                                               'SONIC I/O 500 Hz)')
                            if scoring is None:
                                raise error
                            # Stop at the same strict deadline, but keep the
                            # operator window and save/reset buttons available.
                            # This is a system-invalid attempt, never task failure.
                            session['error'] = report['error'] = str(error)
                            scoring.finish_exception(error)
                            print('实时同步超时，已停止控制；保留现场供保存或重置。', flush=True)
                            break
                    ended_by_scoring = scoring is not None and scoring.finished
                    session['status'] = 'scoring_complete' if ended_by_scoring else 'duration_complete'
                    if scoring is not None:
                        session['scoring'] = scoring.finish('duration_complete')
                    session['tracking_waits'] = sonic.tracking_waits
                    session['pose_pauses'] = sonic.pose_pauses
                    report['status'] = session['status']
                    if ended_by_scoring:
                        print('任务评测结束，停止控制后保存最终评分与轨迹。', flush=True)
                        holding_result = hold_terminal_result(ui, args.hold_on_completion, scoring)
                        scoring.mark_execution_frozen()
                        # Announce freeze before sealing; the independent
                        # collector keeps accepting Grip+A / Grip+B throughout.
                        pump('benchmark_finished')
                        sonic.close(keep_pico=holding_result)
                        session['realtime_cpu'] = realtime_cpu.end()
                        session['realtime_gc'] = realtime_gc.finish()
                        session['scoring'] = scoring.finalize()
                        result = session['scoring']
                        score = result.get('official_score')
                        score_text = f'{score:.2f} / 100' if score is not None else '存在未测指标，暂不可计算'
                        print(f'最终评分：{result.get("status")}；总分：{score_text}。', flush=True)
                        session['sim_time_s'] = report['sim_time_s'] = float(env.data.time)
                        report['scoring'] = result
                        from g1_motion_quality_io import atomic_json as save_report
                        save_report(args.output_dir/'teleop_report.json', report)
                        if holding_result:
                            hold_completed_scene(pump, scoring)
                    break
                except SceneReset:
                    session.setdefault('reset_trigger', 'keyboard')
                    if session.get('status') == 'scoring_complete':
                        session['result_action'] = 'reset'
                    else:
                        session['status'] = 'reset'
                    if scoring is not None:
                        session['scoring'] = scoring.finish('manual_reset')
                    session['tracking_waits'] = sonic.tracking_waits if sonic else []
                    session['pose_pauses'] = sonic.pose_pauses if sonic else []
                    status = 'resetting'
                    report['status'] = 'resetting'
                    pump()
                    print('Resetting task with a fresh spatial sample and restarting SONIC/PICO.'
                          if args.spatial_randomization else
                          'Resetting authored task state and restarting SONIC/PICO.', flush=True)
                except (TeleopStopped, KeyboardInterrupt):
                    if scoring is not None:
                        session['scoring'] = scoring.finish('user_stop')
                    raise
                except BaseException as exc:
                    if scoring is not None:
                        session['scoring'] = scoring.finish_exception(exc)
                    raise
                finally:
                    try:
                        if hand_log:
                            hand_log.close()
                            hand_log = None
                        if sonic:
                            session.setdefault('status', 'interrupted')
                            session['sim_time_s'] = float(env.data.time)
                            session['tracking_waits'] = sonic.tracking_waits
                            session['pose_pauses'] = sonic.pose_pauses
                            sonic.close()
                            sonic = None
                    finally:
                        try:
                            session['realtime_cpu'] = realtime_cpu.end()
                        finally:
                            # Restore process GC even if a shutdown helper fails.
                            session['realtime_gc'] = realtime_gc.finish()
                    if scoring is not None and scoring.finished:
                        session['scoring'] = scoring.finalize()
        pump('stopped')
        if mujoco_renderer:
            mujoco_renderer.process.wait(timeout=10)
            if mujoco_renderer.process.returncode:
                raise RuntimeError('MuJoCo camera renderer failed; see mujoco_cameras.log')
        # Let the renderer flush its final frame and write its verification report.
        if renderer:
            try:
                renderer.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                raise TimeoutError('Isaac did not finish its final frame within 10 seconds; see isaac.log')
            if renderer.process.poll() not in (None, 0):
                raise RuntimeError(f'Isaac renderer failed ({renderer.process.returncode}); see isaac.log')
        print(f'Finished: {report["status"]}; logs: {args.output_dir}', flush=True)
    except (TeleopStopped, KeyboardInterrupt) as exc:
        if report.get('status') != 'scoring_complete':
            report['status'] = 'stopped'
        report['stop_reason'] = str(exc)
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        if env:
            np.savez_compressed(args.output_dir/'failure_physics.npz', qpos=env.data.qpos,
                                qvel=env.data.qvel, ctrl=env.data.ctrl, time=env.data.time)
        raise
    finally:
        if scoring is not None:
            if not scoring.finished:
                if report['status'] == 'failed':
                    scoring.finish_exception(RuntimeError(report.get('error', 'system error')))
                else:
                    scoring.finish('user_stop')
            report['scoring'] = scoring.finalize()
        if scoring_panel is not None:
            try:
                scoring_panel.close()
                report['scoring_panel_diagnostics'] = scoring_panel.diagnostics
            except Exception as exc:
                report['scoring_panel_error'] = str(exc)
        if mujoco_renderer and env:
            try:
                mujoco_renderer.send(env, epoch, 'stopped', sequence)
            except OSError:
                pass
        if renderer and env:
            try:
                renderer.send(env, epoch, 'stopped' if report['status'] != 'failed' else 'failed', sequence)
            except OSError:
                pass
        if data:
            try:
                data.sample(epoch, 'stopped' if report['status'] != 'failed' else 'failed', teleop, sequence=sequence)
                time.sleep(.05)
            except (OSError, RuntimeError):
                pass
        if sonic:
            sonic.close()
        if renderer:
            report['render_transport_drops'] = renderer.dropped
            report['renderer_diagnostics'] = renderer.diagnostics
            report['returned_rgb_groups'] = renderer.returned_images.groups if renderer.returned_images else 0
            renderer.close()
        if mujoco_renderer:
            report['mujoco_camera_diagnostics'] = mujoco_renderer.diagnostics
            report['returned_mujoco_rgb_groups'] = mujoco_renderer.returned_images.groups
            mujoco_renderer.close()
        if data:
            report['tactile_transport_drops'] = data.dropped
            data.close()
        if ui:
            report['mujoco_viewer_draws'] = ui.draws
            ui.close()
        if env:
            report['sim_time_s'] = float(env.data.time)
            if adapter is not None:
                report['hands'] = adapter.hand_diagnostics()
                np.savez_compressed(args.output_dir/'final_physics.npz', qpos=env.data.qpos,
                                    qvel=env.data.qvel, ctrl=env.data.ctrl, time=env.data.time,
                                    last_command=adapter.last_command if adapter.last_command is not None else np.empty(0))
            env.close()
        if deferred_recording is not None:
            from g1_scene_recording import seal_run
            report['deferred_render_complete'] = str(seal_run(
                deferred_recording[0], deferred_recording[1], report['status']))
        (args.output_dir/'teleop_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
