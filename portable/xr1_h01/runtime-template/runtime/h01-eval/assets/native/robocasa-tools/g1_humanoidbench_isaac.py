"""Isaac RTX mirror: consumes MuJoCo snapshots, never steps PhysX."""
import argparse
import asyncio
from collections import deque
import io
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

from g1_scene_appearance import add_appearance_argument, apply_mujoco as apply_scene_appearance


class CameraLatencyProfiler:
    """Bounded, best-effort diagnostics; never changes camera timestamps or policy.

    Each completed image group contributes to online totals and a 512-frame
    percentile window. JSONL is emitted for the first group and at most once
    per second. Disk/JSON work is outside all measured renderer stages.
    """
    def __init__(self, output_dir, *, clock=time.monotonic, wall_clock=time.time):
        self.path = Path(output_dir)/'isaac_camera_latency.jsonl'
        self.clock, self.wall_clock = clock, wall_clock
        self.last_emit = -float('inf')
        self.samples = deque(maxlen=512)
        self.recent_frames = deque(maxlen=8)
        self.totals = {}
        self.image_groups = self.log_errors = self.log_writes = 0
        self.log_io_last_ms = self.log_io_total_ms = self.log_io_max_ms = 0.

    @staticmethod
    def _percentile(values, fraction):
        values = sorted(values)
        if not values:
            return None
        position = (len(values)-1)*fraction
        lo = int(position)
        return values[lo]+(values[min(lo+1, len(values)-1)]-values[lo])*(position-lo)

    def summary(self, *, recent=False):
        windows = {}
        for key, total in self.totals.items():
            values = [row[key] for row in self.samples if key in row]
            windows[key] = dict(count=total['count'], mean=total['sum']/total['count'],
                                min=total['min'], max=total['max'],
                                rolling_count=len(values),
                                rolling_p50=self._percentile(values, .5),
                                rolling_p95=self._percentile(values, .95))
        result = dict(schema_version=1, image_groups=self.image_groups,
                      percentile_scope='latest completed image groups, bounded at 512',
                      timings_ms=windows, log_writes=self.log_writes,
                      log_errors=self.log_errors, log_io_last_ms=self.log_io_last_ms,
                      log_io_total_ms=self.log_io_total_ms,
                      log_io_max_ms=self.log_io_max_ms)
        if recent:
            result['recent_frames'] = list(self.recent_frames)
        return result

    def record(self, frame):
        self.image_groups += 1
        # Store only finite measurements, so diagnostics cannot poison reports.
        measurements = {key: float(value) for key, value in frame['timings_ms'].items()
                        if isinstance(value, (int, float)) and math.isfinite(value)}
        self.samples.append(measurements)
        self.recent_frames.append(frame)
        for key, value in measurements.items():
            total = self.totals.setdefault(key, dict(count=0, sum=0., min=value, max=value))
            total['count'] += 1
            total['sum'] += value
            total['min'], total['max'] = min(total['min'], value), max(total['max'], value)
        now = self.clock()
        if now-self.last_emit < 1.:
            return
        self.last_emit = now
        io_started = self.clock()
        try:
            row = dict(event='isaac_camera_latency', emitted_unix_s=self.wall_clock(),
                       frame=frame, summary=self.summary())
            with self.path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n')
            self.log_writes += 1
        except Exception as exc:
            self.log_errors += 1
            if self.log_errors == 1:
                try:
                    print(f'Camera latency log unavailable (rendering continues): {exc}', flush=True)
                except Exception:
                    pass
        finally:
            elapsed = (self.clock()-io_started)*1000
            self.log_io_last_ms = elapsed
            self.log_io_total_ms += elapsed
            self.log_io_max_ms = max(self.log_io_max_ms, elapsed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--humanoidbench-root', type=Path, required=True)
    p.add_argument('--scene', required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--factory-background-physics', choices=('task_selective', 'fixed', 'full'), default='task_selective')
    p.add_argument('--state-fd', type=int)
    p.add_argument('--path-map', type=Path, help='Immutable recording source relocation; offline only')
    p.add_argument('--offline-plan', type=Path, help='Render a sealed dataset plan sequentially, without live sockets or physics steps')
    p.add_argument('--camera-fd', type=int)
    p.add_argument('--return-images-fd', type=int, help='JPEG groups returned to the MuJoCo preview')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--render-hz', type=float, default=30)
    p.add_argument('--capture-camera-fps', type=float, default=20)
    p.add_argument('--capture-wrist-cameras', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--headless', action='store_true')
    add_appearance_argument(p)
    args = p.parse_args()
    if args.offline_plan is None and args.state_fd is None:
        p.error('--state-fd is required for live rendering')
    if args.offline_plan is not None and any(value is not None for value in
                                             (args.state_fd, args.camera_fd, args.return_images_fd)):
        p.error('--offline-plan cannot use live state/image sockets')
    path_mapper = None
    runtime_paths = None
    if args.path_map:
        if not args.offline_plan:
            p.error('--path-map requires --offline-plan')
        from g1_render_paths import load_path_map, install_runtime
        from g1_scene_recording import load_manifest
        path_mapper = load_path_map(args.path_map)
        initial_plan = json.loads(args.offline_plan.read_text())
        if initial_plan.get('path_map_sha256') != path_mapper.sha256:
            raise ValueError('Path mapping changed after episode preflight')
        original_manifest = load_manifest(initial_plan['manifest_path'], expected_sha256=initial_plan['manifest_sha256'], path_map=path_mapper)
        args.humanoidbench_root = path_mapper.resolve(original_manifest['humanoidbench_root'])
        runtime_paths = install_runtime(path_mapper, original_manifest, work_dir=args.output_dir/'runtime')
    sys.path.insert(0, str(args.humanoidbench_root))
    os.environ['OMNI_KIT_ACCEPT_EULA'] = 'YES'
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'renderer': 'RayTracedLighting',
                         'width': 1200, 'height': 900,
                         'extra_args': ['--/app/useFabricSceneDelegate=false']})
    import carb
    import numpy as np
    import omni.usd
    import omni.timeline
    import omni.replicator.core as rep
    import omni.kit.renderer_capture
    from pxr import Gf, UsdGeom
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
    from humanoidbench.dual_engine import DualEngine
    from g1_humanoidbench_tasks import configure, apply_usd_model_overrides
    from humanoidbench.execution.camera import choose, ignore_robot_for_rays
    from g1_humanoidbench_bridge import decode_state, recv_latest
    from g1_humanoidbench_stream import send_images
    from g1_humanoidbench_cameras import (camera_rigs, world_camera, capture_isaac_rgb,
                                         CameraFrameUnavailable, camera_fovy, camera_up)
    from g1_humanoidbench_camera_mounts import CONFIG, attach_camera_mounts, attach_usd_camera_mounts
    from g1_scene_appearance_usd import apply_usd as apply_usd_scene_appearance
    from PIL import Image

    state = socket.socket(fileno=args.state_fd) if args.state_fd is not None else None
    camera_socket = socket.socket(fileno=args.camera_fd) if args.camera_fd is not None else None
    return_socket = socket.socket(fileno=args.return_images_fd) if args.return_images_fd is not None else None
    for stream in (camera_socket, return_socket):
        if stream:
            stream.settimeout(2)
    engine = None
    products, annotators = [], {}
    frames, image_groups, max_error, max_rotation_error = 0, 0, 0., 0.
    timeline = omni.timeline.get_timeline_interface()
    report = {'physics': 'MuJoCo', 'renderer': 'Isaac Sim RTX', 'physx_steps': 0, 'headless': True,
              'scene': args.scene, 'task': args.task, 'status': 'failed'}
    camera_latency = CameraLatencyProfiler(args.output_dir)

    def wait(coro):
        task = asyncio.ensure_future(coro)
        while not task.done():
            app.update()
        return task.result()

    def reply(**values):
        if state is None:
            return
        try:
            state.send(json.dumps(values).encode(), socket.MSG_DONTWAIT)
        except BlockingIOError:
            pass

    try:
        settings = carb.settings.get_settings()
        for key in ('/app/asyncRendering', '/omni/replicator/asyncRendering',
                    '/exts/isaacsim.core.throttling/enable_async', '/app/viewport/grid/enabled'):
            settings.set(key, False)
        settings.set('/omni/replicator/captureOnPlay', False)
        stage_source = args.humanoidbench_root/'isaac_assets'/args.scene/'dual_render.usdc'
        if path_mapper is not None:
            from g1_render_paths import prepare_usd_stage
            relocated_usd = prepare_usd_stage(stage_source, args.output_dir/'runtime', path_mapper)
            stage_source = Path(relocated_usd['stage_path'])
            report['relocated_usd'] = relocated_usd
            report['runtime_paths'] = runtime_paths
        wait(omni.usd.get_context().open_stage_async(str(stage_source)))
        timeline.stop()
        stage = omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        if path_mapper is not None:
            import humanoidbench.dual_engine as dual_module
            with path_mapper.dual_engine_paths(dual_module):
                engine = DualEngine(args.scene, stage, robot=True, task=args.task)
        else:
            engine = DualEngine(args.scene, stage, robot=True, task=args.task)
        env = engine.env
        configure(env, factory_background_physics=args.factory_background_physics)
        attach_camera_mounts(env, appearance_profile=getattr(args, 'appearance_profile', 'original'))
        report['scene_appearance'] = apply_scene_appearance(
            env, getattr(args, 'appearance_profile', 'original'))
        apply_usd_model_overrides(engine)
        attach_usd_camera_mounts(stage, env.model)
        report['scene_appearance_usd'] = apply_usd_scene_appearance(
            stage, args.scene, getattr(args, 'appearance_profile', 'original'))
        from g1_humanoidbench_visibility import hide_usd_floor_slab
        report['hidden_floor_visuals'] = hide_usd_floor_slab(stage, args.scene)
        report['wrist_camera_profile'] = env.wrist_camera_profile
        report['physics_profile'] = env.task.get('physics_profile', {'factory_background_physics': 'not_applicable'})
        if args.offline_plan:
            from g1_scene_recording import load_manifest, validate_manifest
            offline_plan = json.loads(args.offline_plan.read_text())
            offline_manifest = load_manifest(offline_plan['manifest_path'],
                                             expected_sha256=offline_plan['manifest_sha256'], verify_files=True, path_map=path_mapper)
            # Compare the initialized model before render-only ray-mask edits.
            validate_manifest(offline_manifest, env=env, verify_files=False)
        ignore_robot_for_rays(env)  # Only the render mirror's ray masks change.
        # DualEngine already checks source hashes and rejects all physics schemas.
        # Only sync() is used. Its step(), reset() and enable_wbc() are never called.
        ceilings = []
        for prim in stage.Traverse():
            if prim.GetTypeName() == 'Xform' and any(t in prim.GetName().lower() for t in ('ceiling', 'roof_beam')):
                ceilings.append(UsdGeom.Imageable(prim))
        for c in ceilings:
            c.MakeInvisible()
        looks = json.loads((args.humanoidbench_root/'isaac_assets/source_looks.json').read_text())[args.scene]
        calibration = looks.get('render_calibration', {}).get('isaac', {})
        if calibration.get('ocio_config'):
            cfg = (args.humanoidbench_root/calibration['ocio_config']).with_name('isaac_agx.ocio')
            settings.set('/rtx/post/tonemap/ocio/cfgFilePath', str(cfg))
            settings.set('/rtx/post/tonemap/ocio/currentDisplay', 'sRGB')
            settings.set('/rtx/post/tonemap/ocio/currentView', looks['view']['transform'])
            settings.set('/rtx/post/tonemap/ocio/currentLook', '')
            settings.set('/rtx/post/tonemap/ocio/enabled', True)
        viewport = get_active_viewport()
        viewport.camera_path = '/World/Camera'
        viewport.resolution = (1200, 900)
        camera_mode = ['follow']
        follow_camera = {'updated': -float('inf')}
        metadata, rigs = {}, {}
        specs = camera_rigs(args.capture_wrist_cameras)
        if (camera_socket or return_socket or args.offline_plan) and args.capture_camera_fps:
            for name, (body, eye, direction) in specs.items():
                path = '/World/TeleopCameras/'+name
                cam = UsdGeom.Camera.Define(stage, path)
                cam.CreateClippingRangeAttr().Set(Gf.Vec2f(.01, 1000))
                focal_length = 18./(2*np.tan(np.radians(camera_fovy(name))/2))
                cam.CreateFocalLengthAttr().Set(float(focal_length))
                cam.CreateHorizontalApertureAttr().Set(24.)
                cam.CreateVerticalApertureAttr().Set(18.)
                op = cam.AddTransformOp()
                rigs[name] = (specs[name], op)
                product = rep.create.render_product(path, (640, 480))
                products.append(product)
                rgb = rep.AnnotatorRegistry.get_annotator('rgb')
                rgb.attach([product])
                annotators[name] = rgb
                metadata[name] = {'renderer': 'Isaac Sim RTX', 'usd_camera': path, 'parent_body': body,
                                  'position_in_parent_m': eye, 'forward_in_parent': direction,
                                  'up_in_parent': camera_up(name), 'resolution': [640, 480],
                                  'horizontal_aperture_mm': 24., 'vertical_aperture_mm': 18.,
                                  'focal_length_mm': float(focal_length), 'fovy_deg': float(camera_fovy(name)),
                                  'requested_fps': args.capture_camera_fps,
                                  'calibration': 'nominal virtual rig; not measured hardware calibration'}
                if name.endswith('_wrist'):
                    metadata[name]['hardware_reference'] = {
                        'profile': CONFIG['profile'], 'source_commit': CONFIG['source_commit'],
                        'device': CONFIG['device'], 'optical_model': CONFIG['optical_model'],
                        'alignment_method': CONFIG['alignment_method']}
            (args.output_dir/'capture_cameras.json').write_text(json.dumps(metadata, indent=2))

        def transform(op, eye, target, up=(0, 0, 1)):
            op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)),
                                         Gf.Vec3d(*map(float, target)),
                                         Gf.Vec3d(*map(float, up))).GetInverse())

        def update_cameras():
            d = env.data
            for rig, op in rigs.values():
                eye, forward, up = world_camera(env.model, d, rig)
                transform(op, eye, eye+forward, up)
            if camera_mode[0] != 'source':
                op = UsdGeom.Xformable(stage.GetPrimAtPath('/World/Camera')).GetOrderedXformOps()[0]
                if camera_mode[0] == 'follow':
                    body = env.model.body('g1_pelvis').id
                    target = d.xpos[body]+np.array([0, 0, .15])
                    if time.monotonic()-follow_camera['updated'] > .25:
                        try:
                            eye, target = choose(env)
                        except RuntimeError:
                            eye = target+np.array([.1, .1, 2.])
                        follow_camera.update(updated=time.monotonic(), eye=eye, target=target)
                    transform(op, follow_camera['eye'], follow_camera['target'])
                else:
                    x, y = env.size[:2]
                    target = np.array([x/2, y/2, .4])
                    transform(op, target+[2, -max(x, y)*.55, max(x, y)*1.9], target)

        if args.offline_plan:
            from render_g1_deferred_dataset import render_in_isaac
            offline_report = render_in_isaac(
                args.offline_plan, env=env, engine=engine, app=app,
                decode_state=decode_state, update_cameras=update_cameras,
                capture=lambda: capture_isaac_rgb(rep.orchestrator, timeline, annotators),
                metadata=metadata, frame_unavailable=(CameraFrameUnavailable,))
            report.update(status='ok', mode='offline_dataset', physics_steps=0,
                          image_groups=offline_report['total_frames'],
                          offline_render_report=str(args.output_dir/'render_report.json'),
                          timeline_stopped=not timeline.is_playing())
            return

        initial_raw = recv_latest(state)
        if initial_raw:
            decode_state(initial_raw, env)
            engine.sync()
            update_cameras()
        for _ in range(30):
            app.update()
        ready_sent = not annotators
        if ready_sent:
            reply(ready=True)
        last_meta = None
        last_capture = -float('inf')
        last_state_wall = time.monotonic()
        last_frame = -1
        empty_attempts = 0
        camera_error_since = None
        camera_error = None
        last_status_write = -float('inf')
        last_source_received_unix_s = None
        last_sync_done_unix_s = None
        last_source_age_at_receive_ms = None
        while app.is_running():
            started = time.monotonic()
            stage_started = time.perf_counter()
            raw = recv_latest(state)
            received_unix_s = time.time()
            timings_ms = {'recv_latest_ms': (time.perf_counter()-stage_started)*1000,
                          'decode_ms': 0., 'engine_sync_ms': 0.,
                          'update_cameras_ms': 0., 'pose_error_ms': 0.}
            if raw:
                stage_started = time.perf_counter()
                last_meta = decode_state(raw, env)
                timings_ms['decode_ms'] = (time.perf_counter()-stage_started)*1000
                last_source_received_unix_s = received_unix_s
                last_source_age_at_receive_ms = (received_unix_s-last_meta['source_unix_s'])*1000
                last_state_wall = started
                stage_started = time.perf_counter()
                engine.sync()
                timings_ms['engine_sync_ms'] = (time.perf_counter()-stage_started)*1000
                last_sync_done_unix_s = time.time()
                stage_started = time.perf_counter()
                update_cameras()
                timings_ms['update_cameras_ms'] = (time.perf_counter()-stage_started)*1000
            timings_ms['recv_decode_ms'] = timings_ms['recv_latest_ms']+timings_ms['decode_ms']
            timeout = 180 if last_meta and last_meta['status'] in ('waiting', 'resetting') else 5
            if started-last_state_wall > timeout:
                raise RuntimeError(f'MuJoCo state publisher stopped for {timeout} seconds')
            if timeline.is_playing():
                timeline.stop()
                raise RuntimeError('Isaac timeline Play is disabled: MuJoCo owns physics')
            stage_started = time.perf_counter()
            app.update()
            timings_ms['app_update_ms'] = (time.perf_counter()-stage_started)*1000
            frames += 1
            if last_meta and (frames == 1 or frames % 100 == 0):
                stage_started = time.perf_counter()
                error = engine.pose_error()
                timings_ms['pose_error_ms'] = (time.perf_counter()-stage_started)*1000
                max_error = max(max_error, error['position_m'])
                max_rotation_error = max(max_rotation_error, error['rotation_rad'])
                if max_error > 1e-5 or max_rotation_error > 1e-5:
                    raise RuntimeError('MuJoCo/USD pose mismatch exceeds 1e-5 m/rad')
            if last_meta and annotators and last_meta['status'] in ('waiting', 'running', 'pose_paused', 'tracking_wait', 'benchmark_finished'):
                if last_meta['sequence'] != last_frame and started-last_capture >= 1/args.capture_camera_fps:
                    images = {}
                    stage_started = time.perf_counter()
                    capture_started_unix_s = time.time()
                    try:
                        rgbs = capture_isaac_rgb(rep.orchestrator, timeline, annotators)
                        camera_error_since = camera_error = None
                    except CameraFrameUnavailable as exc:
                        empty_attempts += 1
                        camera_error = str(exc)
                        if camera_error_since is None:
                            camera_error_since = time.monotonic()
                        if time.monotonic()-camera_error_since > 10:
                            raise RuntimeError(camera_error+'; no complete RGB group for 10 seconds')
                        rgbs = {}
                    finally:
                        timings_ms['capture_isaac_rgb_ms'] = (time.perf_counter()-stage_started)*1000
                        capture_done_unix_s = time.time()
                    stage_started = time.perf_counter()
                    for name, rgb in rgbs.items():
                        encoded = io.BytesIO()
                        Image.fromarray(rgb).save(encoded, format='JPEG', quality=85)
                        images[name] = encoded.getvalue()
                    timings_ms['jpeg_ms'] = (time.perf_counter()-stage_started)*1000
                    if len(images) == len(annotators):
                        renderer_ready_unix_s = time.time()
                        timings_ms.update(
                            source_age_at_receive_ms=last_source_age_at_receive_ms,
                            source_to_capture_done_ms=(capture_done_unix_s-last_meta['source_unix_s'])*1000,
                            source_to_renderer_ready_ms=(renderer_ready_unix_s-last_meta['source_unix_s'])*1000)
                        diagnostic = dict(source_received_unix_s=last_source_received_unix_s,
                                          sync_done_unix_s=last_sync_done_unix_s,
                                          capture_started_unix_s=capture_started_unix_s,
                                          capture_done_unix_s=capture_done_unix_s,
                                          renderer_ready_unix_s=renderer_ready_unix_s,
                                          state_received_this_iteration=bool(raw),
                                          timings_ms=timings_ms)
                        packet = dict(last_meta, camera_metadata=metadata,
                                      camera_latency=diagnostic)
                        timings_ms.update(preview_send_ms=0., dataset_send_ms=0.)
                        diagnostic.update(preview_send_done_unix_s=None,
                                          dataset_send_done_unix_s=None)
                        try:
                            if return_socket:
                                stage_started = time.perf_counter()
                                try:
                                    send_images(return_socket, packet, images)
                                    diagnostic['preview_send_done_unix_s'] = time.time()
                                finally:
                                    timings_ms['preview_send_ms'] = (time.perf_counter()-stage_started)*1000
                            if camera_socket:
                                stage_started = time.perf_counter()
                                try:
                                    send_images(camera_socket, packet, images)
                                    diagnostic['dataset_send_done_unix_s'] = time.time()
                                finally:
                                    timings_ms['dataset_send_ms'] = (time.perf_counter()-stage_started)*1000
                        finally:
                            # No source timestamp is replaced by these diagnostic clocks.
                            # This snapshot includes both sends; packets can only include
                            # stages completed before their own serialization.
                            sends_done_unix_s = time.time()
                            timings_ms['source_to_sends_done_ms'] = (sends_done_unix_s-last_meta['source_unix_s'])*1000
                            timings_ms['total_ms'] = (time.monotonic()-started)*1000
                            camera_latency.record(dict(
                                epoch=last_meta['epoch'], sequence=last_meta['sequence'],
                                status=last_meta['status'], source_sim_time=last_meta['sim_time'],
                                source_unix_s=last_meta['source_unix_s'],
                                sends_done_unix_s=sends_done_unix_s,
                                jpeg_bytes={name: len(jpeg) for name, jpeg in images.items()},
                                preview_enabled=return_socket is not None,
                                dataset_enabled=camera_socket is not None,
                                **diagnostic))
                        image_groups += 1
                        last_capture, last_frame = started, last_meta['sequence']
                        if not ready_sent:
                            for name, jpeg in images.items():
                                (args.output_dir/f'isaac_{name}_first.jpg').write_bytes(jpeg)
                            print('ISAAC_RGB_READY', {name: list(rgb.shape) for name, rgb in rgbs.items()}, flush=True)
                            reply(ready=True)
                            ready_sent = True
            if time.monotonic()-last_status_write >= 1:
                (args.output_dir/'isaac_camera_status.json').write_text(json.dumps({
                    'image_groups': image_groups, 'empty_capture_attempts': empty_attempts,
                    'last_camera_error': camera_error,
                    'sequence': last_meta['sequence'] if last_meta else None,
                    'camera_names': list(annotators), 'ready': ready_sent,
                    'camera_latency': camera_latency.summary()}, indent=2))
                last_status_write = time.monotonic()
            reply(heartbeat=True, sequence=last_meta['sequence'] if last_meta else -1,
                  image_groups=image_groups, pose_error_m=max_error)
            if last_meta and last_meta['status'] == 'stopped':
                cap = capture_viewport_to_file(viewport, str(args.output_dir/'isaac_last.png'))
                wait(cap.wait_for_result(completion_frames=2))
                omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture()
                break
            time.sleep(max(0, 1/args.render_hz-(time.monotonic()-started)))
        if engine and last_meta:
            final_error = engine.pose_error()
            max_error = max(max_error, final_error['position_m'])
            max_rotation_error = max(max_rotation_error, final_error['rotation_rad'])
            if max_error > 1e-5 or max_rotation_error > 1e-5:
                raise RuntimeError('Final MuJoCo/USD pose mismatch exceeds 1e-5 m/rad')
        report.update(status='ok', frames=frames, image_groups=image_groups,
                      capture_trigger='Replicator step with delta_time=0 and wait_for_render=True',
                      empty_capture_attempts=empty_attempts,
                      pose_sync_max_error_m=max_error, pose_sync_max_rotation_error_rad=max_rotation_error,
                      timeline_stopped=not timeline.is_playing())
    except BaseException as exc:
        report['error'] = str(exc)
        reply(error=str(exc))
        raise
    finally:
        report['camera_latency'] = camera_latency.summary(recent=True)
        (args.output_dir/'isaac_report.json').write_text(json.dumps(report, indent=2))
        if engine:
            engine.close()
        for product in products:
            product.destroy()
        if state:
            state.close()
        if camera_socket:
            camera_socket.close()
        if return_socket:
            return_socket.close()
        app.close()


if __name__ == '__main__':
    main()
