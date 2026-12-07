"""Actual RTX detail views and optional independent native PhysX smoke.

All images are task initial states or a force-opened drawer display. They do not
claim that a robot completed the manipulation tasks. Native physics is tested
separately and never writes changes back to the authored USD or Blender master.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--scenes', nargs='+', choices=['office', 'retail', 'factory'],
                    default=['office', 'retail', 'factory'])
parser.add_argument('--output-dir', type=Path,
                    default=ROOT/'artifacts/task_expansion_20261121')
parser.add_argument('--native-smoke', action='store_true')
parser.add_argument('--native-only', action='store_true')
parser.add_argument('--native-seconds', type=float, default=1.)
parser.add_argument('--factory-wheel-brakes', action='store_true',
                    help='Test torque-limited zero-velocity drives in memory; never save USD')
args = parser.parse_args()
if args.native_seconds <= 0:
    parser.error('--native-seconds must be positive')
args.output_dir.mkdir(parents=True, exist_ok=True)
os.environ['OMNI_KIT_ACCEPT_EULA'] = 'YES'

from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'renderer': 'RayTracedLighting',
                     'width': 1400, 'height': 1000,
                     'extra_args': ['--/app/useFabricSceneDelegate=false']})
import carb
import mujoco
import numpy as np
import omni.usd
import omni.kit.renderer_capture
from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf
from humanoidbench.dual_engine import DualEngine

settings = carb.settings.get_settings()
settings.set('/app/viewport/grid/enabled', False)
settings.set('/rtx/background/source/type', 2)
settings.set('/rtx/background/source/color', [.65, .65, .65])


def wait(coroutine):
    future = asyncio.ensure_future(coroutine)
    while not future.done():
        app.update()
    return future.result()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_open(scene, name):
    wait(omni.usd.get_context().open_stage_async(str(ROOT/'isaac_assets'/scene/name)))
    stage = omni.usd.get_context().get_stage()
    for prim in stage.Traverse():
        if prim.GetTypeName() == 'Xform' and any(
                text in prim.GetName().lower() for text in ['ceiling', 'roof_beam']):
            UsdGeom.Imageable(prim).MakeInvisible()
    looks = json.loads((ROOT/'isaac_assets/source_looks.json').read_text())[scene]
    calibration = looks.get('render_calibration', {}).get('isaac', {})
    if calibration.get('ocio_config'):
        config = (ROOT/calibration['ocio_config']).with_name('isaac_agx.ocio')
        settings.set('/rtx/post/tonemap/ocio/cfgFilePath', str(config))
        settings.set('/rtx/post/tonemap/ocio/currentDisplay', 'sRGB')
        settings.set('/rtx/post/tonemap/ocio/currentView', looks['view']['transform'])
        settings.set('/rtx/post/tonemap/ocio/currentLook', '')
        settings.set('/rtx/post/tonemap/ocio/enabled', True)
    return stage


def capture(engine, name, eye, target, *, lens=38):
    engine.sync()
    stage = engine.stage
    viewport = get_active_viewport()
    viewport.camera_path = '/World/Camera'
    viewport.resolution = (1400, 1000)
    camera = UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'))
    camera.GetFocalLengthAttr().Set(lens)
    camera.GetHorizontalApertureAttr().Set(36.)
    camera.GetVerticalApertureAttr().Set(36./1.4)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(.01, 100))
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    UsdGeom.Xformable(camera.GetPrim()).GetOrderedXformOps()[0].Set(transform)
    for _ in range(60):
        app.update()
    path = args.output_dir/(name+'_isaac.png')
    request = capture_viewport_to_file(viewport, str(path))
    wait(request.wait_for_result(completion_frames=6))
    omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture()
    error = engine.pose_error()
    assert error['position_m'] < 1e-6 and error['rotation_rad'] < 1e-5, error
    print('RTX_RENDERED', name, error, flush=True)
    scene = engine.env.scene
    return {'image': str(path.relative_to(ROOT)), 'scene': scene,
            'physics': 'MuJoCo poses mirrored to render-only Isaac RTX stage',
            'scope': 'task initial/display state; no robot policy execution',
            'sim_time_s': float(engine.env.data.time), 'pose_error': error,
            'camera': {'eye': eye, 'target': target, 'lens_mm': lens},
            'source_blend_sha256': digest(ROOT/'source/blender_master'/f'{scene}.blend'),
            'dual_render_sha256': digest(ROOT/'isaac_assets'/scene/'dual_render.usdc'),
            'image_sha256': digest(path)}


def force_steps(env, seconds, force=0.):
    drawer = env.task['goals']['drawer_extract']['drawer']
    joint = int(env.model.body_jntadr[env.model.body(drawer).id])
    dof = int(env.model.jnt_dofadr[joint])
    for _ in range(round(seconds/env.model.opt.timestep)):
        env.data.qfrc_applied[:] = 0
        env.data.qfrc_applied[dof] = force
        env.step()
    env.data.qfrc_applied[:] = 0


def render_scene(scene):
    stage = stage_open(scene, 'dual_render.usdc')
    task = {'office': 'O11', 'retail': 'R11', 'factory': 'I11'}[scene]
    engine = DualEngine(scene, stage, robot=False, task=task)
    rows = []
    try:
        if scene == 'office':
            prop = engine.env.task['goals']['drawer_extract']['object']
            initial_prop_position = engine.env.data.xpos[engine.env.model.body(prop).id].copy()
            force_steps(engine.env, 1.)
            rows.append(capture(engine, 'office_O11_closed', [1.9, 2.8, 1.9], [.55, 3.55, .65], lens=40))
            rows[-1]['stapler_initial_world_position_m'] = initial_prop_position.tolist()
            rows[-1]['stapler_world_position_m'] = engine.env.data.xpos[engine.env.model.body(prop).id].tolist()
            force_steps(engine.env, 1.15, 3.)
            force_steps(engine.env, .6)
            rows.append(capture(engine, 'office_O11_force_open', [1.95, 3.05, 1.40], [.58, 3.55, .62], lens=34))
            rows[-1]['drawer_force_profile'] = {'settle_s': 1., 'open_force_n': 3., 'open_s': 1.15,
                                               'released_open_s': .6}
            drawer = engine.env.task['goals']['drawer_extract']['drawer']
            joint = int(engine.env.model.body_jntadr[engine.env.model.body(drawer).id])
            q = int(engine.env.model.jnt_qposadr[joint])
            rows[-1]['drawer_open_m'] = float(engine.env.data.qpos[q])
            rows[-1]['stapler_initial_world_position_m'] = initial_prop_position.tolist()
            rows[-1]['stapler_world_position_m'] = engine.env.data.xpos[engine.env.model.body(prop).id].tolist()
        elif scene == 'retail':
            engine.env.step(nstep=1000)
            rows.append(capture(engine, 'retail_R11_checkout', [2.90, .35, 1.95], [2.05, 1.44, 1.04], lens=42))
        else:
            engine.env.step(nstep=500)
            rows.append(capture(engine, 'factory_parts_table_and_cart', [5.5, .25, 4.3], [7.9, 1.9, .65], lens=34))
            rows.append(capture(engine, 'factory_six_sparse_bins', [7., 1.8, 2.65], [8.66, 1.8, .81], lens=36))
            rows.append(capture(engine, 'factory_matching_cart_bins', [5.35, 2.45, 1.1], [7., 2.45, .67], lens=34))
            rows.append(capture(engine, 'factory_station_door_context', [5., .2, 2.55], [8.75, 3.2, .85], lens=22))
        return rows
    finally:
        engine.close()


def native_smoke(scene):
    from isaacsim.core.api import SimulationContext
    from isaacsim.core.prims import RigidPrim
    stage = stage_open(scene, 'native.usdc')
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            api.CreateContactOffsetAttr(.0005)
            api.CreateRestOffsetAttr(0.)
    manifest = json.loads((ROOT/'isaac_assets'/scene/'authoring_manifest.json').read_text())
    experimental_brakes = []
    if scene == 'factory' and args.factory_wheel_brakes:
        for body in manifest['bodies']:
            if not body['id'].startswith('F32_cart_wheel_'):
                continue
            for joint in body['joints']:
                if joint['type'] != 'hinge':
                    continue
                limit = float(joint.get('frictionloss', 0))
                if limit <= 0:
                    continue
                prim = stage.GetPrimAtPath('/World/Joints/'+joint['name'])
                drive = UsdPhysics.DriveAPI.Apply(prim, 'angular')
                drive.CreateTypeAttr('force')
                drive.CreateStiffnessAttr(0.)
                drive.CreateDampingAttr(1.)
                drive.CreateTargetVelocityAttr(0.)
                drive.CreateMaxForceAttr(limit)
                experimental_brakes.append({'joint': joint['name'],
                                            'max_torque_nm': limit,
                                            'damping_nm_per_deg_s': 1.})
    factory_parts = sorted(body['id'] for body in manifest['bodies']
                           if body['id'].startswith('F31_part_')
                           and any(j['type'] == 'free' for j in body.get('joints', [])))
    names = {'office': ['O_desk_right_drawer', 'O_stapler'],
             'retail': ['R_scanner', 'R_barcode_box'],
             'factory': ['F32_cart', 'F32_bin', *factory_parts]}[scene]
    paths = ['/World/Bodies/'+name for name in names]
    for path in paths:
        assert stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI), path
    settings.set('/physics/updateToUsd', True)
    sim = SimulationContext(physics_dt=1/120, rendering_dt=1/60,
                            stage_units_in_meters=1, physics_prim_path='/World/PhysicsScene',
                            backend='numpy', device='cpu')
    try:
        sim.initialize_physics()
        sim.play()
        bodies = RigidPrim(prim_paths_expr=paths, name='new_task_smoke_'+scene,
                           reset_xform_properties=True)
        bodies.initialize()
        actual_paths = list(bodies.prim_paths)
        start_position, start_orientation = (value.copy() for value in bodies.get_world_poses())
        receiver_initial = None
        if scene == 'factory':
            from tools.validate_factory_receiver_seating_20261121 import measure_native

            def receiver_poses(positions, quaternions):
                return {path.rsplit('/', 1)[-1]: {
                            'position': positions[index].tolist(),
                            'quaternion_wxyz': quaternions[index].tolist()}
                        for index, path in enumerate(actual_paths)
                        if path.rsplit('/', 1)[-1] in ('F32_cart', 'F32_bin')}

            receiver_initial = measure_native(stage, receiver_poses(start_position, start_orientation))
        steps = round(args.native_seconds*120)
        maximum_sampled_displacement = np.zeros(len(actual_paths))
        for step in range(steps):
            sim.step(render=False)
            if (step+1) % 12 == 0 or step+1 == steps:
                sampled_position, _ = bodies.get_world_poses()
                maximum_sampled_displacement = np.maximum(maximum_sampled_displacement,
                    np.linalg.norm(sampled_position-start_position, axis=1))
        position, orientation = bodies.get_world_poses()
        velocities = bodies.get_velocities()
        finite = bool(np.isfinite(position).all() and np.isfinite(orientation).all()
                      and np.isfinite(velocities).all())
        rows = {}
        for index, path in enumerate(actual_paths):
            quaternion_dot = float(np.clip(abs(orientation[index] @ start_orientation[index]), 0, 1))
            rows[path.rsplit('/', 1)[-1]] = {
                'initial_position_m': start_position[index].tolist(),
                'final_position_m': position[index].tolist(),
                'displacement_m': float(np.linalg.norm(position[index]-start_position[index])),
                'maximum_sampled_displacement_m': float(maximum_sampled_displacement[index]),
                'rotation_rad': float(2*np.arccos(quaternion_dot)),
                'linear_speed_m_s': float(np.linalg.norm(velocities[index, :3])),
                'angular_speed_rad_s': float(np.linalg.norm(velocities[index, 3:])),
            }
        maximum = max(row['displacement_m'] for row in rows.values())
        report = {'scene': scene, 'physics': 'independent native Isaac PhysX',
                  'source_blend_sha256': manifest['source_sha256'],
                  'native_usdc_sha256': digest(ROOT/'isaac_assets'/scene/'native.usdc'),
                  'dt_s': 1/120, 'steps': steps, 'contact_offset_m': .0005,
                  'finite': finite, 'maximum_new_body_displacement_m': maximum,
                  'body_count': len(rows),
                  'maximum_sampled_body_displacement_m': float(maximum_sampled_displacement.max()),
                  'position_sampling_interval_s': .1,
                  'settle_within_5mm': bool(finite and maximum < .005),
                  'settle_within_25mm': bool(finite and maximum < .025), 'bodies': rows,
                  'experimental_in_memory_brakes': experimental_brakes,
                  'scope': f'{args.native_seconds:g}-second passive smoke; source USD remains unchanged'}
        if scene == 'factory':
            receiver_final = measure_native(stage, receiver_poses(position, orientation))
            report['receiver_seating_visual_initial'] = receiver_initial
            report['receiver_seating_visual_after_simulation'] = receiver_final
            if steps == 600:
                seating_path = args.output_dir/'factory/receiver_seating_validation.json'
                seating = json.loads(seating_path.read_text())
                assert seating['source_sha256'] == manifest['source_sha256'], 'Stale MuJoCo receiver-seating proof'
                prior_native_hash = seating.get('native_sha256')
                if prior_native_hash != report['native_usdc_sha256']:
                    seating['native_hash_before_final_native_measurements'] = prior_native_hash
                # Both native states are freshly measured here after final
                # material restoration; earlier CPU native measurements are
                # replaced while the source-bound MuJoCo states are retained.
                seating['native_sha256'] = report['native_usdc_sha256']
                seating.update(native_initial=receiver_initial, native_after5s=receiver_final,
                               native_physics_steps=steps, native_physics_dt_s=1/120,
                               native_pose_method='Actual independent PhysX RigidPrim world poses; no stage pose writes')
                seating['all_passed'] = all(seating[name]['all_passed'] for name in
                    ['mujoco_initial', 'mujoco_after5s', 'native_initial', 'native_after5s'])
                seating.pop('pending', None)
                for folder in [args.output_dir/'factory', ROOT/'artifacts/receiver_support_drawer_gap_20261121/factory']:
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder/'receiver_seating_validation.json').write_text(json.dumps(seating, indent=2)+'\n')
        print('NATIVE_SMOKE', scene, report['settle_within_25mm'], maximum, flush=True)
        return report
    finally:
        sim.stop()
        SimulationContext.clear_instance()
        app.update()


def preserved_rows(filename):
    path = args.output_dir/filename
    rows = json.loads(path.read_text()) if path.exists() else []
    return [row for row in rows if row['scene'] not in args.scenes]


render_report = preserved_rows('isaac_rtx_validation.json')
physics_report = preserved_rows('native_physx_smoke.json')
try:
    if not args.native_only:
        for scene in args.scenes:
            render_report.extend(render_scene(scene))
            (args.output_dir/'isaac_rtx_validation.json').write_text(json.dumps(render_report, indent=2)+'\n')
    if args.native_smoke or args.native_only:
        for scene in args.scenes:
            physics_report.append(native_smoke(scene))
            (args.output_dir/'native_physx_smoke.json').write_text(json.dumps(physics_report, indent=2)+'\n')
finally:
    app.close()
