"""Native PhysX trial for the viewer's temporary bounded drawer servo.

No body poses are assigned, no USD is saved, and no robot policy is involved.
The scripted drive is restored to its original passive parameters after motion.
"""
import asyncio
import hashlib
import itertools
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/task_expansion_20261121/native_drawer_manual_servo.json'
SOURCE = ROOT/'isaac_assets/office/native.usdc'
source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
os.environ['OMNI_KIT_ACCEPT_EULA'] = 'YES'
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'renderer': 'RayTracedLighting',
                     'width': 1400, 'height': 1000,
                     'extra_args': ['--/app/useFabricSceneDelegate=false']})
print('DRAWER_TRIAL_APP_READY', flush=True)
import numpy as np
import omni.usd
from pxr import UsdPhysics, PhysxSchema
from isaacsim.core.api import SimulationContext
from isaacsim.core.prims import RigidPrim


def wait(coroutine):
    pending = asyncio.ensure_future(coroutine)
    while not pending.done():
        app.update()
    return pending.result()


def rotation(quaternion):
    w, x, y, z = np.asarray(quaternion)/np.linalg.norm(quaternion)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def run_trial():
    sim = None
    bodies = None
    try:
        wait(omni.usd.get_context().open_stage_async(str(SOURCE)))
        print('DRAWER_TRIAL_STAGE_READY', flush=True)
        stage = omni.usd.get_context().get_stage()
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                api.CreateContactOffsetAttr(.0005)
                api.CreateRestOffsetAttr(0.)
        manifest = json.loads((ROOT/'isaac_assets/office/authoring_manifest.json').read_text())
        task_authoring = json.loads((ROOT/'scenes/office/task40_authoring.json').read_text())
        goal = task_authoring['goals']['O11']['drawer_extract']
        drawer = next(body for body in manifest['bodies'] if body['id'] == goal['drawer'])
        stapler = next(body for body in manifest['bodies'] if body['id'] == goal['object'])
        joint_definition = next(joint for joint in drawer['joints'] if joint['type'] == 'slide')
        limits = np.fromstring(joint_definition['range'], sep=' ')
        closed_target = float(np.clip(0., limits[0], limits[1]))
        open_target = float(max(limits, key=lambda value: abs(value-closed_target)))
        direction = float(np.sign(open_target-closed_target))
        assert direction != 0 and len(limits) == 2
        joint = stage.GetPrimAtPath('/World/Joints/'+joint_definition['name'])
        drive = UsdPhysics.DriveAPI.Get(joint, 'linear')
        attributes = {
            'stiffness': drive.GetStiffnessAttr(), 'damping': drive.GetDampingAttr(),
            'maxForce': drive.GetMaxForceAttr(), 'targetPosition': drive.GetTargetPositionAttr(),
            'targetVelocity': drive.GetTargetVelocityAttr(), 'type': drive.GetTypeAttr()}
        baseline = {name: attribute.Get() for name, attribute in attributes.items()}
        print('DRAWER_TRIAL_BASELINE', baseline, flush=True)
        assert np.isclose(baseline['stiffness'], float(joint_definition.get('stiffness', 0)))
        assert np.isclose(baseline['damping'], float(joint_definition['damping']))
        axis_local = np.fromstring(joint_definition['axis'], sep=' ')
        axis = direction*(np.array(drawer['world_matrix'])[:3, :3] @ axis_local)
        axis /= np.linalg.norm(axis)
        cavity_lo, cavity_hi = np.array(goal['local_min']), np.array(goal['local_max'])
        retention_tolerance = np.array([.015, .015, .003])
        local_points = []
        for collider in stapler['collisions']:
            center = np.fromstring(collider['pos'], sep=' ')
            size = np.fromstring(collider['size'], sep=' ')
            orient = rotation(np.fromstring(collider['quat'], sep=' '))
            kind = collider['type']
            if kind == 'mesh':
                vertices = manifest['collision_meshes'][collider['mesh']]['vertices']
                local_points.extend(center+orient@np.array(vertex) for vertex in vertices)
                continue
            if kind == 'sphere':
                size = np.repeat(size[0], 3)
            elif kind == 'cylinder':
                size = np.array([size[0], size[0], size[1]])
            elif kind == 'capsule':
                size = np.array([size[0], size[0], size[0]+size[1]])
            elif kind not in ('box', 'ellipsoid'):
                raise ValueError('Unsupported stapler collider: '+kind)
            local_points.extend(center+orient@(size*np.array(sign))
                                for sign in itertools.product((-1, 1), repeat=3))
        local_points = np.array(local_points)
        sim = SimulationContext(physics_dt=1/120, rendering_dt=1/60,
                                stage_units_in_meters=1, physics_prim_path='/World/PhysicsScene',
                                backend='numpy', device='cpu')
        sim.initialize_physics()
        sim.play()
        bodies = RigidPrim(prim_paths_expr=['/World/Bodies/'+goal['drawer'],
                                          '/World/Bodies/'+goal['object']],
                           name='manual_drawer_servo_trial', reset_xform_properties=True)
        bodies.initialize()
        print('DRAWER_TRIAL_PHYSICS_READY', flush=True)
        indices = {path.rsplit('/', 1)[-1]: index for index, path in enumerate(bodies.prim_paths)}
        di, si = indices[goal['drawer']], indices[goal['object']]
        initial_position = bodies.get_world_poses()[0][di].copy()
        records = []
        elapsed = 0.

        def state(phase):
            position, quaternion = bodies.get_world_poses()
            drawer_rotation = rotation(quaternion[di])
            world_points = position[si]+local_points@rotation(quaternion[si]).T
            points = (world_points-position[di])@drawer_rotation
            lo, hi = points.min(0), points.max(0)
            # The authored task cavity follows the current drawer geometry. Small
            # horizontal allowance accepts hard-stop slip up to the physical lip;
            # vertical allowance covers normal solver contact tolerance at the floor.
            retained = bool(np.all(lo >= cavity_lo-retention_tolerance)
                            and np.all(hi <= cavity_hi+retention_tolerance))
            row = {'phase': phase, 'sim_time_s': elapsed,
                   'drawer_open_m': float((position[di]-initial_position)@axis),
                   'drawer_position_m': position[di].tolist(),
                   'stapler_position_m': position[si].tolist(),
                   'stapler_bounds_in_drawer_m': [lo.tolist(), hi.tolist()],
                   'stapler_retained': retained}
            records.append(row)
            return row

        def advance(phase, steps):
            nonlocal elapsed
            for tick in range(steps):
                sim.step(render=False)
                elapsed += 1/120
                if tick % 4 == 0 or tick == steps-1:
                    state(phase)
            return records[-1]

        def servo(target):
            drive.CreateTypeAttr('force')
            drive.CreateStiffnessAttr(60.)
            drive.CreateDampingAttr(8.)
            drive.CreateMaxForceAttr(10.)
            drive.CreateTargetVelocityAttr(0.)
            drive.CreateTargetPositionAttr(target)

        def restore():
            for name, value in baseline.items():
                if value is not None:
                    attributes[name].Set(value)
                elif attributes[name].HasAuthoredValueOpinion():
                    attributes[name].Clear()

        advance('passive_settle', 60)
        servo(open_target)
        opened = advance('servo_open', 120)
        restore()
        released_open = advance('passive_open', 60)
        servo(closed_target)
        closed = advance('servo_close', 120)
        restore()
        released_closed = advance('passive_closed', 60)
        restored = {name: attribute.Get() for name, attribute in attributes.items()}
        assert restored == baseline, (baseline, restored)
        assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == source_hash
        maximum = max(row['drawer_open_m'] for row in records)
        report = {'method': 'independent native PhysX; bounded DriveAPI manual servo; no pose writes',
                  'scope': 'native viewer usability trial, not autonomous robot execution',
                  'source_native_sha256': source_hash, 'saved_usd_unchanged': True,
                  'source_blend_sha256': manifest['source_sha256'], 'physics_dt_s': 1/120,
                  'drawer_body': goal['drawer'], 'stapler_body': goal['object'],
                  'joint_definition': joint_definition, 'opening_axis_world': axis.tolist(),
                  'authored_cavity_local_bounds_m': [cavity_lo.tolist(), cavity_hi.tolist()],
                  'retention_tolerance_m': retention_tolerance.tolist(),
                  'baseline_and_restored_drive': baseline,
                  'temporary_servo': {'stiffness': 60., 'damping': 8., 'maxForce_n': 10.,
                                      'open_target_m': open_target, 'close_target_m': closed_target,
                                      'steps_per_motion': 120},
                  'maximum_drawer_open_m': maximum, 'opened': opened,
                  'released_open': released_open, 'closed': closed,
                  'released_closed': released_closed,
                  'stapler_retained_throughout': all(row['stapler_retained'] for row in records),
                  'trace': records}
        report['passed'] = bool(opened['drawer_open_m'] >= goal['open_distance_m']
                                and abs(closed['drawer_open_m']) <= .03
                                and report['stapler_retained_throughout'])
        OUT.write_text(json.dumps(report, indent=2)+'\n')
        print('NATIVE_DRAWER_MANUAL_SERVO', report['passed'],
              'max_open_m', maximum, 'open_end_m', opened['drawer_open_m'],
              'closed_m', closed['drawer_open_m'],
              'retained', report['stapler_retained_throughout'], flush=True)
    finally:
        if sim is not None:
            sim.stop()
            # Release tensor views before Kit releases the PhysX framework. Keeping
            # a global RigidPrim alive here can stall standalone shutdown.
            bodies = None
            SimulationContext.clear_instance()
            sim = None
            app.update()


try:
    run_trial()
finally:
    app.close(wait_for_replicator=False)
