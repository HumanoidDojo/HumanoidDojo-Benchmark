"""Check reused D405 hardware, optical frames, USD transforms and dynamics."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import mujoco
import numpy as np

from g1_humanoidbench_camera_mounts import (CONFIG, MOUNTS, WristCameraMarkers,
                                           attach_camera_mounts, attach_usd_camera_mounts)
from g1_humanoidbench_cameras import camera_rigs, world_camera, camera_fovy, set_mujoco_camera


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--render', action='store_true')
    args = p.parse_args()
    sys.path.insert(0, str(args.humanoidbench_root))
    from humanoidbench.env import SceneEnv, SCENES
    from humanoidbench.dual_engine import DualEngine
    from pxr import Usd, UsdGeom, UsdPhysics
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(status='passed', profile=CONFIG['profile'], scenes=[],
                  actual_isaac_render_tested=False, actual_mujoco_render_tested=False)
    for part in CONFIG['parts'].values():
        assert hashlib.sha256((MOUNTS/part['mesh_file']).read_bytes()).hexdigest() == part['mesh_sha256']
    for scene_name in SCENES:
        path = args.humanoidbench_root/'scenes'/scene_name/'scene_g1.xml'
        before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        with SceneEnv(scene_name, robot=True) as baseline, SceneEnv(scene_name, robot=True) as env:
            old = baseline.model
            attach_camera_mounts(env)
            m, d = env.model, env.data
            attach_camera_mounts(env)
            assert env.model is m, 'Attachment must be idempotent'
            assert (m.nq, m.nv, m.nu, m.nbody) == (old.nq, old.nv, old.nu, old.nbody)
            for field in ('body_parentid', 'body_mass', 'body_inertia', 'body_ipos', 'body_iquat',
                          'jnt_type', 'jnt_range', 'dof_damping', 'dof_armature', 'dof_frictionloss',
                          'actuator_gainprm', 'actuator_ctrlrange', 'actuator_forcerange'):
                np.testing.assert_array_equal(getattr(m, field), getattr(old, field))
            added = [gid for gid in range(m.ngeom) if m.geom(gid).name.startswith('hb_d405_')]
            assert len(added) == 24
            assert not m.geom_contype[added].any() and not m.geom_conaffinity[added].any()
            original_geoms = [gid for gid in range(m.ngeom) if gid not in added]
            assert len(original_geoms) == old.ngeom
            for gid, new in enumerate(original_geoms):
                for field in ('geom_pos', 'geom_quat', 'geom_size', 'geom_contype', 'geom_conaffinity'):
                    np.testing.assert_array_equal(getattr(m, field)[new], getattr(old, field)[gid])
            # Compare actual solver output and short trajectories, including contacts.
            max_error = 0.
            for _ in range(20):
                baseline.step(); env.step()
                max_error = max(max_error, float(np.max(abs(d.qpos-baseline.data.qpos))))
                np.testing.assert_allclose(d.qpos, baseline.data.qpos, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(d.qvel, baseline.data.qvel, atol=1e-10, rtol=1e-12)
            env.reset()
            for side, cfg in CONFIG['sides'].items():
                name = side+'_wrist'
                cid = m.camera('hb_d405_'+cfg['camera']['name']).id
                np.testing.assert_allclose(m.cam_pos[cid], cfg['camera']['pos'], atol=1e-12)
                eye, forward, up = world_camera(m, d, camera_rigs()[name])
                np.testing.assert_allclose(eye, d.cam_xpos[cid], atol=1e-11)
                np.testing.assert_allclose(forward, -d.cam_xmat[cid].reshape(3, 3)[:, 2], atol=1e-11)
                np.testing.assert_allclose(up, d.cam_xmat[cid].reshape(3, 3)[:, 1], atol=1e-11)
                glscene = mujoco.MjvScene()
                set_mujoco_camera(glscene, eye, forward, up, fovy=camera_fovy(name))
                assert abs(glscene.camera[0].frustum_top/.01-np.tan(np.radians(58)/2)) < 1e-7
                groups = np.zeros(6, dtype=np.uint8); groups[1] = 1
                right = np.cross(forward, up)
                for x in np.linspace(-1, 1, 5):
                    for y in np.linspace(-1, 1, 5):
                        direction = forward+np.tan(np.radians(58)/2)*(x*4/3*right+y*up)
                        direction /= np.linalg.norm(direction)
                        hit = np.array([-1], dtype=np.int32)
                        distance = mujoco.mj_ray(m, d, eye, direction, groups, True, -1, hit)
                        assert not (0 <= distance < .04 and int(hit[0]) in added), (scene_name, side, hit, distance)
                other = 'right_wrist' if side == 'left' else 'left_wrist'
                other_eye = world_camera(m, d, camera_rigs()[other])[0].copy()
                joint = m.joint('g1_'+side+'_wrist_yaw_joint').id
                initial = d.qpos.copy()
                d.qpos[m.jnt_qposadr[joint]] += .25
                mujoco.mj_forward(m, d)
                assert np.linalg.norm(world_camera(m, d, camera_rigs()[name])[0]-eye) > .001
                np.testing.assert_allclose(world_camera(m, d, camera_rigs()[other])[0], other_eye, atol=1e-12)
                d.qpos[:] = initial; mujoco.mj_forward(m, d)
            qpos, qvel = d.qpos.copy(), d.qvel.copy()
            scene = mujoco.MjvScene(m, maxgeom=10000)
            option = mujoco.MjvOption(); option.geomgroup[2] = option.geomgroup[5] = 0
            mujoco.mjv_updateScene(m, d, option, None, env.camera(), mujoco.mjtCatBit.mjCAT_ALL, scene)
            n = scene.ngeom
            WristCameraMarkers(m, d)(scene)
            assert scene.ngeom == n+4
            assert all(not scene.geoms[n+i].label for i in range(4))
            np.testing.assert_array_equal(d.qpos, qpos); np.testing.assert_array_equal(d.qvel, qvel)
            report['scenes'].append(dict(scene=scene_name, added_visual_geoms=len(added),
                                         physics_steps_compared=20, max_qpos_difference=max_error,
                                         clear_frustum_rays=50, independent_wrist_motion=True))
            if args.render and scene_name == 'reference_apartment':
                render_previews(env, args.output_dir)
                report['actual_mujoco_render_tested'] = True
        assert hashlib.sha256(path.read_bytes()).hexdigest() == before_hash

    # Run the actual mirror mapping with an in-memory USD edit layer; no file save.
    usd_path = args.humanoidbench_root/'isaac_assets/reference_apartment/dual_render.usdc'
    usd_hash = hashlib.sha256(usd_path.read_bytes()).hexdigest()
    stage = Usd.Stage.Open(str(usd_path))
    stage.SetEditTarget(stage.GetSessionLayer())
    engine = DualEngine('reference_apartment', stage, robot=True, task='H05')
    try:
        attach_camera_mounts(engine.env)
        attach_usd_camera_mounts(stage, engine.env.model)
        m, d = engine.env.model, engine.env.data
        for side in ('left', 'right'):
            joint = m.joint('g1_'+side+'_wrist_yaw_joint').id
            d.qpos[m.jnt_qposadr[joint]] += .2
        engine.sync()
        assert engine.pose_error()['position_m'] < 1e-5
        cache = UsdGeom.XformCache()
        count = 0
        for gid in range(m.ngeom):
            name = m.geom(gid).name
            if not name.startswith('hb_d405_'):
                continue
            body = m.body(int(m.geom_bodyid[gid])).name
            prim = stage.GetPrimAtPath('/World/Robot/'+body+'/'+name.replace('-', 'n'))
            actual = cache.GetLocalToWorldTransform(prim)
            np.testing.assert_allclose(actual.ExtractTranslation(), d.geom_xpos[gid], atol=1e-9)
            rotation = np.array(actual.ExtractRotationMatrix()).T
            rotation /= np.linalg.norm(rotation, axis=0)
            np.testing.assert_allclose(rotation, d.geom_xmat[gid].reshape(3, 3), atol=1e-9)
            count += 1
        for prim in stage.Traverse():
            assert not prim.IsA(UsdPhysics.Scene) and not prim.IsA(UsdPhysics.Joint)
            assert not prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.HasAPI(UsdPhysics.CollisionAPI)
        assert count == 24
        report['usd_hardware_geoms_checked'] = count
        report['usd_hardware_follows_both_wrists'] = True
    finally:
        engine.close()
    assert hashlib.sha256(usd_path.read_bytes()).hexdigest() == usd_hash
    report['source_assets_unchanged'] = True
    (args.output_dir/'validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def render_previews(env, output):
    from PIL import Image
    m, d = env.model, env.data
    renderer = mujoco.Renderer(m, width=900, height=700)
    option = mujoco.MjvOption(); option.geomgroup[2] = option.geomgroup[5] = 0
    option.sitegroup[:] = 0
    try:
        for side, cfg in CONFIG['sides'].items():
            bid = m.body('g1_'+cfg['parent_body']).id
            rotation = d.xmat[bid].reshape(3, 3)
            target = d.xpos[bid]+rotation@np.array([.04, 0, .06])
            eye = d.xpos[bid]+rotation@np.array([.31, -.30 if side == 'left' else .30, .25])
            delta = eye-target
            camera = mujoco.MjvCamera(); camera.lookat[:] = target
            camera.distance = np.linalg.norm(delta)
            camera.azimuth = 180+np.degrees(np.arctan2(delta[1], delta[0]))
            camera.elevation = -np.degrees(np.arctan2(delta[2], np.linalg.norm(delta[:2])))
            renderer.update_scene(d, camera=camera, scene_option=option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = False
            WristCameraMarkers(m, d)(renderer.scene)
            Image.fromarray(renderer.render()).save(output/(side+'_wrist_annotated.png'))
    finally:
        renderer.close()


if __name__ == '__main__':
    main()
