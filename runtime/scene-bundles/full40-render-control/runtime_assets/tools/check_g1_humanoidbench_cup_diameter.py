"""Verify radial-only mug scaling, contact stability and render mirroring."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import mujoco
import numpy as np

from g1_humanoidbench_camera_mounts import attach_camera_mounts
from g1_humanoidbench_tasks import (configure, apply_model_overrides,
                                   apply_usd_model_overrides, inertia_tensor, spec)


def mesh_bounds(model, body):
    points = []
    for gid in np.flatnonzero(model.geom_bodyid == body):
        if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = model.geom_dataid[gid]
        start, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[gid])
        points.extend(model.mesh_vert[start:start+count]@rotation.reshape(3, 3).T+model.geom_pos[gid])
    return np.min(points, axis=0), np.max(points, axis=0)


def render_pair(before, after, output):
    from PIL import Image
    body = before.model.body('H_cup').id
    camera = mujoco.MjvCamera()
    camera.lookat[:] = before.data.xpos[body]+[0, 0, .055]
    camera.distance, camera.azimuth, camera.elevation = .32, 90, -20
    option = mujoco.MjvOption()
    option.geomgroup[2] = option.geomgroup[5] = 0
    option.sitegroup[:] = 0
    for label, env in (('before', before), ('after', after)):
        renderer = mujoco.Renderer(env.model, width=900, height=700)
        try:
            renderer.update_scene(env.data, camera=camera, scene_option=option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = False
            for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
                if (geom.objtype == mujoco.mjtObj.mjOBJ_GEOM
                        and env.model.body(int(env.model.geom_bodyid[geom.objid])).name.startswith('g1_')):
                    geom.rgba[3] = 0
            Image.fromarray(renderer.render()).save(output/(label+'.png'))
        finally:
            renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(args.humanoidbench_root))
    from humanoidbench.env import SceneEnv
    from humanoidbench.dual_engine import DualEngine
    from pxr import Usd, UsdGeom
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = args.humanoidbench_root/'scenes/reference_apartment/scene_g1.xml'
    usd = args.humanoidbench_root/'isaac_assets/reference_apartment/dual_render.usdc'
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, usd)}
    scale = np.array([.85, .85, 1.])
    report = dict(status='passed',local_xyz_scale=scale.tolist(),actual_mujoco_render_tested=False,
                  actual_isaac_render_tested=False)
    with SceneEnv('reference_apartment', robot=True, task='H05') as before, \
            SceneEnv('reference_apartment', robot=True, task='H05') as env:
        configure(env)
        attach_camera_mounts(env)
        m, d, old = env.model, env.data, before.model
        body = m.body('H_cup').id
        lo, hi = mesh_bounds(old, body)
        low, high = mesh_bounds(m, body)
        np.testing.assert_allclose(high-low, (hi-lo)*scale, atol=1e-7)
        collision_count = 0
        for gid in np.flatnonzero((old.geom_bodyid == body)&(old.geom_contype != 0)):
            new = m.geom(old.geom(gid).name).id
            np.testing.assert_allclose(m.geom_pos[new], old.geom_pos[gid]*scale, atol=1e-12)
            np.testing.assert_allclose(m.geom_size[new], old.geom_size[gid]*scale, atol=1e-12)
            collision_count += 1
        np.testing.assert_array_equal(d.qpos, before.data.qpos)
        np.testing.assert_allclose(m.body_mass[body], old.body_mass[body]*.85**2, atol=1e-14)
        # Independent closed-form radial scaling for the source axis-aligned inertia.
        np.testing.assert_array_equal(old.body_iquat[body], [1, 0, 0, 0])
        ix, iy, iz = old.body_inertia[body]
        cx, cy, cz = (iy+iz-ix)/2, (ix+iz-iy)/2, (ix+iy-iz)/2
        expected = np.diag([.85**2*(.85**2*cy+cz), .85**2*(.85**2*cx+cz), .85**4*(cx+cy)])
        np.testing.assert_allclose(inertia_tensor(m.body_inertia[body], m.body_iquat[body]), expected, atol=1e-12)
        sid = m.site('H_cup_grasp').id
        np.testing.assert_allclose(m.site_pos[sid], old.site_pos[sid]*scale, atol=1e-15)
        other = np.arange(m.nbody) != body
        np.testing.assert_array_equal(m.body_mass[other], old.body_mass[other])
        np.testing.assert_array_equal(m.body_inertia[other], old.body_inertia[other])
        expected_qpos = d.qpos.copy()
        env.reset()
        np.testing.assert_array_equal(d.qpos, expected_qpos)
        if args.render:
            render_pair(before, env, args.output_dir)
            report['actual_mujoco_render_tested'] = True
            report['preview_note'] = 'G1 display geoms hidden only in close-up renders'
        report.update(old_visual_dimensions_m=(hi-lo).tolist(),new_visual_dimensions_m=(high-low).tolist(),
                      height_preserved=True,collision_boxes_checked=collision_count,
                      constant_density_inertia_checked=True,reset_preserves_pose=True,other_bodies_unchanged=True)
    with SceneEnv('reference_apartment', robot=False, task='H05') as env:
        configure(env)
        root = ET.parse(env.xml_path).getroot()
        for asset in root.findall('asset/*'):
            if 'file' in asset.attrib:
                asset.set('file', str((env.xml_path.parent/asset.get('file')).resolve()))
        apply_model_overrides(root, env.task)
        env.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        env.data = mujoco.MjData(env.model)
        env.reset()
        body = env.model.body('H_cup').id
        initial = env.data.xipos[body].copy()
        for _ in range(1000):
            env.step()
        mujoco.mj_forward(env.model, env.data)
        displacement = env.data.xipos[body]-initial
        assert np.linalg.norm(displacement) < .005, displacement
        assert env.data.xmat[body].reshape(3, 3)[2, 2] > .999
        assert not any(w.number for w in env.data.warning)
        report.update(scene_only_stability_seconds=float(env.data.time),center_displacement_m=displacement.tolist(),mujoco_warning_count=0)
    stage = Usd.Stage.Open(str(usd))
    stage.SetEditTarget(stage.GetSessionLayer())
    engine = DualEngine('reference_apartment', stage, robot=True, task='H05')
    try:
        prim = stage.GetPrimAtPath('/World/Bodies/H_cup')
        original = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeWorldBound(prim).ComputeAlignedRange()
        configure(engine.env)
        attach_camera_mounts(engine.env)
        apply_usd_model_overrides(engine)
        current = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeWorldBound(prim).ComputeAlignedRange()
        np.testing.assert_allclose(current.GetSize(), np.array(original.GetSize())*scale, atol=1e-6)
        errors = engine.pose_error()
        assert errors['position_m'] < 1e-5 and errors['rotation_rad'] < 1e-5
        report['usd_scale_and_pose_checked'] = True
    finally:
        engine.close()
    assert spec('reference_apartment', 'H04')['object_scales'] == {'H_doll_bed': .7}
    assert 'object_scales' not in spec('three_bedroom_v10', 'H05')
    assert hashes == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in hashes}
    report['source_assets_unchanged'] = True
    (args.output_dir/'validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
