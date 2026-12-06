"""Validate official wrist print assets, optical frames and unchanged dynamics."""
import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from g1_wrist_camera_mounts import ROBOT, MOUNTS, attach_mounts, sha
from replay_g1_dataset import build_model


def absolute_meshes(root):
    for mesh in root.findall('asset/mesh'):
        mesh.set('file', str(ROBOT / mesh.get('file')))
    return ET.tostring(root, encoding='unicode')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    spec = json.loads((MOUNTS/'wrist_cameras.json').read_text())
    for part in spec['parts'].values():
        assert sha(MOUNTS/part['mesh_file']) == part['mesh_sha256']
        assert sha(MOUNTS/'source'/part['source_file']) == part['source_sha256']
    root = ET.parse(ROBOT/'robot.xml').getroot()
    attach_mounts(root)
    once = ET.tostring(root)
    attach_mounts(root)
    assert ET.tostring(root) == once
    # Remove only this assembly from the same model for an exact physics control.
    baseline = ET.fromstring(ET.tostring(root))
    for parent in baseline.iter():
        for child in list(parent):
            if (child.tag == 'body' and child.get('name', '').endswith('_xr_d405_mount')
                    or child.tag == 'camera' and 'eye_in_hand' in child.get('name', '')
                    or child.tag == 'mesh' and child.get('name', '').startswith('xr_d405_')):
                parent.remove(child)
    model, old = [mujoco.MjModel.from_xml_string(absolute_meshes(r)) for r in (root, baseline)]
    assert (model.nq, model.nv, model.nu) == (old.nq, old.nv, old.nu)
    for bid in range(old.nbody):
        name = old.body(bid).name
        new_id = model.body(name).id
        for field in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat'):
            np.testing.assert_allclose(getattr(model, field)[new_id], getattr(old, field)[bid], atol=1e-14)
    for field in ('jnt_type', 'jnt_range', 'jnt_axis', 'dof_damping', 'dof_armature', 'actuator_ctrlrange'):
        np.testing.assert_array_equal(getattr(model, field), getattr(old, field))
    data, before = mujoco.MjData(model), mujoco.MjData(old)
    rng = np.random.default_rng(405)
    dynamic_error = 0.
    for trial in range(5):
        before.qpos[:] = old.qpos0
        before.qpos[2] = .85
        before.qpos[7:] += rng.normal(0, .02, old.nq-7)
        before.qvel[:] = rng.normal(0, .01, old.nv)
        data.qpos[:] = before.qpos
        data.qvel[:] = before.qvel
        mujoco.mj_forward(old, before)
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.qacc, before.qacc, atol=1e-9, rtol=1e-10)
        dynamic_error = max(dynamic_error, float(np.max(abs(data.qacc-before.qacc))))
    model, _, root_q, _ = build_model(900, 700, [])
    data = mujoco.MjData(model)
    data.qpos[root_q:root_q+3] = [0, 0, .85]
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, width=900, height=700)
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0
    option.sitegroup[:] = 0
    report = dict(status='passed', profile=spec['profile'], source_hashes_match=True,
                  installation_idempotent=True, mass_inertia_joints_actuators_unchanged=True,
                  forward_dynamics_states=5, max_qacc_difference=dynamic_error, sides={})
    previews = []
    try:
        initial = data.qpos.copy()
        for side, cfg in spec['sides'].items():
            data.qpos[:] = initial
            mujoco.mj_forward(model, data)
            cid = model.camera('robot0_'+cfg['camera']['name']).id
            bid = model.body('robot0_'+cfg['parent_body']).id
            np.testing.assert_allclose(model.cam_pos[cid], cfg['camera']['pos'], atol=1e-11)
            wrist_R = data.xmat[bid].reshape(3, 3)
            camera_R = data.cam_xmat[cid].reshape(3, 3)
            np.testing.assert_allclose(-camera_R[:, 2], wrist_R @ cfg['camera']['forward_in_wrist'], atol=1e-11)
            # Ray every center/corner/interior sample through its actual visual
            # triangle meshes, so a pinhole inside an opaque housing cannot pass.
            clear_rays = 0
            groups = np.zeros(6, dtype=np.uint8)
            groups[1] = 1
            tangent = np.tan(np.deg2rad(model.cam_fovy[cid]/2))
            for x in np.linspace(-1, 1, 5):
                for y in np.linspace(-1, 1, 5):
                    direction = camera_R @ np.array([x*tangent*4/3, y*tangent, -1])
                    direction /= np.linalg.norm(direction)
                    hit = np.array([-1], dtype=np.int32)
                    distance = mujoco.mj_ray(model, data, data.cam_xpos[cid], direction, groups, True, -1, hit)
                    name = model.geom(int(hit[0])).name if hit[0] >= 0 else ''
                    assert not (distance >= 0 and distance < .04 and f'{side}_d405_' in name), (side, x, y, name, distance)
                    assert not (distance >= 0 and distance < .04 and f'{side}_xr_d405_' in name), (side, x, y, name, distance)
                    clear_rays += 1
            local_target = np.array([.09, 0, .045])
            local_eye = np.array([.31, .26 if side == 'right' else -.26, .25])
            target = data.xpos[bid] + wrist_R @ local_target
            eye = data.xpos[bid] + wrist_R @ local_eye
            delta = eye - target
            camera = mujoco.MjvCamera()
            camera.lookat[:] = target
            camera.distance = np.linalg.norm(delta)
            camera.azimuth = np.degrees(np.arctan2(delta[1], delta[0]))+180
            camera.elevation = -np.degrees(np.arctan2(delta[2], np.linalg.norm(delta[:2])))
            renderer.update_scene(data, camera=camera, scene_option=option)
            rgb = renderer.render()
            image = Image.fromarray(rgb)
            draw = ImageDraw.Draw(image)
            font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 23)
            draw.rectangle((0, 0, 900, 65), fill=(18, 23, 32))
            draw.text((18, 10), f'{side.upper()} | Official Unitree D405 print assembly', font=font, fill='white')
            draw.text((18, 37), 'Nominal CAD alignment; camera body is a dimensional schematic', font=font.font_variant(size=17), fill=(210, 220, 235))
            image.save(args.output_dir/f'{side}_mount.png')
            previews.append(image)
            camera_local = model.cam_pos[cid].copy()
            geom_ids = [g for g in range(model.ngeom) if model.geom(g).name.startswith('robot0_'+side+'_xr_d405_')]
            base_local = [(wrist_R.T @ (data.geom_xpos[g]-data.xpos[bid])).copy() for g in geom_ids]
            for joint in ('wrist_roll', 'wrist_pitch', 'wrist_yaw'):
                data.qpos[:] = initial
                jid = model.joint(f'robot0_{side}_{joint}_joint').id
                data.qpos[model.jnt_qposadr[jid]] += .35
                mujoco.mj_forward(model, data)
                rot = data.xmat[bid].reshape(3, 3)
                np.testing.assert_allclose(rot.T @ (data.cam_xpos[cid]-data.xpos[bid]), camera_local, atol=1e-12)
                for gid, local in zip(geom_ids, base_local):
                    np.testing.assert_allclose(rot.T @ (data.geom_xpos[gid]-data.xpos[bid]), local, atol=1e-12)
            report['sides'][side] = dict(camera_position_m=cfg['camera']['pos'], camera_forward=cfg['camera']['forward_in_wrist'],
                                         housing_rays_clear=clear_rays, print_parts_follow_all_three_wrist_joints=True)
        montage = Image.new('RGB', (1800, 700))
        for i, preview in enumerate(previews):
            montage.paste(preview, (900*i, 0))
        montage.save(args.output_dir/'both_wrist_mounts.jpg', quality=94)
    finally:
        renderer.close()
    (args.output_dir/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
