"""Render controlled H10 views with the operator's real SONIC start posture.

This checks the head camera near the pedal, not robot task execution. It does
not start DDS, a controller, a simulator process, or a dataset collector.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import itertools

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), '/home/wbc/projects/humanoidbench']

from g1_humanoidbench_bridge import SonicAdapter
from g1_contact_visibility import ContactVisibility, make_contact_visibility
from g1_humanoidbench_camera_mounts import attach_camera_mounts
from g1_humanoidbench_cameras import (camera_fovy, camera_rigs,
                                      set_mujoco_camera, world_camera)
from g1_humanoidbench_tasks import configure
from g1_scene_appearance import apply_mujoco
from g1_scene_recording import camera_metadata
from humanoidbench.env import SceneEnv
from humanoidbench.execution.geometry import Geometry


def state_digest(env):
    digest = hashlib.sha256()
    for value in (env.data.time, env.data.qpos, env.data.qvel, env.data.ctrl,
                  env.data.act, env.model.body_pos, env.model.body_quat,
                  env.model.body_mass, env.model.body_inertia,
                  env.model.geom_contype, env.model.geom_conaffinity,
                  env.model.jnt_range, env.model.dof_damping,
                  env.model.dof_armature):
        digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


def projection(env, rig, target, fovy):
    eye, forward, up = world_camera(env.model, env.data, rig)
    right = np.cross(forward, up)
    delta = np.asarray(target) - eye
    depth = float(delta @ forward)
    tan_y = math.tan(math.radians(fovy) / 2)
    u = 320 * (1 + float(delta @ right) / (depth * tan_y * 4 / 3))
    v = 240 * (1 - float(delta @ up) / (depth * tan_y))
    return dict(eye=eye.tolist(), forward=forward.tolist(), depth_m=depth,
                pixel=[u, v], in_frustum=(depth > .01 and 0 <= u < 640 and 0 <= v < 480))


def render_view(env, renderer, option, rig, fovy, output, pedal_ids):
    before = state_digest(env)
    renderer.disable_segmentation_rendering()
    renderer.update_scene(env.data, scene_option=option)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = False
    set_mujoco_camera(renderer.scene, *world_camera(env.model, env.data, rig),
                     fovy=fovy)
    rgb = renderer.render().copy()
    Image.fromarray(rgb).save(output)
    renderer.enable_segmentation_rendering()
    segmentation = renderer.render().copy()
    renderer.disable_segmentation_rendering()
    mask = (np.isin(segmentation[:, :, 0], list(pedal_ids))
            & (segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
    Image.fromarray((mask * 255).astype(np.uint8)).save(output.with_name(output.stem + '_pedal_mask.png'))
    ys, xs = np.nonzero(mask)
    bbox = None if not len(xs) else [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    assert state_digest(env) == before, 'Rendering changed physics or generalized state'
    return rgb, dict(visible_pedal_pixels=int(mask.sum()), pedal_bbox_xyxy=bbox,
                     state_unchanged=True, rgb_path=str(output))


def comparison(old_rgb, new_rgb, output, label):
    image = Image.new('RGB', (1280, 520), '#20252d')
    image.paste(Image.fromarray(old_rgb), (0, 40))
    image.paste(Image.fromarray(new_rgb), (640, 40))
    draw = ImageDraw.Draw(image)
    draw.text((15, 13), 'Before: pitch 6.84 deg / vertical FOV 53.13 deg | ' + label, fill='white')
    draw.text((655, 13), 'After: pitch 50 deg / vertical FOV 70 deg | ' + label, fill='white')
    image.save(output)


def verify_contact_frustum(env, rig, fovy, target):
    """Compare the production camera contact filter against rendered optics."""
    class HeadOnlyContactVisibility(ContactVisibility):
        camera_names = ('ego_view',)

    head = HeadOnlyContactVisibility(env.model, scene=env.scene, task=env.task)
    had_scope = hasattr(env, 'contact_information_scope')
    old_scope = getattr(env, 'contact_information_scope', None)
    env.contact_information_scope = 'camera'
    try:
        complete = make_contact_visibility(env)
    finally:
        if had_scope:
            env.contact_information_scope = old_scope
        else:
            del env.contact_information_scope
    np.testing.assert_array_equal(complete._local_eyes[0], head._local_eyes[0])
    np.testing.assert_array_equal(complete._local_bases[0], head._local_bases[0])
    np.testing.assert_array_equal(complete._tan_y[0], head._tan_y[0])
    eye, forward, up = world_camera(env.model, env.data, rig)
    right = np.cross(forward, up)
    gl_scene = mujoco.MjvScene()
    set_mujoco_camera(gl_scene, eye, forward, up, fovy=fovy)
    gl_tan_y = float(gl_scene.camera[0].frustum_top / gl_scene.camera[0].frustum_near)
    expected_tan = math.tan(math.radians(35))
    assert abs(head._tan_y[0] - expected_tan) < 1e-12
    assert abs(gl_tan_y - expected_tan) < 1e-7
    np.testing.assert_allclose(head._local_bases[0, :, 2], rig[2], atol=1e-12)
    tan_y = expected_tan
    tan_x = tan_y * 4 / 3
    boundary_offsets = [(0, 0), (0, tan_y), (0, -tan_y),
                        (tan_x, 0), (-tan_x, 0),
                        (0, tan_y + .0001), (0, -tan_y - .0001),
                        (tan_x + .0001, 0), (-tan_x - .0001, 0)]
    points = [eye + forward + x * right + y * up for x, y in boundary_offsets]
    expected = [True] * 5 + [False] * 4
    mask = head.mask(env.data, np.asarray(points)).tolist()
    assert mask == expected, (mask, expected)
    assert bool(head.mask(env.data, np.asarray([target]))[0])
    return dict(status='PASS', head_pitch_degrees=50, head_vertical_fov_degrees=fovy,
                matching_rendered_frustum=True, matching_make_contact_visibility=True,
                center_and_four_boundaries_visible=True, four_outside_boundaries_rejected=True,
                pedal_visible_in_head_contact_frustum=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=Path('/home/wbc/.codex/tmp/h10-camera-down-20261120'))
    parser.add_argument('--sonic-root', type=Path, default=Path(
        '/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    old_rigs = camera_rigs()
    new_rigs = camera_rigs(scene='reference_apartment', task='H10')
    expected = [math.cos(math.radians(50)), 0, -math.sin(math.radians(50))]
    np.testing.assert_allclose(new_rigs['ego_view'][2], expected, atol=1e-12)
    np.testing.assert_array_equal(old_rigs['ego_view'][2], [1, 0, -.12])
    old_fovy = float(camera_fovy('ego_view'))
    new_fovy = float(camera_fovy('ego_view', scene='reference_apartment', task='H10'))
    assert abs(old_fovy - 53.13010235415598) < 1e-12
    assert new_fovy == 70.
    assert camera_rigs(scene='reference_apartment', task='H09') == new_rigs
    assert camera_fovy('ego_view', scene='reference_apartment', task='H09') == new_fovy
    for scene, task in [('reference_apartment', 'H01'),
                        ('office', 'O01'), ('retail', 'R08'), ('factory', 'I10'),
                        (None, None), ('retail', 'H10')]:
        assert camera_rigs(scene=scene, task=task) == old_rigs, (scene, task)
        assert camera_fovy('ego_view', scene=scene, task=task) == old_fovy
    for name in ('left_wrist', 'right_wrist'):
        assert new_rigs[name] == old_rigs[name]
        assert camera_fovy(name, scene='reference_apartment', task='H10') == camera_fovy(name)
    assert new_rigs['ego_view'][:2] == old_rigs['ego_view'][:2]
    assert list(camera_rigs(False, scene='reference_apartment', task='H10')) == ['ego_view']
    old_metadata = camera_metadata(wrists=True, fps=20)
    pinned = camera_rigs(scene='reference_apartment', task='H10', recorded_metadata=old_metadata)
    assert pinned == old_rigs, 'Recorded legacy calibration was overridden'
    assert camera_fovy('ego_view', scene='reference_apartment', task='H10',
                       recorded_metadata=old_metadata) == old_fovy
    new_metadata = camera_metadata(wrists=True, fps=20, scene='reference_apartment', task='H10')
    assert new_metadata['ego_view']['fovy_deg'] == new_fovy
    assert abs(new_metadata['ego_view']['focal_length_mm'] - 18 / (2 * math.tan(math.radians(35)))) < 1e-12
    assert camera_rigs(recorded_metadata=new_metadata) == new_rigs
    for name in ('left_wrist', 'right_wrist'):
        assert new_metadata[name] == old_metadata[name]
    report = dict(status='PASS', scope='controlled MuJoCo visibility; no robot task execution',
                  old_pitch_degrees=math.degrees(math.atan(.12)), new_pitch_degrees=50,
                  old_fovy_degrees=old_fovy, new_fovy_degrees=new_fovy, resolution=[640, 480],
                  default_other_task_wrist_regressions='PASS', recorded_legacy_rig='PASS',
                  new_producer_camera_metadata='PASS',
                  cases=[])
    with SceneEnv('reference_apartment', robot=True, task='H10') as env:
        configure(env)
        attach_camera_mounts(env, appearance_profile='original')
        apply_mujoco(env, 'original')
        adapter = SonicAdapter(env, args.sonic_root)
        spawn = env.task['robot_spawn']['xy']
        adapter.initialize((float(spawn[0]), float(spawn[1]), 0.))
        m, d = env.model, env.data
        geometry = Geometry(env)
        panel_gid = m.geom('reference_apartment_c293').id
        panel_lo, panel_hi = geometry.geom_bounds(panel_gid)
        panel_center = d.geom_xpos[panel_gid].copy()
        target = panel_center.copy()
        target[2] = panel_hi[2] + 1e-6
        wall_gid = m.geom('reference_apartment_c283').id
        wall_lo, _ = geometry.geom_bounds(wall_gid)
        pedal_body = m.body('H_trash_pedal').id
        pedal_visuals = {gid for gid in range(m.ngeom)
                         if m.geom_bodyid[gid] == pedal_body and m.geom_group[gid] == 1}
        assert pedal_visuals
        foot_names = ('g1_left_ankle_roll_link', 'g1_right_ankle_roll_link')
        foot_geoms = set(gid for name in foot_names for gid in geometry.ids(name))
        assert foot_geoms
        renderer = mujoco.Renderer(m, height=480, width=640)
        option = mujoco.MjvOption()
        option.geomgroup[:] = 1
        option.geomgroup[2] = option.geomgroup[5] = 0
        option.sitegroup[:] = 0
        try:
            # The camera must still show the bottle during the first phase.
            spawn_spec = env.task['robot_spawn']
            adapter.initialize((*spawn_spec['xy'], spawn_spec['yaw']))
            bottle_lo, bottle_hi = geometry.bounds('H_bottle')
            bottle_corners = [projection(env, new_rigs['ego_view'], p, new_fovy)
                              for p in itertools.product(*zip(bottle_lo, bottle_hi))]
            assert all(p['in_frustum'] for p in bottle_corners), bottle_corners
            bottle_body = m.body('H_bottle').id
            bottle_ids = {gid for gid in range(m.ngeom)
                          if m.geom_bodyid[gid] == bottle_body and m.geom_group[gid] == 1}
            bottle_old_rgb, bottle_old_result = render_view(
                env, renderer, option, old_rigs['ego_view'], old_fovy,
                args.output_dir / 'initial_bottle_before.png', bottle_ids)
            bottle_new_rgb, bottle_new_result = render_view(
                env, renderer, option, new_rigs['ego_view'], new_fovy,
                args.output_dir / 'initial_bottle_after.png', bottle_ids)
            bottle_bbox = bottle_new_result['pedal_bbox_xyxy']
            assert bottle_new_result['visible_pedal_pixels'] > 500
            assert 0 < bottle_bbox[0] < bottle_bbox[2] < 639
            assert 0 < bottle_bbox[1] < bottle_bbox[3] < 479
            bottle_comparison = args.output_dir / 'initial_bottle_comparison.png'
            comparison(bottle_old_rgb, bottle_new_rgb, bottle_comparison, 'initial bottle pickup')
            report['initial_bottle'] = dict(
                all_eight_bounds_corners_in_frustum=True,
                visible_bottle_pixels=bottle_new_result['visible_pedal_pixels'],
                bottle_bbox_xyxy=bottle_bbox, state_unchanged=True,
                rgb_path=bottle_new_result['rgb_path'], comparison_path=str(bottle_comparison))
            adapter.initialize((float(spawn[0]), float(spawn[1]), 0.))
            for name, reference_edge in [('bucket_wall_20cm', float(wall_lo[0])),
                                         ('pedal_front_20cm', float(panel_lo[0]))]:
                current_front = max(geometry.geom_bounds(gid)[1][0] for gid in foot_geoms)
                d.qpos[adapter.rootqa] += reference_edge - .2 - current_front
                d.qpos[adapter.rootqa + 1] = panel_center[1]
                mujoco.mj_forward(m, d)
                actual_footfront = max(geometry.geom_bounds(gid)[1][0] for gid in foot_geoms)
                assert abs(reference_edge - actual_footfront - .2) < 1e-10
                before_projection = projection(env, old_rigs['ego_view'], target, old_fovy)
                after_projection = projection(env, new_rigs['ego_view'], target, new_fovy)
                assert not before_projection['in_frustum']
                assert after_projection['in_frustum']
                panel_corners = [projection(env, new_rigs['ego_view'], p, new_fovy)
                                 for p in itertools.product(*zip(panel_lo, panel_hi))]
                assert all(p['in_frustum'] for p in panel_corners), panel_corners
                old_rgb, old_result = render_view(env, renderer, option, old_rigs['ego_view'],
                                                  old_fovy, args.output_dir / (name + '_before.png'), pedal_visuals)
                new_rgb, new_result = render_view(env, renderer, option, new_rigs['ego_view'],
                                                  new_fovy, args.output_dir / (name + '_after.png'), pedal_visuals)
                assert old_result['visible_pedal_pixels'] == 0, old_result
                assert new_result['visible_pedal_pixels'] >= 40, new_result
                bbox = new_result['pedal_bbox_xyxy']
                assert 0 < bbox[0] < bbox[2] < 639 and 0 < bbox[1] < bbox[3] < 479
                # Sample the exposed top of the pedal. Its rear 2 cm lies
                # under the bucket by design; only the exposed pad is tested.
                eye = np.asarray(after_projection['eye'])
                groups = np.zeros(6, dtype=np.uint8)
                groups[1] = 1
                ray_hits = []
                for x, y in itertools.product(
                        np.linspace(panel_lo[0] + .004, min(panel_hi[0], wall_lo[0]) - .004, 3),
                        np.linspace(panel_lo[1] + .008, panel_hi[1] - .008, 3)):
                    point = np.array([x, y, panel_hi[2] + 1e-6])
                    ray = point - eye
                    ray /= np.linalg.norm(ray)
                    hit = np.array([-1], dtype=np.int32)
                    distance = mujoco.mj_ray(m, d, eye, ray, groups, True, -1, hit)
                    is_pedal = distance > 0 and int(hit[0]) in pedal_visuals
                    ray_hits.append(dict(target=point.tolist(), distance_m=float(distance),
                                         body=(m.body(m.geom_bodyid[int(hit[0])]).name if hit[0] >= 0 else None),
                                         is_pedal=bool(is_pedal)))
                assert all(row['is_pedal'] for row in ray_hits), ray_hits
                contact_frustum = verify_contact_frustum(env, new_rigs['ego_view'], new_fovy, target)
                compare_path = args.output_dir / (name + '_comparison.png')
                comparison(old_rgb, new_rgb, compare_path, name.replace('_', ' '))
                report['cases'].append(dict(name=name, foot_tip_gap_m=reference_edge-actual_footfront,
                                             root_qpos=d.qpos[adapter.rootqa:adapter.rootqa + 7].tolist(),
                                             pedal_top_target=target.tolist(),
                                             before_projection=before_projection,
                                             after_projection=after_projection,
                                             pedal_all_eight_bounds_corners_in_frustum=True,
                                             exposed_pedal_nine_visual_rays=ray_hits,
                                             contact_frustum=contact_frustum,
                                             before=old_result, after=new_result,
                                             comparison_path=str(compare_path)))
        finally:
            renderer.close()
    output = args.output_dir / 'camera_visibility_validation.json'
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
