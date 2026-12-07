"""Check camera panels and the independent tactile window, input and GL lifecycle."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.environ['MUJOCO_GL'] = 'glfw'
    import glfw
    import mujoco
    import robosuite
    import robocasa
    from PIL import Image
    from g1_camera_preview import CameraMarkers, CameraPreviewPanel, CAMERAS
    from g1_viewer import G1Viewer
    from g1_sonic_demo import initialize_pose
    from g1_dex3_demo import camera_settings

    env = robosuite.make('G1Dex3PickPlace', robots='G1Dex3', layout_ids=1, style_ids=1, seed=0,
        controller_configs={'type': 'G1_SONIC_DEX3', 'body_parts': {}}, control_freq=50,
        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, initialization_noise=None)
    viewer = previews = None
    try:
        env.reset(); initialize_pose(env, .3)
        c = env.robots[0].composite_controller
        keys = []
        viewer = G1Viewer(c.model, c.data, keys.append, vsync=False)
        camera_settings(viewer.cam, env); viewer.cam.lookat[2] -= .2; viewer.cam.distance = 2.1
        viewer.help_text = ('Camera mounts: HEAD yellow | LEFT cyan | RIGHT magenta\n'
                            'Arrows show the camera viewing direction\n')
        viewer.scene_overlay = CameraMarkers(c.model, c.data)
        created = []
        create_window = glfw.create_window
        def track_window(*args, **kwargs):
            window = create_window(*args, **kwargs)
            if window:
                created.append(bool(glfw.get_window_attrib(window, glfw.VISIBLE)))
            return window
        with patch.object(glfw, 'create_window', track_window):
            previews = CameraPreviewPanel(viewer)
        assert sum(created) == 1, 'Expected exactly one separate tactile window'
        snapshots = []
        tactile_snapshots = []
        swap = glfw.swap_buffers
        def save_buffer(window):
            main_window = window == viewer.window
            w, h = glfw.get_framebuffer_size(window)
            pixels = np.empty((h, w, 3), dtype=np.uint8)
            context = viewer.context if main_window else viewer.tactile_window.context
            mujoco.mjr_readPixels(pixels, None, mujoco.MjrRect(0, 0, w, h), context)
            (snapshots if main_window else tactile_snapshots).append(pixels[::-1].copy())
            swap(window)

        pixel_rects = []
        draw_pixels = mujoco.mjr_drawPixels
        def track_pixels(rgb, depth, rect, context):
            pixel_rects.append((context is viewer.context, rect.left, rect.bottom, rect.width, rect.height))
            return draw_pixels(rgb, depth, rect, context)

        def check_markers():
            for cid, _, rgba in viewer.scene_overlay.entries:
                markers = [g for g in viewer.scene.geoms[:viewer.scene.ngeom]
                           if g.type == mujoco.mjtGeom.mjGEOM_BOX
                           and np.allclose(g.rgba, rgba)]
                assert len(markers) == 1
                assert not markers[0].label
                np.testing.assert_allclose(markers[0].pos, c.data.cam_xpos[cid], atol=1e-6)

        q, v = c.data.qpos.copy(), c.data.qvel.copy()
        with patch.object(glfw, 'swap_buffers', save_buffer), \
             patch.object(mujoco, 'mjr_drawPixels', track_pixels):
            viewer.sync()
        assert len(snapshots) == 1
        np.testing.assert_array_equal(c.data.qpos, q)
        np.testing.assert_array_equal(c.data.qvel, v)
        check_markers()
        main = viewer.scene_viewport(*glfw.get_framebuffer_size(viewer.window))
        assert main.left == 0 and len(pixel_rects) == 2
        for in_main_window, left, bottom, width, height in pixel_rects:
            if in_main_window:
                assert left >= main.left + main.width, pixel_rects
        assert len(tactile_snapshots) == 1 and np.std(tactile_snapshots[-1]) > 5
        Image.fromarray(tactile_snapshots[-1]).save(args.output_dir / 'tactile_window.png')
        mx, my = glfw.get_window_pos(viewer.window)
        mw, mh = glfw.get_window_size(viewer.window)
        tx, ty = glfw.get_window_pos(viewer.tactile_window.window)
        assert mx + mw <= tx, 'Separate tactile window overlaps the simulation window'
        original = {key: rgb.copy() for key, rgb in previews.images.items()}
        assert set(original) == {'ego_view', 'left_wrist', 'right_wrist'}
        for key, rgb in original.items():
            assert np.std(rgb) > 5, key
            Image.fromarray(rgb).save(args.output_dir / f'{key}.png')
        Image.fromarray(snapshots[-1]).save(args.output_dir / 'layout.png')
        viewer.scene_overlay = None
        viewer.sync()
        for key, rgb in original.items():
            np.testing.assert_array_equal(previews.images[key], rgb)
        viewer.scene_overlay = CameraMarkers(c.model, c.data)

        sizes = []
        for w, h in ((960, 720), (1440, 900)):
            glfw.set_window_size(viewer.window, w, h)
            # X11 applies ConfigureNotify asynchronously. Draw once to settle
            # the resized drawable, then inspect the following full repaint.
            viewer.sync()
            with patch.object(glfw, 'swap_buffers', save_buffer):
                viewer.sync()
            fw, fh = glfw.get_framebuffer_size(viewer.window)
            main = viewer.scene_viewport(fw, fh)
            assert 0 < main.width < fw and main.height == fh
            # All three camera regions must actually appear in one framebuffer.
            Image.fromarray(snapshots[-1]).save(args.output_dir / f'layout_{w}x{h}.png')
            for index, crop in enumerate(np.array_split(snapshots[-1][:, main.left+main.width:], 3)):
                assert np.std(crop) > 5, (w, h, fw, fh, index, float(np.std(crop)))
            assert main.left == 0, 'Tactile still occupies the simulation window'
            sizes.append([fw, fh, main.left, main.width, fh])
        Image.fromarray(snapshots[-1]).save(args.output_dir / 'layout_resized.png')

        # Scrolling/dragging over camera images must not move the scene camera.
        ww, wh = glfw.get_window_size(viewer.window)
        with patch.object(glfw, 'get_cursor_pos', return_value=(ww-5, wh/2)):
            distance = viewer.cam.distance
            viewer._scroll(viewer.window, 0, 1)
            assert viewer.cam.distance == distance
        main = viewer.scene_viewport(*glfw.get_framebuffer_size(viewer.window))
        scene_x = (main.left + main.width/2) * ww / glfw.get_framebuffer_size(viewer.window)[0]
        with patch.object(glfw, 'get_cursor_pos', return_value=(scene_x, wh/2)):
            viewer._scroll(viewer.window, 0, 1)
            assert viewer.cam.distance != distance
        with patch.object(glfw, 'get_mouse_button', return_value=glfw.PRESS):
            viewer.last_mouse = (ww-20, wh/2)
            lookat = viewer.cam.lookat.copy()
            viewer._mouse(viewer.window, ww-5, wh/2+20)
            np.testing.assert_array_equal(viewer.cam.lookat, lookat)
            viewer.last_mouse = (scene_x, wh/2)
            viewer._mouse(viewer.window, scene_x+20, wh/2+20)
            assert np.linalg.norm(viewer.cam.lookat-lookat) > 0

        c.data.qpos[c.qids['left'][-1]] += .35; mujoco.mj_forward(c.model, c.data)
        viewer.sync()
        assert np.abs(previews.images['left_wrist'].astype(float)-original['left_wrist']).mean() > 1
        np.testing.assert_array_equal(previews.images['right_wrist'], original['right_wrist'])
        check_markers()
        viewer._key(viewer.window, glfw.KEY_R, 0, glfw.PRESS, 0)
        assert keys == [glfw.KEY_R]
        viewer._key(viewer.window, glfw.KEY_R, 0, glfw.RELEASE, 0)
        assert not viewer.held_keys
        previews.close()
        assert viewer.camera_panel is None and viewer.is_running()
        assert viewer.scene_viewport(960,720).width == 960
        viewer._key(viewer.window, glfw.KEY_F6, 0, glfw.PRESS, 0)
        assert viewer.scene_viewport(960,720).width == 960
        assert not glfw.get_window_attrib(viewer.tactile_window.window, glfw.VISIBLE)
        viewer.sync()
        viewer._key(viewer.window, glfw.KEY_F6, 0, glfw.PRESS, 0)
        assert glfw.get_window_attrib(viewer.tactile_window.window, glfw.VISIBLE)
        viewer.tactile_window._key(viewer.tactile_window.window, glfw.KEY_ESCAPE, 0, glfw.PRESS, 0)
        assert viewer.is_running() and not viewer.tactile_display.enabled
        viewer._key(viewer.window, glfw.KEY_F6, 0, glfw.PRESS, 0)
        assert viewer.tactile_display.enabled

        # Reattach using capture snapshots: no renderer or other window needed.
        source = SimpleNamespace(renderer=object(), camera_views={key: name for key,name,*_ in CAMERAS},
                                 latest_images=original)
        with patch.object(glfw, 'create_window', side_effect=AssertionError('Unexpected window')):
            previews = CameraPreviewPanel(viewer, source)
            assert previews.renderer is None and previews.images is source.latest_images
            previews.status = 'TRACKING PAUSED'
            with patch.object(glfw, 'swap_buffers', save_buffer):
                viewer.sync()
            main = viewer.scene_viewport(*glfw.get_framebuffer_size(viewer.window))
            assert np.std(snapshots[-1][:main.height//2, main.left:main.left+main.width]) > 10, 'Main scene lost after reattach'
        Image.fromarray(snapshots[-1]).save(args.output_dir / 'layout_capture_paused.png')
        previews.close()
        source.camera_views = {'ego_view': 'robot0_head'}
        previews = CameraPreviewPanel(viewer, source)
        assert previews.images['ego_view'] is original['ego_view']
        assert previews.source == 'capture_rgb+local_renderer'
        assert set(previews.images) == set(original)
        # Escape now closes the one shared window, irrespective of cursor pane.
        viewer._key(viewer.window, glfw.KEY_ESCAPE, 0, glfw.PRESS, 0)
        assert not viewer.is_running()
        tactile = viewer.tactile_window
        viewer.close()  # Also owns attached panel cleanup; repeated close is safe.
        assert viewer.camera_panel is None and previews.renderer is None
        assert tactile.window is None and tactile.context is None
        report = dict(status='passed', visible_windows=2, views=['tactile_window', 'simulation', *original],
                      tactile_drawn_only_in_separate_context=True, tactile_toggle_leaves_scene_width_unchanged=True,
                      tactile_window_placed_beside_main=True, closing_tactile_keeps_simulation_running=True,
                      resized_framebuffers_and_scene_width=sizes,
                      overlay_does_not_change_physics=True, camera_images_without_markers=True,
                      moving_left_wrist_updates_marker_and_view=True,
                      mouse_camera_controls_restricted_to_scene=True,
                      shared_reset_and_escape_keys=True, preview_detach_reattach=True,
                      capture_rgb_reused=True, partial_capture_reuses_head=True,
                      source_without_publisher='local_renderer')
        (args.output_dir/'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        if previews: previews.close()
        if viewer: viewer.close()
        env.close()


if __name__ == '__main__':
    main()
