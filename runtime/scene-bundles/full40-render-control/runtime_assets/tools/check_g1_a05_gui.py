"""Render the A05 benchmark sidebar and independent tactile window on a test display.

Displayed scores are UI fixtures, not evidence of a completed robot task.
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import patch

os.environ['MUJOCO_GL'] = 'glfw'
import glfw
import mujoco
import numpy as np
from PIL import Image
from OpenGL import GL

from check_reference_apartment_scene import make
from g1_a05_benchmark import A05Benchmark, load_config
from g1_a05_measurements import A05Measurements
from g1_camera_preview import CameraPreviewPanel
from g1_dex3_demo import camera_settings
from g1_viewer import G1Viewer


def main(output, baseline_dir=None):
    output.mkdir(parents=True, exist_ok=False)
    env = make('A05')
    viewer = panel = None
    try:
        c = env.robots[0].composite_controller
        benchmark = A05Benchmark(load_config(), run_id='ui-fixture', attempt_id='000007')
        benchmark.start(A05Measurements(c.model, c.data, c, benchmark.config).initial())
        viewer = G1Viewer(c.model, c.data, lambda key:None, vsync=False, fast_render=True)
        render_device = GL.glGetString(GL.GL_RENDERER).decode()
        full_flags = mujoco.MjvScene(c.model, maxgeom=1).flags.copy()
        fast_flags = viewer.scene.flags.copy()
        assert not fast_flags[mujoco.mjtRndFlag.mjRND_SHADOW]
        assert not fast_flags[mujoco.mjtRndFlag.mjRND_REFLECTION]
        camera_settings(viewer.cam, env)
        env.configure_viewer_camera(viewer.cam)
        viewer.benchmark_provider = benchmark.public_status
        panel = CameraPreviewPanel(viewer)
        original = {key:getattr(c.data, key).copy() for key in ('qpos','qvel','ctrl')}
        original_time = float(c.data.time)
        swaps = glfw.swap_buffers
        images = {}

        def snapshot(name):
            rects = []
            draw = mujoco.mjr_drawPixels
            def record_draw(rgb, depth, rect, context):
                rects.append((context is viewer.context, rect.left, rect.width))
                return draw(rgb, depth, rect, context)
            def save(window):
                w,h = glfw.get_framebuffer_size(window)
                context = viewer.context if window == viewer.window else viewer.tactile_window.context
                pixels = np.empty((h,w,3), dtype='u1')
                mujoco.mjr_readPixels(pixels, None, mujoco.MjrRect(0,0,w,h), context)
                images['main' if window == viewer.window else 'tactile'] = pixels[::-1].copy()
                swaps(window)
            with patch.object(glfw, 'swap_buffers', save), patch.object(mujoco, 'mjr_drawPixels', record_draw):
                viewer.sync()
            w,h = glfw.get_framebuffer_size(viewer.window)
            scene = viewer.scene_viewport(w,h)
            assert 0 < scene.width < w and scene.left == 0
            assert all(left >= scene.width for main,left,width in rects if main)
            sidebar = images['main'][:,scene.width:]
            assert np.std(sidebar[:h//3]) > 5
            Image.fromarray(images['main']).save(output/f'{name}.png')
            return [w,h,scene.width]

        sizes = [snapshot('running')]
        assert set(panel.images) == {'ego_view','left_wrist','right_wrist'}
        assert all(panel.draws.values())
        capture_images = {key: value.copy() for key, value in panel.images.items()}
        viewer.scene.flags[:] = full_flags
        snapshot('full-quality')
        for key, value in capture_images.items():
            np.testing.assert_array_equal(panel.images[key], value)
        viewer.scene.flags[:] = fast_flags
        Image.fromarray(images['tactile']).save(output/'tactile.png')
        for width,height in ((960,720),(1440,900)):
            glfw.set_window_size(viewer.window,width,height)
            viewer.sync()
            sizes.append(snapshot(f'resized-{width}x{height}'))
        benchmark.finish('FAILED','timeout')
        snapshot('terminal')
        timing = None
        if baseline_dir is not None:
            from check_g1_a05_performance import module
            from g1_sonic_demo import should_render_live
            old = module('old_live_schedule',baseline_dir/'g1_sonic_demo.py')
            # Match --publish-data: previews reuse capture RGB instead of
            # rendering the three views again on each UI refresh.
            from g1_camera_preview import CAMERAS
            source = SimpleNamespace(renderer=object(),camera_views={view:name for view,name,*_ in CAMERAS},
                                     latest_images=dict(panel.images))
            panel.close();panel=CameraPreviewPanel(viewer,source)
            timing=[]
            for label,schedule in (('before',old.should_render_live),('after',should_render_live)):
                viewer.scene.flags[:] = full_flags if label == 'before' else fast_flags
                start=time.monotonic();last=0.;draws=[];costs=[];lag=.04
                for step in range(200):
                    deadline=start+step*.02
                    now=time.monotonic()
                    draw=schedule(now,last,lag+max(0.,now-deadline))
                    viewer.cam.azimuth += .04  # Display-only motion fixture.
                    render_start=time.monotonic();viewer.sync(render=draw)
                    if draw:
                        costs.append(time.monotonic()-render_start);draws.append(now-start);last=now
                    time.sleep(max(0.,start+(step+1)*.02-time.monotonic()))
                wall=time.monotonic()-start
                timing.append(dict(version=label,wall_s=wall,control_poll_ticks=200,
                    frames=len(draws),fps=len(draws)/wall,
                    draw_mean_ms=float(np.mean(costs)*1000),draw_max_ms=float(max(costs)*1000),
                    frame_gap_p95_ms=float(np.percentile(np.diff(draws),95)*1000) if len(draws)>1 else None))
            snapshot('timing-fixture')
        # Benchmark-only mode does not create another camera renderer.
        panel.close()
        with patch.object(mujoco, 'Renderer', side_effect=AssertionError('Unexpected renderer')):
            panel = CameraPreviewPanel(viewer, show_cameras=False)
            assert panel.renderer is None
            snapshot('benchmark-only')
        scene_width = viewer.scene_viewport(960,720).width
        viewer._key(viewer.window,glfw.KEY_F6,0,glfw.PRESS,0)
        assert not glfw.get_window_attrib(viewer.tactile_window.window,glfw.VISIBLE)
        assert viewer.scene_viewport(960,720).width == scene_width
        viewer._key(viewer.window,glfw.KEY_F6,0,glfw.PRESS,0)
        assert glfw.get_window_attrib(viewer.tactile_window.window,glfw.VISIBLE)
        assert float(c.data.time) == original_time
        for key,value in original.items(): np.testing.assert_array_equal(getattr(c.data,key),value)
        report = dict(status='passed', scores_are_UI_fixtures=True, real_A05_model=True,
            sidebar_outside_3D=True, three_camera_views_present=True, tactile_separate=True,
            F6_preserved=True, resized_framebuffers=sizes, physical_state_unchanged=True,
            benchmark_only_has_no_extra_renderer=True, render_device=render_device,
            fast_main_render_preserves_camera_RGB=True)
        if timing is not None:
            report['real_GLFW_timing_with_injected_40ms_lag']=timing
            report['real_SONIC_PICO_tested']=False
            report['timing_is_diagnostic_not_real_time_acceptance']=True
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))
    finally:
        if panel: panel.close()
        if viewer: viewer.close()
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--baseline-dir',type=Path)
    args=parser.parse_args()
    main(args.output_dir,args.baseline_dir)
