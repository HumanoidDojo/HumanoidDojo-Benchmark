"""Time completed EGL draws of the native A05 main preview, without DDS/PICO.

This is an isolated renderer comparison, not a live teleoperation FPS test.
Every timed draw finishes GPU work before the timer is stopped. Main-preview
flags belong to their own MjvScene; the three capture scenes stay unchanged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ['MUJOCO_GL'] = 'egl'
os.environ['PYOPENGL_PLATFORM'] = 'egl'

import mujoco
from mujoco.egl import GLContext
import numpy as np
from OpenGL import GL
from PIL import Image

from check_reference_apartment_scene import make
from g1_dex3_demo import camera_settings


CAPTURE_CAMERAS = {
    'ego_view': 'robot0_head',
    'left_wrist': 'robot0_left_eye_in_hand',
    'right_wrist': 'robot0_eye_in_hand',
}


def stats(values):
    return dict(mean_ms=float(np.mean(values)), median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)), max_ms=float(np.max(values)),
                samples_ms=values)


def main(args):
    if (args.output_dir/'report.json').exists():
        raise FileExistsError('Use a fresh output directory for a new comparison')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = make('A05')
    gl_context = context = capture_renderer = None
    try:
        controller = env.robots[0].composite_controller
        model, data = controller.model, controller.data
        camera = mujoco.MjvCamera()
        camera_settings(camera, env)
        env.configure_viewer_camera(camera)
        original = {key: getattr(data, key).copy() for key in ('qpos', 'qvel', 'ctrl')}
        original_time = float(data.time)
        integration_state = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(model, data, integration_state, mujoco.mjtState.mjSTATE_INTEGRATION)

        gl_context = GLContext(args.width, args.height)
        gl_context.make_current()
        render_device = GL.glGetString(GL.GL_RENDERER).decode()
        gl_vendor = GL.glGetString(GL.GL_VENDOR).decode()
        gl_version = GL.glGetString(GL.GL_VERSION).decode()
        print(f'GL_RENDERER: {render_device}', flush=True)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_resizeOffscreen(args.width, args.height, context)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, context)
        if context.currentBuffer != mujoco.mjtFramebuffer.mjFB_OFFSCREEN:
            raise RuntimeError('EGL offscreen framebuffer is unavailable')
        viewport = mujoco.MjrRect(0, 0, args.width, args.height)
        option = mujoco.MjvOption()
        option.geomgroup[0] = 0  # Match G1Viewer and CaptureStream.
        main_scene = mujoco.MjvScene(model, maxgeom=20000)
        # Match the application: capture owns a separate renderer and context,
        # not the main window's framebuffer or shadow-map resources.
        capture_renderer = mujoco.Renderer(model, height=480, width=640)
        full_flags = main_scene.flags.copy()
        capture_flags = capture_renderer.scene.flags.copy()
        fast_flags = full_flags.copy()
        fast_flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        fast_flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False

        def update(scene, view):
            mujoco.mjv_updateScene(model, data, option, None, view,
                                  mujoco.mjtCatBit.mjCAT_ALL, scene)

        def pixels(scene, rectangle):
            gl_context.make_current()
            mujoco.mjr_render(rectangle, scene, context)
            GL.glFinish()
            rgb = np.empty((rectangle.height, rectangle.width, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(rgb, None, rectangle, context)
            return rgb[::-1].copy()

        def capture_images():
            images = {}
            for name, sensor in CAPTURE_CAMERAS.items():
                capture_renderer.update_scene(data, camera=sensor, scene_option=option)
                images[name] = capture_renderer.render().copy()
                GL.glFinish()
                np.testing.assert_array_equal(capture_renderer.scene.flags, capture_flags)
            return images

        capture_images()  # Initialize capture resources before saving its reference.
        captured_before = capture_images()
        gl_context.make_current()
        times = {name: {'total_ms': [], 'scene_update_ms': [], 'draw_with_gpu_finish_ms': []}
                 for name in ('full', 'fast')}
        # Alternate modes and reverse their order each iteration to reduce
        # bias from thermal drift or work from another desktop application.
        for iteration in range(args.warmup+args.frames):
            order = ('full', 'fast') if iteration % 2 == 0 else ('fast', 'full')
            for name in order:
                main_scene.flags[:] = full_flags if name == 'full' else fast_flags
                GL.glFinish()
                started = time.perf_counter()
                update(main_scene, camera)
                updated = time.perf_counter()
                mujoco.mjr_render(viewport, main_scene, context)
                GL.glFinish()
                completed = time.perf_counter()
                if iteration >= args.warmup:
                    times[name]['total_ms'].append((completed-started)*1000)
                    times[name]['scene_update_ms'].append((updated-started)*1000)
                    times[name]['draw_with_gpu_finish_ms'].append((completed-updated)*1000)
                np.testing.assert_array_equal(main_scene.flags,
                                              full_flags if name == 'full' else fast_flags)

        screenshots = {}
        for name, flags in (('full', full_flags), ('fast', fast_flags)):
            main_scene.flags[:] = flags
            update(main_scene, camera)
            screenshots[name] = pixels(main_scene, viewport)
            Image.fromarray(screenshots[name]).save(args.output_dir/f'main_{name}.png')
            captured_after = capture_images()
            for sensor, before in captured_before.items():
                np.testing.assert_array_equal(captured_after[sensor], before,
                                              err_msg=f'{sensor} changed under {name} main flags')

        state_after = np.empty_like(integration_state)
        mujoco.mj_getState(model, data, state_after, mujoco.mjtState.mjSTATE_INTEGRATION)
        np.testing.assert_array_equal(state_after, integration_state)
        assert float(data.time) == original_time
        for key, value in original.items():
            np.testing.assert_array_equal(getattr(data, key), value)
        for sensor, rgb in captured_before.items():
            Image.fromarray(rgb).save(args.output_dir/f'capture_{sensor}.png')
        mean_full = float(np.mean(times['full']['total_ms']))
        mean_fast = float(np.mean(times['fast']['total_ms']))
        report = dict(
            status='passed', real_A05_model=True, backend='EGL',
            GL_RENDERER=render_device, GL_VENDOR=gl_vendor, GL_VERSION=gl_version,
            software_renderer=any(token in render_device.lower()
                                  for token in ('llvmpipe', 'softpipe', 'software')),
            viewport=[args.width, args.height], native_capture_resolution=[640, 480],
            measured_frames_per_mode=args.frames, warmup_frames_per_mode=args.warmup,
            timing_method='mjv_updateScene + mjr_render + glFinish; excludes RGB readback and UI',
            timing_order='paired full/fast with alternating first mode',
            camera=dict(lookat=camera.lookat.tolist(), distance=float(camera.distance),
                        azimuth=float(camera.azimuth), elevation=float(camera.elevation)),
            full={key: stats(value) for key, value in times['full'].items()},
            fast={key: stats(value) for key, value in times['fast'].items()},
            mean_completed_draw_reduction_percent=(1-mean_fast/mean_full)*100,
            main_RGB_differs=bool(np.any(screenshots['full'] != screenshots['fast'])),
            capture_RGB_unchanged_under_both_main_modes=True,
            capture_sha256={sensor: hashlib.sha256(rgb.tobytes()).hexdigest()
                            for sensor, rgb in captured_before.items()},
            physical_integration_state_unchanged=True,
            live_SONIC_PICO_tested=False, end_to_end_FPS_tested=False,
        )
        (args.output_dir/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps({key: value for key, value in report.items()
                          if key not in ('full', 'fast')}, indent=2))
        print(json.dumps({name: {metric: {key: value for key, value in result.items()
                                         if key != 'samples_ms'}
                                for metric, result in report[name].items()}
                          for name in ('full', 'fast')}, indent=2))
    finally:
        if capture_renderer is not None:
            capture_renderer.close()
        if context is not None:
            gl_context.make_current()
            context.free()
        if gl_context is not None:
            gl_context.free()
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--width', type=int, default=1044)
    parser.add_argument('--height', type=int, default=900)
    parser.add_argument('--frames', type=int, default=30)
    parser.add_argument('--warmup', type=int, default=5)
    args = parser.parse_args()
    if min(args.width, args.height, args.frames, args.warmup) <= 0:
        parser.error('Dimensions and frame counts must be positive')
    main(args)
