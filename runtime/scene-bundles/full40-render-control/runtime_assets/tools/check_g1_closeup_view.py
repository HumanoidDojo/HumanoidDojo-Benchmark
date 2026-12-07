"""Close-up GLFW/context/input checks on an isolated test display.

Run under Xvfb, never on the operator's live display. --native additionally
checks the real A05 scene. No simulation steps, DDS, sockets, or PICO are used.
The minimized branch injects ICONIFIED because plain Xvfb has no window manager.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ['MUJOCO_GL'] = 'glfw'
os.environ['PYOPENGL_PLATFORM'] = 'glx'
import glfw
import mujoco
import numpy as np
from OpenGL import GL
from PIL import Image

from g1_closeup_view import CloseupWindow, should_render_closeup, task_target_body
from g1_viewer import G1Viewer


CAMERAS = ('robot0_head', 'robot0_left_eye_in_hand', 'robot0_eye_in_hand')
PHYSICS = ('qpos', 'qvel', 'ctrl', 'qacc_warmstart')
XML = '''<mujoco>
  <visual><global offwidth="320" offheight="240"/></visual>
  <default><geom group="1"/></default>
  <worldbody>
    <light pos="0 -1 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="3 3 .1" rgba=".2 .25 .3 1"/>
    <geom name="desk" type="box" pos="0 0 .65" size=".45 .35 .04" rgba=".6 .4 .2 1"/>
    <body name="task_toy" pos="0 0 .82">
      <freejoint name="toy_free"/>
      <geom type="ellipsoid" pos=".02 0 .01" size=".07 .035 .10" mass=".2" rgba=".95 .3 .15 1"/>
    </body>
    <body name="left_hand" pos="-.18 0 .85">
      <geom type="sphere" size=".04" rgba=".2 .7 .95 1"/>
      <site name="gripper0_left_grip_site" size=".005"/>
    </body>
    <body name="right_hand" pos=".18 0 .85">
      <geom type="sphere" size=".04" rgba=".3 .95 .4 1"/>
      <site name="gripper0_right_grip_site" size=".005"/>
    </body>
    <body name="motor_fixture" pos="0 .5 .9">
      <joint name="hinge" type="hinge" axis="0 0 1"/>
      <geom type="box" size=".06 .02 .04" mass=".1" rgba=".7 .7 .1 1"/>
    </body>
    <camera name="robot0_head" mode="targetbody" target="task_toy" pos="0 -1.2 1.5"/>
    <camera name="robot0_left_eye_in_hand" mode="targetbody" target="task_toy" pos="-.5 -.4 1.1"/>
    <camera name="robot0_eye_in_hand" mode="targetbody" target="task_toy" pos=".5 -.4 1.1"/>
  </worldbody>
  <actuator><motor joint="hinge"/></actuator>
</mujoco>'''


def pointer(window):
    return ctypes.cast(window, ctypes.c_void_p).value if window else None


def camera_state(camera):
    return np.r_[camera.lookat.copy(), camera.azimuth, camera.elevation, camera.distance,
                 camera.type, camera.fixedcamid, camera.trackbodyid]


def schedule_checks():
    cases = ((0., 0., 100), (.020, 0., 50), (.050, 0., 20),
             (0., .020, 50), (.079, 0., 20), (.080, 0., 0))
    counts = []
    for lag, cost, expected in cases:
        last = 0.
        frames = 0
        for step in range(1, 501):
            now = step*.02
            if should_render_closeup(now, last, lag, cost, max_fps=10.):
                last = now
                frames += 1
        assert frames == expected, (lag, cost, frames, expected)
        counts.append(dict(lag_s=lag, cost_s=cost, frames_per_10_simulated_s=frames))
    assert not should_render_closeup(100., 0., 0., 0., busy=True)
    assert not should_render_closeup(100., 0., 0., .120)
    assert not should_render_closeup(100., 0., .050, .070)
    return dict(status='passed', synthetic_clock_only=True, cases=counts,
                busy_and_headroom_guard=True)


def snapshot_window(window, context, action, destination):
    captured = []
    swap = glfw.swap_buffers

    def save_before_swap(current):
        if pointer(current) == pointer(window):
            width, height = glfw.get_framebuffer_size(current)
            pixels = np.empty((height, width, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(pixels, None, mujoco.MjrRect(0, 0, width, height), context)
            captured.append(pixels[::-1].copy())
        swap(current)

    with patch.object(glfw, 'swap_buffers', save_before_swap):
        action()
    assert len(captured) == 1, 'Expected one repaint of the requested window'
    assert np.std(captured[0]) > 3., 'Window framebuffer is blank'
    Image.fromarray(captured[0]).save(destination)
    return captured[0]


def check_model(model, data, env, output, *, native=False):
    output.mkdir(parents=True, exist_ok=False)
    frozen = {key: getattr(data, key).copy() for key in PHYSICS}
    frozen_time = float(data.time)
    offscreen = (model.vis.global_.offwidth, model.vis.global_.offheight)
    viewer = renderer = None
    keys = []
    try:
        target = task_target_body(model, env)
        assert target == 'task_toy'
        toy = model.body(target).id
        assert task_target_body(model, SimpleNamespace(task_definition={})) is None
        assert task_target_body(model, SimpleNamespace(task_definition={'object': 'missing'})) is None
        viewer = G1Viewer(model, data, keys.append, vsync=False, tactile=False, fast_render=True)
        viewer.cam.lookat[:] = data.xipos[toy]
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 135., -30., 2.2
        viewer.help_text = 'Independent close-up validation fixture\n'
        initial_camera = camera_state(viewer.cam)
        initial_flags = viewer.scene.flags.copy()
        device = GL.glGetString(GL.GL_RENDERER).decode()
        # A real separate camera renderer checks that close-up buffer/context
        # changes leave recorded fixed-view RGB intact, including after errors.
        renderer = mujoco.Renderer(model, width=160, height=120)
        camera_opt = mujoco.MjvOption()
        camera_opt.geomgroup[0] = 0

        def fixed_images():
            images = {}
            for camera in CAMERAS:
                renderer.update_scene(data, camera=camera, scene_option=camera_opt)
                images[camera] = renderer.render().copy()
            return images

        camera_before = fixed_images()
        for name, pixels in camera_before.items():
            Image.fromarray(pixels).save(output/f'{name}.png')
        previous = pointer(glfw.get_current_context())
        contexts = []
        make_context = mujoco.MjrContext

        def record_context(context_model, *args, **kwargs):
            contexts.append(context_model.ngeom)
            return make_context(context_model, *args, **kwargs)

        with patch.object(mujoco, 'MjrContext', record_context):
            viewer.attach_closeup(target, max_fps=10.)
        closeup = viewer.closeup_window
        assert contexts == [0], 'Close-up loaded a second full-scene GPU context'
        assert pointer(glfw.get_current_context()) == previous
        assert pointer(closeup.window) != pointer(viewer.window)
        assert closeup.context is not viewer.context
        assert 0 < closeup.width <= min(640, viewer.context.offWidth)
        assert 0 < closeup.height <= min(480, viewer.context.offHeight)
        np.testing.assert_array_equal(closeup.target_point(), data.xipos[toy])
        np.testing.assert_array_equal(camera_state(viewer.cam), initial_camera)
        np.testing.assert_array_equal(viewer.scene.flags, initial_flags)
        assert closeup.frames == 2, 'Startup should warm the close-up before teleoperation'
        assert not closeup.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]
        assert not closeup.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]
        try:
            viewer.attach_closeup(target)
            raise AssertionError('A duplicate close-up was accepted')
        except ValueError:
            pass

        # X11 applies window placement asynchronously; settle once before RGB
        # comparisons, then keep the dimensions/camera/physical state fixed.
        viewer.sync()
        mx, _ = glfw.get_window_pos(viewer.window)
        mw, _ = glfw.get_window_size(viewer.window)
        cx, _ = glfw.get_window_pos(closeup.window)
        assert mx+mw <= cx, 'Close-up overlaps the main scene at initial placement'
        main_before = snapshot_window(viewer.window, viewer.context, viewer.sync, output/'main-before.png')
        now = closeup.last_render+10.
        snapshot_window(closeup.window, closeup.context, lambda: closeup._draw(now),
                        output/'closeup-oblique.png')
        for preset, label in ((1, 'side'), (2, 'top')):
            viewer._key(viewer.window, glfw.KEY_F8, 0, glfw.PRESS, 0)
            assert closeup.preset == preset
            now += 10.
            snapshot_window(closeup.window, closeup.context, lambda: closeup._draw(now),
                            output/f'closeup-{label}.png')
        assert keys == [], 'Camera-only shortcuts reached the robot controller'
        np.testing.assert_array_equal(camera_state(viewer.cam), initial_camera)

        # Every shared-buffer state and foreign current context must survive
        # close-up drawing. Use pointer values, not ctypes wrapper identity.
        for buffer in (mujoco.mjtFramebuffer.mjFB_WINDOW, mujoco.mjtFramebuffer.mjFB_OFFSCREEN):
            glfw.make_context_current(viewer.window)
            mujoco.mjr_setBuffer(buffer, viewer.context)
            renderer._gl_context.make_current()
            previous = pointer(glfw.get_current_context())
            now += 10.
            closeup._draw(now)
            assert pointer(glfw.get_current_context()) == previous
            assert viewer.context.currentBuffer == buffer
        glfw.make_context_current(viewer.window)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, viewer.context)

        # Render failure must restore both the shared framebuffer and the
        # foreign current context; this test never injects a physics failure.
        for function in ('mjr_render', 'mjr_drawPixels'):
            renderer._gl_context.make_current()
            previous = pointer(glfw.get_current_context())
            saved_buffer = viewer.context.currentBuffer
            with patch.object(mujoco, function, side_effect=RuntimeError('injected close-up draw failure')):
                try:
                    closeup._draw(now+10.)
                    raise AssertionError('Expected injected draw failure')
                except RuntimeError as exc:
                    assert str(exc) == 'injected close-up draw failure'
            assert pointer(glfw.get_current_context()) == previous
            assert viewer.context.currentBuffer == saved_buffer

        # Hide/close/Esc only hide this window; R retains the existing control
        # routing. None of these paths may close or pause the main simulation.
        viewer._key(viewer.window, glfw.KEY_F7, 0, glfw.PRESS, 0)
        assert not closeup.enabled and not glfw.get_window_attrib(closeup.window, glfw.VISIBLE)
        with patch.object(closeup, '_draw', side_effect=AssertionError('Hidden window rendered')):
            assert not closeup.sync(now=now+100.)
        viewer._key(viewer.window, glfw.KEY_F7, 0, glfw.PRESS, 0)
        assert closeup.enabled and glfw.get_window_attrib(closeup.window, glfw.VISIBLE)
        glfw.set_window_should_close(closeup.window, True)
        closeup._hide(closeup.window)
        assert not closeup.enabled and not glfw.window_should_close(closeup.window)
        assert viewer.is_running()
        closeup.set_visible(True)
        closeup._key(closeup.window, glfw.KEY_ESCAPE, 0, glfw.PRESS, 0)
        assert not closeup.enabled and viewer.is_running()
        closeup.set_visible(True)
        closeup._key(closeup.window, glfw.KEY_R, 0, glfw.PRESS, 0)
        closeup._key(closeup.window, glfw.KEY_R, 0, glfw.RELEASE, 0)
        assert keys == [glfw.KEY_R] and not viewer.held_keys

        glfw.hide_window(closeup.window)
        with patch.object(closeup, '_draw', side_effect=AssertionError('Invisible window rendered')):
            assert not closeup.sync(now=now+100.)
        closeup.set_visible(True)
        get_attrib = glfw.get_window_attrib

        def iconified(window, attribute):
            if pointer(window) == pointer(closeup.window) and attribute == glfw.ICONIFIED:
                return glfw.TRUE
            return get_attrib(window, attribute)

        with patch.object(glfw, 'get_window_attrib', iconified), \
             patch.object(closeup, '_draw', side_effect=AssertionError('Minimized window rendered')):
            assert not closeup.sync(now=now+100.)
        with patch.object(glfw, 'get_framebuffer_size', return_value=(0, 0)), \
             patch.object(closeup, '_draw', side_effect=AssertionError('Zero-size window rendered')):
            assert not closeup.sync(now=now+100.)
        with patch.object(closeup, '_draw', side_effect=AssertionError('Busy/overdue rendering admitted')):
            assert not closeup.sync(now=now+100., busy=True)
            assert not closeup.sync(now=now+100., lag=.08, live=True)

        # Independent mouse orbit/pan/zoom, followed by lock/recenter. No input
        # changes the main view or simulation coordinates.
        closeup.set_preset(0)
        distance = closeup.cam.distance
        closeup._scroll(closeup.window, 0., 1.)
        assert closeup.cam.distance != distance
        closeup.last_mouse = (100., 100.)
        before = camera_state(closeup.cam)
        with patch.object(glfw, 'get_mouse_button',
                          side_effect=lambda window, button: glfw.PRESS if button == glfw.MOUSE_BUTTON_LEFT else glfw.RELEASE), \
             patch.object(glfw, 'get_key', return_value=glfw.RELEASE):
            closeup._mouse(closeup.window, 125., 115.)
        assert not np.array_equal(camera_state(closeup.cam), before)
        lookat = closeup.cam.lookat.copy()
        with patch.object(glfw, 'get_mouse_button',
                          side_effect=lambda window, button: glfw.PRESS if button == glfw.MOUSE_BUTTON_RIGHT else glfw.RELEASE), \
             patch.object(glfw, 'get_key', return_value=glfw.RELEASE):
            closeup._mouse(closeup.window, 145., 140.)
        assert not np.array_equal(closeup.cam.lookat, lookat) and not closeup.follow
        viewer._key(viewer.window, glfw.KEY_F10, 0, glfw.PRESS, 0)
        np.testing.assert_array_equal(closeup.cam.lookat, data.xipos[toy])
        assert closeup.follow
        viewer._key(viewer.window, glfw.KEY_F9, 0, glfw.PRESS, 0)
        assert not closeup.follow
        locked = closeup.cam.lookat.copy()
        with patch.object(closeup, 'target_point', return_value=locked+np.array([.1, 0., 0.])):
            closeup._draw(now+20.)
            np.testing.assert_array_equal(closeup.cam.lookat, locked)
            viewer._key(viewer.window, glfw.KEY_F10, 0, glfw.PRESS, 0)
            np.testing.assert_array_equal(closeup.cam.lookat, locked+[.1, 0., 0.])
        closeup.set_preset(0)
        np.testing.assert_array_equal(camera_state(viewer.cam), initial_camera)

        # Exercise the exception-isolation wrapper without touching DDS or a
        # controller. A failed auxiliary view cannot stop the main window.
        with patch.object(closeup, 'sync', side_effect=RuntimeError('fixture renderer fault')):
            assert not viewer.sync_closeup()
        assert closeup.error == 'fixture renderer fault' and not closeup.enabled and viewer.is_running()
        closeup.error = None
        closeup.set_visible(True)
        assert keys == [glfw.KEY_R]

        main_after = snapshot_window(viewer.window, viewer.context, viewer.sync, output/'main-after.png')
        np.testing.assert_array_equal(main_after, main_before)
        camera_after = fixed_images()
        for name in CAMERAS:
            np.testing.assert_array_equal(camera_after[name], camera_before[name])
        for key, value in frozen.items():
            np.testing.assert_array_equal(getattr(data, key), value)
        assert float(data.time) == frozen_time
        assert (model.vis.global_.offwidth, model.vis.global_.offheight) == offscreen
        np.testing.assert_array_equal(viewer.scene.flags, initial_flags)
        report = dict(status='passed', native_A05=native, target=target,
                      target_tracks_center_of_mass=True, physical_state_bitwise_unchanged=True,
                      simulation_time_unchanged=True, no_simulation_steps=True,
                      shared_scene_GPU_assets=True, created_context_geometry_counts=contexts,
                      shared_buffer_and_GL_context_restored=True,
                      render_failure_restores_context=True, main_RGB_unchanged=True,
                      three_fixed_camera_RGB_unchanged=True, independent_mouse_and_presets=True,
                      F7_toggle_F8_presets_F9_lock_F10_recenter=True,
                      close_button_and_Esc_only_hide=True, R_forwarded=True,
                      hidden_and_minimized_do_not_render=True,
                      iconified_test_uses_injected_window_attribute=True,
                      optional_renderer_failure_keeps_main_window_running=True,
                      initial_windows_do_not_overlap=True, render_device=device,
                      live_SONIC_PICO_tested=False, diagnostics=closeup.diagnostics())

        # Closing while another context is current must restore it. Recreate
        # once to test viewer-owned cleanup while the close-up itself is current.
        glfw.make_context_current(viewer.window)
        main_pointer = pointer(viewer.window)
        closeup.close()
        assert pointer(glfw.get_current_context()) == main_pointer
        assert closeup.window is None and closeup.context is None and viewer.is_running()
        viewer.closeup_window = None
        viewer.attach_closeup(target)
        owned = viewer.closeup_window
        # Dispose of the independent capture renderer before glfw.terminate.
        renderer.close()
        renderer = None
        glfw.make_context_current(owned.window)
        viewer.close()
        assert owned.window is None and owned.context is None
        assert viewer.window is None and viewer.context is None and viewer.closeup_window is None
        report['close_restores_foreign_context_and_owner_cleans_all'] = True
        viewer = None
        return report
    finally:
        if renderer is not None:
            renderer.close()
        if viewer is not None:
            viewer.close()


def main(output, native=False):
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='failed', schedule=schedule_checks(), no_hardware_started=True)
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    data.qvel[:] = np.linspace(.001, .007, model.nv)
    data.ctrl[:] = .123
    mujoco.mj_forward(model, data)
    report['minimal_model'] = check_model(model, data,
        SimpleNamespace(task_definition={'object': 'task_toy'}), output/'minimal')
    if native:
        from check_reference_apartment_scene import make
        env = make('A05')
        try:
            controller = env.robots[0].composite_controller
            report['native_A05'] = check_model(controller.model, controller.data, env,
                                               output/'native-A05', native=True)
        finally:
            env.close()
    report['status'] = 'passed'
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--native', action='store_true')
    args = parser.parse_args()
    main(args.output_dir, native=args.native)
