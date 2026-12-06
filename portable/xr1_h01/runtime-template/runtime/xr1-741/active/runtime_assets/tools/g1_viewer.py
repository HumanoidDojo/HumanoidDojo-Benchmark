"""MuJoCo display with robot-control keys and mouse-only camera controls.

The stock passive viewer handles its own keyboard shortcuts before forwarding
keys, so robot commands such as 1, 2, W and R also change rendering settings.
This window owns the callbacks to keep every robot command unambiguous.
"""

from contextlib import nullcontext

import glfw
import mujoco


class G1Viewer:
    def __init__(self, model, data, key_callback, *, vsync=True, tactile=True, tactile_scale=5.,
                 fast_render=False, tactile_display=None, window_size=(1280, 900)):
        self.model = model
        self.data = data
        self.window_size = window_size
        self.key_callback = key_callback
        self.held_keys = set()
        self.window = None
        self.context = None
        self.status = ""
        self.scene_overlay = None
        self.camera_update = None
        self.camera_panel = None
        self.tactile_window = None
        self.closeup_window = None
        from g1_tactile_view import TactileDisplay
        self.tactile_display = tactile_display if tactile_display is not None else TactileDisplay(model, data, tactile_scale)
        self.tactile_display.enabled &= tactile
        self.help_text = (
            "G1 + Dex3-1: THREE fingers per hand\n"
            "1: right hand  |  2: left hand  |  N/M: open/close\n"
            "W/S A/D Q/E: walk  |  Space: stop  |  X/Z: crouch/stand\n"
            "I/K J/L U/O: move hand  |  T/G F/V C/B: rotate hand\n"
            "Hold: continuous hand motion  |  H: prepare arm  |  Y: lock/free orientation\n"
            "P: pick/place demo  |  R: reset  |  Esc: exit\n"
            "Mouse: drag to orbit / pan; scroll to zoom | F6: tactile map\n")
        if not glfw.init():
            raise RuntimeError("GLFW could not open a display; run from a graphical desktop.")
        try:
            # MuJoCo's offscreen GLFW renderer sets VISIBLE=0 globally.
            glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
            self.window = glfw.create_window(*window_size, "G1 + Unitree Dex3-1 (3 fingers / hand)", None, None)
            if self.window is None:
                raise RuntimeError("Could not create the G1 simulation window.")
            glfw.make_context_current(self.window)
            glfw.swap_interval(int(vsync))
            self.cam = mujoco.MjvCamera()
            self.opt = mujoco.MjvOption()
            self.opt.geomgroup[0] = 0
            self.scene = mujoco.MjvScene(model, maxgeom=20000)
            if fast_render:
                # These extra passes are display-only. Capture renderers keep
                # their original appearance, camera resolution and cadence.
                self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                self.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
            self.last_mouse = glfw.get_cursor_pos(self.window)
            glfw.set_key_callback(self.window, self._key)
            glfw.set_window_focus_callback(self.window, self._focus)
            glfw.set_cursor_pos_callback(self.window, self._mouse)
            glfw.set_scroll_callback(self.window, self._scroll)
        except BaseException:
            self.close()
            raise

    def _key(self, window, key, scancode, action, mods):
        if action == glfw.PRESS:
            if self.closeup_window is not None and self.closeup_window.handle_key(key):
                return
            if key == glfw.KEY_F6:
                self.tactile_display.enabled = not self.tactile_display.enabled
                if self.tactile_window is not None:
                    self.tactile_window.set_visible(self.tactile_display.enabled)
                return
            self.held_keys.add(key)
            self.key_callback(key)
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
        elif action == glfw.RELEASE:
            self.held_keys.discard(key)

    def _focus(self, window, focused):
        if not focused:
            self.held_keys.clear()

    def _mouse(self, window, x, y):
        dx, dy = x - self.last_mouse[0], y - self.last_mouse[1]
        previous = self.last_mouse
        self.last_mouse = (x, y)
        if not self._over_scene(x, y) or not self._over_scene(*previous):
            return
        left = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
        right = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
        middle = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS
        if not (left or right or middle):
            return
        shift = (glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS or
                 glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS)
        if right:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
        elif left:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        else:
            action = mujoco.mjtMouse.mjMOUSE_ZOOM
        height = max(1, glfw.get_window_size(window)[1])
        mujoco.mjv_moveCamera(self.model, action, dx / height, dy / height, self.scene, self.cam)

    def _scroll(self, window, xoffset, yoffset):
        if not self._over_scene(*glfw.get_cursor_pos(window)):
            return
        mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                             0, -0.05 * yoffset, self.scene, self.cam)

    def scene_viewport(self, width, height):
        if self.camera_panel is not None:
            return self.camera_panel.scene_viewport(width, height)
        return mujoco.MjrRect(0, 0, width, height)

    def arrange_windows(self):
        """Place the separate tactile window beside, rather than over, the scene."""
        monitor = glfw.get_primary_monitor()
        if monitor is None:
            return
        x, y, width, height = glfw.get_monitor_workarea(monitor)
        left, top, right, bottom = glfw.get_window_frame_size(self.window)
        gap = 12
        closeup = self.closeup_window
        tactile_width = min(340, max(240, width // 4)) if self.tactile_display.enabled else 0
        auxiliary_width = (min(640, max(320, width // 3)) if closeup is not None else tactile_width)
        tactile_frame = ((0, 0, 0, 0) if self.tactile_window is None else
                         glfw.get_window_frame_size(self.tactile_window.window))
        reserved = auxiliary_width + tactile_frame[0] + tactile_frame[2] + gap if auxiliary_width else 0
        w = min(max(1440, self.window_size[0]), max(320, width - left - right - 2 * gap - reserved))
        h = min(960, max(240, height - top - bottom - 2 * gap))
        glfw.set_window_size(self.window, w, h)
        glfw.set_window_pos(self.window, x + gap + left, y + gap + top)
        closeup_height = 0
        if closeup is not None:
            cl, ct, cr, cb = glfw.get_window_frame_size(closeup.window)
            closeup_height = min(480, max(180, int(auxiliary_width * .75)),
                                 max(180, height // 2 - ct - cb - 2 * gap))
            glfw.set_window_size(closeup.window, auxiliary_width, closeup_height)
            glfw.set_window_pos(closeup.window, x + gap + left + w + right + gap + cl,
                                y + gap + ct)
            closeup_height += ct + cb + gap
        if self.tactile_window is not None and tactile_width:
            glfw.set_window_size(self.tactile_window.window, tactile_width,
                                 min(620, max(180, height - closeup_height - tactile_frame[1] - tactile_frame[3] - 2 * gap)))
            glfw.set_window_pos(self.tactile_window.window,
                                x + gap + left + w + right + gap + tactile_frame[0],
                                y + gap + closeup_height + tactile_frame[1])

    def attach_closeup(self, target_body=None, *, max_fps=10.):
        from g1_closeup_view import CloseupWindow
        if self.closeup_window is not None:
            raise ValueError('A close-up window is already attached')
        self.closeup_window = CloseupWindow(self, target_body, max_fps=max_fps)
        self.arrange_windows()

    def sync_closeup(self, *, lag=0., busy=False, live=False, borrow_main_age=None):
        if self.closeup_window is None:
            return False
        if borrow_main_age is not None:
            import time
            from g1_closeup_view import can_borrow_main_slot
            if not can_borrow_main_slot(time.monotonic(), borrow_main_age,
                                        self.closeup_window.last_render, lag):
                return False
        try:
            return self.closeup_window.sync(lag=lag, busy=busy, live=live)
        except Exception as exc:
            # An optional inspection display must not terminate teleoperation
            # or discard its recording if its renderer fails.
            self.closeup_window.error = str(exc)
            self.closeup_window.set_visible(False)
            print(f'Close-up disabled: {exc}', flush=True)
            return False

    def _over_scene(self, x, y):
        # Cursor positions use logical window units, rendering uses framebuffer
        # pixels. Convert explicitly so the camera controls also work on HiDPI.
        ww, wh = glfw.get_window_size(self.window)
        fw, fh = glfw.get_framebuffer_size(self.window)
        if not ww or not wh or not fw or not fh:
            return False
        rect = self.scene_viewport(fw, fh)
        return (rect.left <= x * fw / ww < rect.left + rect.width and
                rect.bottom <= (wh - y) * fh / wh <= rect.bottom + rect.height)

    def lock(self):
        # Rendering, callbacks and physics all run on the caller's thread.
        return nullcontext()

    def is_running(self):
        return self.window is not None and not glfw.window_should_close(self.window)

    def sync(self, render=True):
        glfw.poll_events()
        if not self.is_running() or not render:
            return
        if self.camera_update is not None:
            self.camera_update()
        if self.tactile_display.enabled and self.tactile_window is None:
            from g1_tactile_view import TactileWindow
            self.tactile_window = TactileWindow(self.tactile_display)
            self.arrange_windows()
            glfw.poll_events()
        width, height = glfw.get_framebuffer_size(self.window)
        if width == 0 or height == 0:
            return
        if self.camera_panel is not None:
            self.camera_panel.refresh()
        # Offscreen camera rendering makes its own GL context current. Each
        # window must select its context before using its MjrContext objects.
        glfw.make_context_current(self.window)
        viewport = self.scene_viewport(width, height)
        mujoco.mjv_updateScene(self.model, self.data, self.opt, None, self.cam,
                              mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        if self.scene_overlay is not None:
            self.scene_overlay(self.scene)
        mujoco.mjr_render(viewport, self.scene, self.context)
        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
            viewport,
            self.help_text + self.status,
            "", self.context,
        )
        if self.camera_panel is not None:
            self.camera_panel.draw(width, height, self.context)
        glfw.swap_buffers(self.window)
        if self.tactile_window is not None:
            self.tactile_window.sync()

    def close(self):
        if self.closeup_window is not None:
            self.closeup_window.close()
            self.closeup_window = None
        if self.camera_panel is not None:
            self.camera_panel.close()
        if self.tactile_window is not None:
            self.tactile_window.close()
            self.tactile_window = None
        if self.context is not None:
            if self.window is not None:
                glfw.make_context_current(self.window)
            self.context.free()
            self.context = None
        if self.window is not None:
            glfw.destroy_window(self.window)
            self.window = None
        glfw.terminate()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
