"""Optional, read-only close-up using the main viewer's existing GPU assets.

Render at most 640x480 into the main MjrContext's offscreen buffer, then copy
the pixels into a tiny independent window. No second apartment MjrContext,
capture stream, physics step or controller is created.
"""
import ctypes
import time

import cv2
import glfw
import mujoco
import numpy as np


def should_render_closeup(now, last_render, lag, cost, *, max_fps=10., busy=False):
    """Lowest priority: <=10% measured render duty, with extra lag backoff."""
    if busy or lag >= .08 or max(0., lag) + cost >= .12:
        return False
    interval = max(1. / max_fps, cost / .10)
    if lag >= .05:
        interval = max(interval, .5)
    elif lag >= .02:
        interval = max(interval, .2)
    return now - last_render >= interval - 1e-9


def task_target_body(model, env):
    name = getattr(env, 'task_definition', {}).get('object')
    if name and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0:
        return name
    return None  # Generic scenes follow the midpoint of the two hands.


def can_borrow_main_slot(now, main_age, last_closeup, lag):
    """Occasionally exchange a fresh main-view frame for a close-up frame.

    Recovery cameras + main can otherwise occupy every 50 Hz control tick.
    A recent main image and >=250 ms since close-up bound this exchange.
    """
    return main_age <= .06 and now-last_closeup >= .25-1e-9 and lag < .05


class CloseupWindow:
    def __init__(self, viewer, target_body=None, *, max_fps=10.):
        if not np.isfinite(max_fps) or not 1 <= max_fps <= 15:
            raise ValueError('Close-up FPS must be between 1 and 15')
        self.viewer = viewer
        self.model, self.data = viewer.model, viewer.data
        self.max_fps = float(max_fps)
        self.window = self.context = None
        self.enabled = True
        self.target_body = (mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, target_body)
                            if target_body else -1)
        if target_body and self.target_body < 0:
            raise ValueError(f'Unknown close-up body: {target_body}')
        self.target_name = target_body or 'hands'
        self.hand_sites = [sid for side in ('left', 'right')
                           for sid in [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE,
                                                       f'gripper0_{side}_grip_site')]
                           if sid >= 0]
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[0] = 0
        self.scene = mujoco.MjvScene(self.model, maxgeom=20000)
        for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
            self.scene.flags[flag] = False
        # Do not resize the shared buffer or modify model.vis. Respect small
        # offscreen buffers used by other environments, including HiDPI.
        scale = min(1., viewer.context.offWidth / 640., viewer.context.offHeight / 480.)
        self.width, self.height = max(1, int(640*scale)), max(1, int(480*scale))
        self.pixels = np.empty((self.height, self.width, 3), dtype=np.uint8)
        self.base_azimuth = float(viewer.cam.azimuth)
        self.follow = True
        self.preset = 0
        self.last_render = -float('inf')
        self.last_follow = None
        self.last_title = -float('inf')
        self.cost = self.last_cost = 0.
        self.frames = self.budget_skips = 0
        self.total_render_s = self.max_render_s = 0.
        self.error = None
        self.set_preset(0)
        previous = glfw.get_current_context()
        try:
            glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
            glfw.window_hint(glfw.FOCUSED, glfw.FALSE)
            self.window = glfw.create_window(640, 480, 'G1 interaction close-up | F7 hide', None, None)
            if self.window is None:
                raise RuntimeError('Could not create close-up window')
            glfw.make_context_current(self.window)
            glfw.swap_interval(0)
            self.context = mujoco.MjrContext(mujoco.MjModel.from_xml_string('<mujoco/>'),
                                             mujoco.mjtFontScale.mjFONTSCALE_100)
            self.last_mouse = glfw.get_cursor_pos(self.window)
            glfw.set_key_callback(self.window, self._key)
            glfw.set_window_close_callback(self.window, self._hide)
            glfw.set_window_focus_callback(self.window, viewer._focus)
            glfw.set_cursor_pos_callback(self.window, self._mouse)
            glfw.set_scroll_callback(self.window, self._scroll)
            # Warm scene/render shaders before SONIC starts its independent
            # clock. The second sample estimates recurring rather than cold cost.
            self._draw(time.monotonic())
            self._draw(time.monotonic())
            self.cost = self.last_cost
        except BaseException:
            self.close()
            raise
        finally:
            glfw.window_hint(glfw.FOCUSED, glfw.TRUE)
            glfw.make_context_current(previous)

    def target_point(self):
        if self.target_body >= 0:
            # Stable object focus: no contact-dependent hand switching or
            # camera rotation when a finger touches/releases the object.
            return self.data.xipos[self.target_body].copy()
        if self.hand_sites:
            return self.data.site_xpos[self.hand_sites].mean(axis=0)
        return self.viewer.cam.lookat.copy()

    def recenter(self):
        self.follow = True
        self.cam.lookat[:] = self.target_point()
        self.last_follow = None

    def set_preset(self, index):
        self.preset = index % 3
        azimuth, elevation = ((self.base_azimuth, -35.),
                              (self.base_azimuth + 45., -8.),
                              (self.base_azimuth, -89.))[self.preset]
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azimuth, elevation, .85
        self.recenter()

    def handle_key(self, key):
        if key == glfw.KEY_F7:
            self.set_visible(not self.enabled or bool(glfw.get_window_attrib(self.window, glfw.ICONIFIED)))
        elif key == glfw.KEY_F8:
            self.set_preset(self.preset + 1)
        elif key == glfw.KEY_F9:
            self.follow = not self.follow
            self.last_follow = None
        elif key == glfw.KEY_F10:
            self.recenter()
        else:
            return False
        return True

    def _key(self, window, key, scancode, action, mods):
        if action == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                self._hide(window)
                return
            if self.handle_key(key):
                return
        # Forward discrete shortcuts such as R and hand-selection function keys.
        # Keyboard walking polls the main window; PICO control is independent.
        # Local Esc only hides the close-up, never exits the simulation.
        self.viewer._key(self.viewer.window, key, scancode, action, mods)

    def _hide(self, window):
        self.set_visible(False)

    def set_visible(self, visible):
        self.enabled = bool(visible)
        glfw.set_window_should_close(self.window, False)
        if visible:
            glfw.show_window(self.window)
            glfw.restore_window(self.window)
            self.last_follow = None
        else:
            glfw.hide_window(self.window)
            self.viewer.held_keys.clear()

    def _mouse(self, window, x, y):
        dx, dy = x-self.last_mouse[0], y-self.last_mouse[1]
        self.last_mouse = (x, y)
        left = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
        right = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
        middle = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS
        if not (left or right or middle):
            return
        shift = (glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS or
                 glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS)
        if right:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
            self.follow = False  # A manual pan must not be undone next frame.
        elif left:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        else:
            action = mujoco.mjtMouse.mjMOUSE_ZOOM
        height = max(1, glfw.get_window_size(window)[1])
        mujoco.mjv_moveCamera(self.model, action, dx/height, dy/height, self.scene, self.cam)
        self.cam.distance = np.clip(self.cam.distance, .15, 3.)

    def _scroll(self, window, xoffset, yoffset):
        mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                             0, -.05*yoffset, self.scene, self.cam)
        self.cam.distance = np.clip(self.cam.distance, .15, 3.)

    def sync(self, *, now=None, lag=0., busy=False, live=True):
        if (self.window is None or not self.enabled or self.error
                or not glfw.get_window_attrib(self.window, glfw.VISIBLE)
                or glfw.get_window_attrib(self.window, glfw.ICONIFIED)
                or min(glfw.get_framebuffer_size(self.window)) <= 0):
            return False
        now = time.monotonic() if now is None else now
        due = should_render_closeup(now, self.last_render, lag if live else 0.,
                                    self.cost if live else 0.,
                                    max_fps=self.max_fps, busy=busy)
        # An isolated slow swap must not permanently latch the observer off.
        # Use smoothed cost for headroom, but wait out the most recent draw's
        # duty budget before trying again. Sustained expensive rendering waits
        # for paused/result inspection to refresh the cost estimate safely.
        due &= now-self.last_render >= self.last_cost/.10-1e-9
        if not live:
            # Frozen physics needs no lag protection, but retains the same
            # measured duty budget. Even a slow renderer can inspect the result.
            due = (not busy and now-self.last_render >=
                   max(1./self.max_fps, max(self.cost, self.last_cost)/.10)-1e-9)
        if now-self.last_title >= .5:
            state = 'FOLLOW' if self.follow else 'LOCKED'
            if live and (lag >= .08 or max(0., lag)+self.cost >= .12):
                state += ' | LOAD PAUSED (Menu: inspect)'
            age = max(0., now-self.last_render)
            glfw.set_window_title(self.window,
                f'G1 close-up | {self.target_name} | {state} | image age {age:.1f}s | F7 hide')
            self.last_title = now
        if not due:
            self.budget_skips += 1
            return False
        self._draw(now)
        return True

    def _draw(self, now):
        started = time.monotonic()
        if self.follow:
            target = self.target_point()
            dt = 1. if self.last_follow is None else max(0., now-self.last_follow)
            self.cam.lookat[:] += (target-self.cam.lookat) * (1.-np.exp(-dt/.08))
            self.last_follow = now
        previous = glfw.get_current_context()
        shared = self.viewer.context
        previous_buffer = shared.currentBuffer
        try:
            glfw.make_context_current(self.viewer.window)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, shared)
            if shared.currentBuffer != mujoco.mjtFramebuffer.mjFB_OFFSCREEN:
                raise RuntimeError('Main viewer has no offscreen buffer for close-up')
            rect = mujoco.MjrRect(0, 0, self.width, self.height)
            mujoco.mjv_updateScene(self.model, self.data, self.opt, None, self.cam,
                                  mujoco.mjtCatBit.mjCAT_ALL, self.scene)
            mujoco.mjr_render(rect, self.scene, shared)
            mujoco.mjr_readPixels(self.pixels, None, rect, shared)
        finally:
            glfw.make_context_current(self.viewer.window)
            mujoco.mjr_setBuffer(previous_buffer, shared)
            glfw.make_context_current(previous)
        try:
            glfw.make_context_current(self.window)
            width, height = glfw.get_framebuffer_size(self.window)
            rect = mujoco.MjrRect(0, 0, width, height)
            mujoco.mjr_rectangle(rect, .03, .04, .06, 1.)
            scale = min(width/self.width, height/self.height)
            w, h = max(1, int(self.width*scale)), max(1, int(self.height*scale))
            pixels = (self.pixels if (w, h) == (self.width, self.height) else
                      cv2.resize(self.pixels, (w, h), interpolation=cv2.INTER_LINEAR))
            mujoco.mjr_drawPixels(np.ascontiguousarray(pixels).ravel(), None,
                                 mujoco.MjrRect((width-w)//2, (height-h)//2, w, h), self.context)
            preset = ('OBLIQUE', 'SIDE', 'TOP')[self.preset]
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                rect, f'{preset} | {"FOLLOW" if self.follow else "LOCKED"} | max {self.max_fps:g} fps\n'
                'F8: view  F9: lock/follow  F10: recenter\n'
                'Mouse: orbit / pan (locks) / zoom | F7 / Esc: hide', '', self.context)
            glfw.swap_buffers(self.window)
        finally:
            glfw.make_context_current(previous)
        self.last_render = now
        self.last_cost = time.monotonic()-started
        self.cost = .8*self.cost + .2*self.last_cost
        self.total_render_s += self.last_cost
        self.max_render_s = max(self.max_render_s, self.last_cost)
        self.frames += 1

    def diagnostics(self):
        return dict(target=self.target_name, resolution=[self.width, self.height],
                    max_fps=self.max_fps, frames=self.frames, budget_skips=self.budget_skips,
                    mean_render_s=self.total_render_s/max(1, self.frames),
                    max_render_s=self.max_render_s, estimated_render_s=self.cost,
                    enabled=self.enabled, error=self.error, shared_scene_assets=True)

    def close(self):
        previous = glfw.get_current_context()
        own = self.window
        try:
            if own is not None:
                glfw.make_context_current(own)
            if self.context is not None:
                self.context.free()
                self.context = None
            if own is not None:
                glfw.destroy_window(own)
                self.window = None
        finally:
            same = (bool(previous) and bool(own) and
                    ctypes.cast(previous, ctypes.c_void_p).value == ctypes.cast(own, ctypes.c_void_p).value)
            glfw.make_context_current(None if same else previous)
