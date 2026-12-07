"""Display-only taxel patches and a compact live force map (no physics writes)."""
import cv2
import mujoco
import numpy as np

from g1_tactile import SimTaxels
from g1_taxel_layout import load_layout


def force_color(force, scale=5.):
    stops = np.array([[.08, .13, .22], [.05, .65, .85], [.95, .8, .2], [1., .2, .12]])
    value = float(np.clip(force / scale, 0, 1)) * 3
    i = min(int(value), 2)
    return stops[i] * (1 - (value-i)) + stops[i+1] * (value-i)


class TactileDisplay:
    def __init__(self, model, data, scale=5., *, virtual_mounts=False):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Tactile color scale must be positive and finite')
        self.sampler = SimTaxels(model, data, virtual_mounts=virtual_mounts)
        self.model, self.data, self.scale = model, data, scale
        self.enabled = bool(self.sampler.valid.any())
        self.patches = load_layout()['patches']

    def scene(self, scene):
        if not self.enabled:
            return
        forces, valid = self.sampler.sample()
        for index, sid in enumerate(self.sampler.sites):
            if not self.sampler.valid[index] or scene.ngeom == scene.maxgeom:
                continue
            pos, rot, size = self.sampler.display_pose(index)
            pos += rot[:, 2] * (size[2] + .0005)
            size[2] = .0004
            color = force_color(forces[index], self.scale) if valid[index] else np.array([.5, .5, .5])
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, size, pos, rot.ravel(), np.r_[color, .95])
            geom.emission = .3
            scene.ngeom += 1

    def panel(self, *, stacked=False):
        """RGB, reused by the GUI and the reproducible offscreen contact demo."""
        shape = (570, 310, 3) if stacked else (290, 620, 3)
        rgb = np.full(shape, (17, 23, 34), dtype=np.uint8)
        forces, valid = self.sampler.sample()
        def text(value, pos, size=.36, color=(210, 220, 234)):
            cv2.putText(rgb, value, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
        if stacked:
            text('DEX3 | normal force N | F6 hide', (10, 17), .39)
            text(f'Blue 0 -> red {self.scale:g}+ N', (10, 35), .36)
        else:
            text(f'DEX3 | normal force N | blue 0 -> red {self.scale:g}+ | F6 hide', (10, 17), .39)
        for hand, side in enumerate(('LEFT', 'RIGHT')):
            start = hand * 33
            x0 = 10 if stacked else 10 + hand * 310
            y0 = 22 + hand * 245 if stacked else 0
            maxforce = float(forces[start:start+33].max())
            text(f'{side}  9 arrays / 33 points   max {maxforce:.2f} N', (x0, 36+y0), .36)
            offset = start
            for pi, patch in enumerate(self.patches):
                row_group = 2 if pi < 3 else 1 if pi < 6 else 0
                col_group = pi % 3
                x = x0 + col_group * 100
                y = 57 + row_group * 74 + y0
                label = (('PALM-M', 'PALM-C', 'PALM-I')[pi] if pi < 3
                         else patch['name'].upper().replace('_', ' '))
                text(label, (x, y-5), .32)
                rows, cols = patch['shape']
                w, h = 42 if cols == 2 else 86, 22 if rows == 2 else 15
                for r in range(rows):
                    for c in range(cols):
                        index = offset + r * cols + c
                        color = force_color(forces[index], self.scale) if valid[index] else np.array([.3, .3, .3])
                        left, top = x+c*(w+2), y+r*(h+2)
                        cv2.rectangle(rgb, (left, top), (left+w, top+h), tuple((255*color).astype(int).tolist()), -1)
                        text(f'{forces[index]:.2f}' if valid[index] else '--', (left+3, top+h-4), .30,
                             (245, 245, 245) if forces[index] < self.scale/3 else (10, 18, 24))
                offset += rows * cols
        outside = self.sampler.last_unmapped_force_N
        if stacked:
            text(f'Outside: L {outside[0]:.2f} / R {outside[1]:.2f} N', (10, 543), .36)
            text('Estimated skin, uncalibrated', (10, 560), .36)
        else:
            text(f'Outside patches: L {outside[0]:.2f} / R {outside[1]:.2f} N | estimated skin, uncalibrated', (10, 278), .36)
        return rgb

    def draw(self, viewport, context):
        if not self.enabled:
            return
        rgb = self.panel(stacked=True)
        scale = min(1., (viewport.width-12) / rgb.shape[1], (viewport.height-20) / rgb.shape[0])
        if scale <= 0:
            return
        if scale < 1:
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
        canvas = np.full((viewport.height, viewport.width, 3), (17, 23, 34), dtype=np.uint8)
        x = (viewport.width-w)//2
        canvas[10:10+h, x:x+w] = rgb
        # glDrawPixels otherwise depth-tests against the already rendered hand.
        from OpenGL import GL
        depth_test = GL.glIsEnabled(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_DEPTH_TEST)
        try:
            mujoco.mjr_drawPixels(np.ascontiguousarray(canvas[::-1]).ravel(), None, viewport, context)
        finally:
            if depth_test:
                GL.glEnable(GL.GL_DEPTH_TEST)


class TactileWindow:
    """Independent 2D force display; its GL context never loads scene assets."""

    def __init__(self, display):
        import glfw
        self.display = display
        self.window = self.context = None
        previous = glfw.get_current_context()
        try:
            glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
            glfw.window_hint(glfw.FOCUSED, glfw.FALSE)
            self.window = glfw.create_window(340, 620, 'Dex3 Tactile | F6 hide', None, None)
            if self.window is None:
                raise RuntimeError('Could not create the separate tactile window')
            glfw.make_context_current(self.window)
            glfw.swap_interval(0)
            # Only pixel drawing needs a context; do not duplicate the large
            # apartment textures, meshes or simulation model here.
            self.context = mujoco.MjrContext(mujoco.MjModel.from_xml_string('<mujoco/>'),
                                             mujoco.mjtFontScale.mjFONTSCALE_100)
            glfw.set_key_callback(self.window, self._key)
            glfw.set_window_close_callback(self.window, self._hide)
        except BaseException:
            self.close()
            raise
        finally:
            glfw.window_hint(glfw.FOCUSED, glfw.TRUE)
            glfw.make_context_current(previous)

    def _key(self, window, key, scancode, action, mods):
        import glfw
        if action == glfw.PRESS and key in (glfw.KEY_F6, glfw.KEY_ESCAPE):
            self._hide(window)

    def _hide(self, window):
        import glfw
        self.display.enabled = False
        glfw.set_window_should_close(window, False)
        glfw.hide_window(window)

    def set_visible(self, visible):
        import glfw
        if visible:
            glfw.set_window_should_close(self.window, False)
            glfw.show_window(self.window)
        else:
            glfw.hide_window(self.window)

    def sync(self):
        import glfw
        if not self.display.enabled or not glfw.get_window_attrib(self.window, glfw.VISIBLE):
            return
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height:
            return
        previous = glfw.get_current_context()
        try:
            glfw.make_context_current(self.window)
            self.display.draw(mujoco.MjrRect(0, 0, width, height), self.context)
            glfw.swap_buffers(self.window)
        finally:
            glfw.make_context_current(previous)

    def close(self):
        import glfw
        try:
            if self.window is not None:
                glfw.make_context_current(self.window)
            if self.context is not None:
                self.context.free()
                self.context = None
            if self.window is not None:
                glfw.destroy_window(self.window)
                self.window = None
        finally:
            glfw.make_context_current(None)
