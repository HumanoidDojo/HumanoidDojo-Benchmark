"""Camera mount overlays and three camera panels inside the simulation window."""
import cv2
import glfw
import mujoco
import numpy as np


CAMERAS = (
    ('ego_view', 'robot0_head', 'HEAD', (1., .8, .1, 1.)),
    ('left_wrist', 'robot0_left_eye_in_hand', 'LEFT WRIST', (.1, .95, 1., 1.)),
    ('right_wrist', 'robot0_eye_in_hand', 'RIGHT WRIST', (1., .25, .8, 1.)),
)


class CameraMarkers:
    """Display-only geometry: never added to the model or capture renderer."""
    def __init__(self, model, data):
        self.data = data
        self.entries = [(model.camera(name).id, label, rgba) for _, name, label, rgba in CAMERAS]

    def __call__(self, scene):
        for cid, label, rgba in self.entries:
            if scene.ngeom + 2 > scene.maxgeom:
                break
            pos = self.data.cam_xpos[cid]
            rot = self.data.cam_xmat[cid].reshape(3, 3)
            body, arrow = scene.geoms[scene.ngeom:scene.ngeom + 2]
            mujoco.mjv_initGeom(body, mujoco.mjtGeom.mjGEOM_BOX,
                               np.array([.016, .012, .01]), pos, rot.ravel(), np.array(rgba))
            body.label = label
            mujoco.mjv_initGeom(arrow, mujoco.mjtGeom.mjGEOM_ARROW,
                               np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(rgba))
            # MuJoCo cameras look along their local negative Z axis.
            mujoco.mjv_connector(arrow, mujoco.mjtGeom.mjGEOM_ARROW, .004,
                                pos, pos - .12 * rot[:, 2])
            scene.ngeom += 2


class CameraPreviewPanel:
    """Head and wrist RGB in the main GLFW framebuffer; no extra visible windows.

    G1Viewer refreshes and draws the panel only when drawing the main scene
    (at most 25 Hz in SONIC). Captured views are reused without rendering them
    again; a local renderer supplies only views absent from capture.
    """
    def __init__(self, viewer, capture=None, *, show_cameras=True, image_source=None):
        if viewer.camera_panel is not None:
            raise ValueError('The viewer already has a camera panel')
        self.viewer = viewer
        self.capture = image_source if image_source is not None else capture
        self.show_cameras = show_cameras
        self.draws = {view: 0 for view, *_ in CAMERAS}
        self.images = {}
        self.status = 'WAITING FOR START'
        self.renderer = None
        self.captured_views = {view for view, *_ in CAMERAS} if image_source is not None else {
            view for view, name, *_ in CAMERAS
            if capture is not None and capture.renderer is not None
            and capture.camera_views.get(view) == name
        }
        self.local_views = [entry for entry in CAMERAS if entry[0] not in self.captured_views] if show_cameras else []
        self.source = ('capture_rgb' if not self.local_views else
                       'capture_rgb+local_renderer' if self.captured_views else 'local_renderer')
        if image_source is not None:
            self.source = 'isaac_rtx'
        if not show_cameras:
            self.source = 'benchmark_only'
        try:
            if self.local_views:
                self.renderer = mujoco.Renderer(viewer.model, height=480, width=640)
                self.opt = mujoco.MjvOption()
                self.opt.geomgroup[0] = 0
            viewer.camera_panel = self
            self._arrange()
            # Warm all required GL rendering before SONIC starts its clock.
            viewer.sync()
        except BaseException:
            self.close()
            raise

    def _arrange(self):
        self.viewer.arrange_windows()

    @staticmethod
    def scene_viewport(width, height):
        # 4:3 camera images stacked on the right; retain most width for the
        # interactive scene. Fractional widths keep even small windows usable.
        sidebar = min(width // 3, max(width // 5, int(height * .44)))
        return mujoco.MjrRect(0, 0, max(1, width - sidebar), height)

    def refresh(self):
        if not self.show_cameras:
            self.images = {}
            return
        if not self.local_views:
            self.images = self.capture.latest_images
            return
        images = {view: self.capture.latest_images[view] for view in self.captured_views
                  if view in self.capture.latest_images}
        for view, name, *_ in self.local_views:
            self.renderer.update_scene(self.viewer.data, camera=name, scene_option=self.opt)
            images[view] = self.renderer.render()
        self.images = images

    def draw(self, width, height, context):
        main = self.viewer.scene_viewport(width, height)
        panel_left = main.left + main.width
        panel_width = width - panel_left
        if panel_width < 1 or height < 3:
            return
        canvas = np.full((height, panel_width, 3), (16, 22, 32), dtype=np.uint8)
        scale = min(1.5, max(.35, panel_width / 340))
        pad = max(2, round(8 * scale))
        header = max(12, round(44 * scale))
        card_height = 0
        provider = getattr(self.viewer, 'benchmark_provider', None)
        if provider is not None:
            benchmark = provider()
            card_height = min(height // 3, max(120, round(210 * scale)))
            status = benchmark['status']
            color = ((90, 230, 150) if status == 'SUCCEEDED' else
                     (255, 115, 100) if status in ('FAILED', 'ABORTED_SYSTEM') else (220, 230, 245))
            stages = benchmark['stages']
            stage_index = min(benchmark['stage_index'], 4)
            current = stages[stage_index]
            def number(value):
                return 'N/A' if value is None else f'{value:.1f}'
            lines = [f'A05 #{benchmark.get("attempt_id") or "--"} | {status}',
                     f'Time {benchmark["elapsed_sim_s"]:.1f} / {benchmark["timeout_sim_s"]:.0f} s',
                     f'Stage {stage_index+1}: {current["stage"]}',
                     f'Completion 50%: {"PASS" if current["passed"] else "PENDING"}',
                     f'Operation 25%: {number(current["operation_quality"])}/100',
                     f'Robot 25%: {number(current["robot_quality"])}/100',
                     ('Scores: stage passed' if current['passed'] else 'Scores: live diagnostic'),
                     f'Total: {number(benchmark["score"])}/100 | retries {benchmark["regrasp_count"]}',
                     '  '.join(f'{i+1}:{number(s["weighted_points"]) if s["passed"] else "--"}'
                               for i, s in enumerate(stages[:3])),
                     '  '.join(f'{i+4}:{number(s["weighted_points"]) if s["passed"] else "--"}'
                               for i, s in enumerate(stages[3:])),
                     benchmark.get('hint', ''), 'Quality: candidate calibration']
            line_h = max(9, (card_height-2*pad)//len(lines))
            for index, line in enumerate(lines):
                cv2.putText(canvas, line, (pad, pad+(index+1)*line_h),
                            cv2.FONT_HERSHEY_SIMPLEX, .43*scale, color, 1, cv2.LINE_AA)
        entries = CAMERAS if self.show_cameras else ()
        for index, (view, _, label, rgba) in enumerate(entries):
            top = card_height + index * (height-card_height) // 3
            bottom = card_height + (index+1) * (height-card_height) // 3
            color = tuple(int(c * 255) for c in rgba[:3])
            cv2.rectangle(canvas, (0, top), (panel_width - 1, top + 2), color, -1)
            cv2.putText(canvas, label, (pad, top + round(19 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, .52 * scale, color, 1, cv2.LINE_AA)
            rgb = self.images.get(view)
            status = self.status if rgb is not None else 'WAITING FOR IMAGE'
            cv2.putText(canvas, status, (pad, top + round(35 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, .36 * scale, (175, 190, 207), 1, cv2.LINE_AA)
            area_w, area_h = panel_width - 2 * pad, bottom - top - header - pad
            if rgb is None or area_w < 1 or area_h < 1:
                continue
            ratio = min(area_w / rgb.shape[1], area_h / rgb.shape[0])
            w, h = max(1, int(rgb.shape[1] * ratio)), max(1, int(rgb.shape[0] * ratio))
            x, y = (panel_width - w) // 2, top + header + (area_h - h) // 2
            canvas[y:y+h, x:x+w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
            self.draws[view] += 1
        # RGB is top-down, OpenGL pixel drawing is bottom-up. Use the main
        # window's existing GL context and swap once for all four views.
        mujoco.mjr_drawPixels(np.ascontiguousarray(canvas[::-1]).ravel(), None,
                             mujoco.MjrRect(panel_left, 0, panel_width, height), context)

    def close(self):
        if self.viewer.camera_panel is self:
            self.viewer.camera_panel = None
        if self.renderer is not None:
            # MuJoCo closes its GL window before freeing MjrContext. If
            # the main window is current then, it can delete the main scene's
            # textures/fonts instead. Select the renderer's own context first.
            self.renderer._gl_context.make_current()
            self.renderer.close()
            self.renderer = None


class DualCameraPreviewPanel:
    """Head/wrist rows, MuJoCo and Isaac columns; only draws returned RGB."""
    def __init__(self, viewer, mujoco_source, isaac_source, *, wrists=True, isaac_deferred=False):
        if viewer.camera_panel is not None:
            raise ValueError('The viewer already has a camera panel')
        self.viewer = viewer
        self.sources = {'mujoco': mujoco_source, 'isaac': isaac_source}
        self.images = {'mujoco': {}, 'isaac': {}}
        self.status = {'mujoco': 'WAITING', 'isaac': 'WAITING'}
        self.isaac_deferred = isaac_deferred
        self.views = [entry for entry in CAMERAS if wrists or entry[0] == 'ego_view']
        self.draws = {backend: {view: 0 for view, *_ in self.views} for backend in self.sources}
        self.source = 'mujoco+isaac_rtx'
        self.renderer = None
        viewer.camera_panel = self
        try:
            viewer.arrange_windows()
            viewer.sync()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def scene_viewport(width, height):
        sidebar = min(int(width*.55), max(int(width*.35), int(height*.75)))
        return mujoco.MjrRect(0, 0, max(1, width-sidebar), height)

    def refresh(self):
        self.images = {backend: source.latest_images for backend, source in self.sources.items()}

    def draw(self, width, height, context):
        main = self.scene_viewport(width, height)
        panel_width = width-main.width
        if panel_width < 2 or height < 3:
            return
        canvas = np.full((height, panel_width, 3), (16, 22, 32), dtype=np.uint8)
        scale = min(1.1, max(.35, panel_width/650))
        pad, header = max(3, round(7*scale)), max(30, round(47*scale))
        for row, (view, _, label, rgba) in enumerate(self.views):
            top, bottom = row*height//len(self.views), (row+1)*height//len(self.views)
            color = tuple(int(v*255) for v in rgba[:3])
            for column, (backend, title) in enumerate((('mujoco', 'MuJoCo'), ('isaac', 'Isaac RTX'))):
                left, right = column*panel_width//2, (column+1)*panel_width//2
                cv2.rectangle(canvas, (left, top), (right-1, top+2), color, -1)
                cv2.putText(canvas, f'{title} | {label}', (left+pad, top+round(20*scale)),
                            cv2.FONT_HERSHEY_SIMPLEX, .49*scale, color, 1, cv2.LINE_AA)
                rgb = self.images[backend].get(view)
                text = self.status[backend] if rgb is not None else 'WAITING FOR IMAGE'
                if backend == 'isaac' and self.isaac_deferred:
                    text = 'DEFERRED: AFTER COLLECTION'
                cv2.putText(canvas, text, (left+pad, top+round(38*scale)),
                            cv2.FONT_HERSHEY_SIMPLEX, .35*scale, (185, 200, 215), 1, cv2.LINE_AA)
                area_w, area_h = right-left-2*pad, bottom-top-header-pad
                if rgb is None or min(area_w, area_h) <= 0:
                    continue
                ratio = min(area_w/rgb.shape[1], area_h/rgb.shape[0])
                w, h = max(1, int(rgb.shape[1]*ratio)), max(1, int(rgb.shape[0]*ratio))
                x, y = left+(right-left-w)//2, top+header+(area_h-h)//2
                canvas[y:y+h, x:x+w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
                self.draws[backend][view] += 1
        mujoco.mjr_drawPixels(np.ascontiguousarray(canvas[::-1]).ravel(), None,
                             mujoco.MjrRect(main.width, 0, panel_width, height), context)

    def close(self):
        if self.viewer.camera_panel is self:
            self.viewer.camera_panel = None
