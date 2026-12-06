"""Shared scene loading, physics stepping, state and offscreen cameras."""
from pathlib import Path
import copy
import json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from .magnetic_board import MagneticBoard
from .whiteboard import Whiteboard
from . import tasks

ROOT = Path(__file__).resolve().parents[1]
SCENES = {
    "office": "办公室", "retail": "零售店", "factory": "工厂",
    "reference_apartment": "参考公寓",
}

class SceneEnv:
    def __init__(self, scene="reference_apartment", *, robot=False, task=None):
        if scene not in SCENES:
            raise ValueError(f"Unknown scene {scene!r}; choose {list(SCENES)}")
        self.scene, self.robot = scene, robot
        self.task = tasks.spec(scene,task) if task else None
        folder = ROOT / "scenes" / scene
        self.xml_path = folder / ("scene_g1.xml" if robot else "scene.xml")
        if self.task and self.task.get('shopping_cart'):
            # The R10 trolley is a task-only addition shared with the render
            # mirror. Keep the scene export immutable for every other task.
            from .r10_cart import configure_task, apply_mujoco
            configure_task(scene, self.task)
            root = ET.parse(self.xml_path).getroot()
            compiler = root.find('compiler')
            for node in root.findall('asset/*'):
                if node.get('file'):
                    directory = compiler.get('meshdir' if node.tag == 'mesh' else 'texturedir', '')
                    node.set('file', str((self.xml_path.parent/directory/node.get('file')).resolve()))
            compiler.attrib.pop('meshdir', None)
            compiler.attrib.pop('texturedir', None)
            apply_mujoco(root, self.task)
            self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
            self.model_shopping_cart = copy.deepcopy(self.task['shopping_cart'])
        else:
            self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        spec = folder / "scene_spec.json"
        self.size = (json.loads(spec.read_text())["room"]["size"] if spec.exists()
                     else json.loads((folder / "layout.json").read_text())["room_m"])
        self.catalog = json.loads((folder / "interaction_catalog.json").read_text())
        if self.task and self.task.get('shopping_cart'):
            from .r10_cart import add_catalog_entry
            add_catalog_entry(self)
        self.magnet = MagneticBoard(self.model)
        self.whiteboard = Whiteboard(self.model)
        self._renderer = None
        self._resolution = None
        from .layout import snapshot_model
        self._layout_base = snapshot_model(self.model)
        self.layout_deleted = set()
        self.reset()

    def reset(self):
        from .layout import restore_model, apply_layout, refresh_constants
        restore_model(self.model, self._layout_base)
        refresh_constants(self)
        mujoco.mj_resetData(self.model, self.data)
        self.magnet.previous[:] = 0
        self.magnet.previous_drag[:] = 0
        self.whiteboard.reset(self.model)
        if self.task: tasks.apply_reset(self.model,self.data,self.task)
        mujoco.mj_forward(self.model, self.data)
        apply_layout(self, self.task.get("layout", {}) if self.task else {})
        proximity = getattr(self, 'proximity_collision', None)
        if proximity is not None:
            proximity.reset()
            mujoco.mj_forward(self.model, self.data)
        return self.observation()

    def observation(self):
        return {"qpos": self.data.qpos.copy(), "qvel": self.data.qvel.copy(),
                "time": float(self.data.time)}

    def step(self, action=None, *, nstep=1):
        """Apply raw MuJoCo actuator controls. No built-in robot policy/reward."""
        if not isinstance(nstep, int) or nstep < 1:
            raise ValueError("nstep must be a positive integer")
        if action is not None:
            action = np.asarray(action, dtype=float)
            if action.shape != (self.model.nu,) or not np.isfinite(action).all():
                raise ValueError(f"Expected finite action with shape {(self.model.nu,)}")
            self.data.ctrl[:] = action
        for _ in range(nstep):
            proximity = getattr(self, 'proximity_collision', None)
            if proximity is not None:
                proximity.before_step()
            self.magnet.apply(self.model, self.data)
            mujoco.mj_step(self.model, self.data)
            self.whiteboard.apply(self.model,self.data)
        return self.observation()

    def camera(self, view="overview", aspect=1.0):
        if view not in ("top", "overview"):
            raise ValueError("view must be top or overview")
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.lookat[:] = [self.size[0]/2, self.size[1]/2, .3]
        cam.azimuth = 90 if view == "top" else 105
        cam.elevation = -90 if view == "top" else -70
        cam.distance = max(self.size[:2]) * (1.65 if view == "top" else 1.9) / min(1, aspect)
        return cam

    def render(self, view="overview", *, width=1200, height=1000):
        if width < 1 or height < 1:
            raise ValueError("Image dimensions must be positive")
        if self._resolution != (width, height):
            self.close()
            self.model.vis.global_.offwidth = max(width, self.model.vis.global_.offwidth)
            self.model.vis.global_.offheight = max(height, self.model.vis.global_.offheight)
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._resolution = (width, height)
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 1
        opt.geomgroup[2] = 0
        opt.geomgroup[5] = 0
        opt.sitegroup[:] = 0
        self._renderer.update_scene(self.data, camera=self.camera(view, width/height), scene_option=opt)
        return self._renderer.render().copy()

    def save_state(self, path):
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, state, spec)
        np.savez(path, scene=self.scene, robot=self.robot, state=state,
                 magnetic_previous=self.magnet.previous,
                 magnetic_previous_drag=self.magnet.previous_drag,
                 task=self.task["id"] if self.task else "", ink_erased=self.whiteboard.erased)

    def load_state(self, path):
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["scene"]) != self.scene or bool(saved["robot"]) != self.robot:
                raise ValueError("State belongs to a different scene or robot variant")
            mujoco.mj_setState(self.model, self.data, saved["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
            self.magnet.previous[:] = saved["magnetic_previous"]
            self.magnet.previous_drag[:] = saved["magnetic_previous_drag"] if "magnetic_previous_drag" in saved else 0
            if "ink_erased" in saved:
                self.whiteboard.reset(self.model)
                self.whiteboard.erased[:]=saved["ink_erased"]
                for gone,g in zip(self.whiteboard.erased,self.whiteboard.geoms):
                    if gone:self.model.geom_rgba[g,3]=0
        mujoco.mj_forward(self.model, self.data)
        return self.observation()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._resolution = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
