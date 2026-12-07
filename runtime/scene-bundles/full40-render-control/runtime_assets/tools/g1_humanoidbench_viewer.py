"""MuJoCo control window with RGB returned by a headless Isaac render worker."""
import io
import json
import math
import socket
import struct
import threading
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from g1_capture_stream import recv_exact, unpack_images
from g1_sonic_demo import SceneReset, TeleopStopped, should_render_live


def rear_follow_camera(env, camera, *, reset_distance=False):
    """Place the operator's free camera above and behind G1's horizontal heading."""
    import mujoco
    body = env.model.body('g1_pelvis').id
    forward = env.data.xmat[body].reshape(3, 3)[:2, 0].copy()
    length = float(np.linalg.norm(forward))
    if length > 1e-6:
        forward /= length
        camera.azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
    else:
        yaw = np.radians(camera.azimuth)
        forward = np.array([np.cos(yaw), np.sin(yaw)])
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.trackbodyid = -1
    camera.fixedcamid = -1
    camera.lookat[:] = env.data.xpos[body] + [.35*forward[0], .35*forward[1], .2]
    camera.elevation = -38.
    if reset_distance:
        camera.distance = 3.2


def door_handle_overhead_camera(env, camera, *, reset_distance=False):
    """I06 operator view: look down at the hands and the moving door handle.

    Only the desktop free camera is updated; capture camera rigs and the
    simulation model/data remain untouched.
    """
    import mujoco
    door = env.model.body('F07_hinge').id
    handle = env.model.site('F07_hinge_grasp').id
    normal = env.data.xmat[door].reshape(3, 3)[:, 1].copy()
    normal[2] = 0.
    normal /= np.linalg.norm(normal)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.trackbodyid = -1
    camera.fixedcamid = -1
    camera.lookat[:] = env.data.site_xpos[handle] - .18*normal
    camera.azimuth = float(np.degrees(np.arctan2(normal[1], normal[0])))
    camera.elevation = -80.
    if reset_distance:
        camera.distance = 1.8


def door_handle_overhead_occluders(model):
    """Cut away the warehouse partition in the I06 operator render only."""
    import mujoco
    wall = model.body('Warehouse_partitions').id
    return {gid for gid in range(model.ngeom)
            if model.geom_bodyid[gid] == wall
            and model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
            and not model.geom_contype[gid] and not model.geom_conaffinity[gid]}


def decode_rgb_group(packet, payload):
    if (not isinstance(packet.get('epoch'), str) or not packet['epoch']
            or not isinstance(packet.get('sequence'), int) or packet['sequence'] < 0
            or not math.isfinite(float(packet['source_unix_s']))):
        raise ValueError('Invalid Isaac image identity/timestamp')
    images = {}
    for name, jpeg in unpack_images(packet, payload).items():
        with Image.open(io.BytesIO(jpeg)) as image:
            if image.width > 4096 or image.height > 4096:
                raise ValueError('Oversized Isaac image')
            images[name] = np.array(image.convert('RGB'), dtype=np.uint8)
    if not images:
        raise ValueError('Empty Isaac image group')
    return images


def current_images(latest, epoch, *, now=None, max_age=.5):
    if latest is None:
        return {}
    packet, images = latest
    age = (time.time() if now is None else now)-packet['source_unix_s']
    if packet['epoch'] != epoch or age < 0 or (max_age is not None and age > max_age):
        return {}
    if packet['status'] in ('resetting', 'stopped', 'failed'):
        return {}
    return images


class ReturnedImages:
    """Read/decode off the physics thread, retaining only the newest RGB group."""
    def __init__(self):
        self.sock, self.peer = socket.socketpair()
        self.latest = None
        self.groups = 0
        self.error = None
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._receive, daemon=True, name='isaac-rgb-return')
        self.thread.start()

    def _receive(self):
        try:
            while not self.closed.is_set():
                n_meta, n_jpeg = struct.unpack('!II', recv_exact(self.sock, 8))
                if n_meta > 1_000_000 or n_jpeg > 12_000_000:
                    raise ValueError('Oversized Isaac RGB return packet')
                packet = json.loads(recv_exact(self.sock, n_meta))
                images = decode_rgb_group(packet, recv_exact(self.sock, n_jpeg))
                self.latest = (packet, images)
                self.groups += 1
        except (OSError, EOFError, ValueError, KeyError, TypeError, struct.error) as exc:
            if not self.closed.is_set():
                self.error = str(exc) or 'Isaac RGB return stream closed'

    def images_for(self, epoch):
        # UI retains the latest same-epoch image and explicitly labels its age.
        # Dataset publication retains its separate strict 0.5-second freshness gate.
        return current_images(self.latest, epoch, max_age=None)

    def age_for(self, epoch):
        if self.latest is None or self.latest[0]['epoch'] != epoch:
            return None
        return time.time()-self.latest[0]['source_unix_s']

    def close(self):
        self.closed.set()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        self.peer.close()
        self.thread.join(timeout=2)


class MuJoCoTeleopViewer:
    def __init__(self, env, args):
        import glfw
        from g1_viewer import G1Viewer
        from g1_tactile_view import TactileDisplay
        from g1_camera_preview import DualCameraPreviewPanel
        self.env, self.glfw = env, glfw
        self.keys = []
        self.follow_g1 = False
        self.follow_i06_handle = False
        self.last_render = self.last_held = -float('inf')
        self.draws = 0
        self.viewer = G1Viewer(env.model, env.data, self.keys.append,
                               vsync=False, tactile=True, fast_render=True,
                               window_size=(1920, 900),
                               tactile_display=TactileDisplay(env.model, env.data, virtual_mounts=True))
        self.panel = None
        self.image_source = SimpleNamespace(latest_images={})
        self.mujoco_image_source = SimpleNamespace(latest_images={})
        deferred = getattr(args, 'camera_mode', 'live') == 'deferred'
        try:
            camera_title = 'Isaac after collection' if deferred else 'MuJoCo + Isaac cameras'
            glfw.set_window_title(self.viewer.window, f'MuJoCo SONIC | {args.scene} / {args.task} | {camera_title}')
            # humanoidbench puts scene visuals in group 0 and collision shapes
            # in group 2; the RoboCasa viewer has a different default mask.
            self.viewer.opt.geomgroup[:] = 1
            self.viewer.opt.geomgroup[2] = 0
            self.viewer.opt.geomgroup[5] = 0
            self.viewer.opt.sitegroup[:] = 0
            import mujoco
            self.viewer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = False
            self.viewer.scene_overlay = self.viewer.tactile_display.scene
            self.viewer.help_text = (
                'MuJoCo: SONIC/PICO control + all physics | Isaac RTX: camera RGB\n'
                'R / right stick hold 1s: reset task | Esc / Space: stop | 1: overview | 2: focus G1\n'
                'Mouse: orbit / pan / zoom | PICO Menu: hold physics | F6: tactile map\n')
            self.viewer.help_text += 'D405 optical centers/arrows: LEFT cyan | RIGHT magenta\n'
            if env.scene == 'factory' and (env.task or {}).get('id') == 'I10':
                self.viewer.help_text = self.viewer.help_text.replace(
                    '2: focus G1', '2: rear/high follow G1')
            if env.scene == 'factory' and (env.task or {}).get('id') == 'I06':
                self.viewer.help_text = self.viewer.help_text.replace(
                    '2: focus G1', '2: overhead hands/handle')
            if deferred:
                self.viewer.help_text = self.viewer.help_text.replace(
                    'Isaac RTX: camera RGB', 'Isaac RTX: render after collection')
            if args.teleop_source == 'keyboard':
                self.viewer.help_text += 'SONIC keyboard: W/S A/D ,/. move | Enter: planner | N/P: height mode\n'
            self._hide_ceilings()
            self.focus()
            self.viewer.camera_update = self._update_control_camera
            if args.camera_preview and args.capture_camera_fps:
                self.panel = DualCameraPreviewPanel(self.viewer, self.mujoco_image_source,
                                                    self.image_source, wrists=args.capture_wrist_cameras,
                                                    isaac_deferred=deferred)
        except BaseException:
            self.viewer.close()
            raise

    def _hide_ceilings(self):
        import mujoco
        from g1_humanoidbench_visibility import hidden_floor_visual_ids, hide_mujoco_visuals
        from g1_humanoidbench_scanner_visual import ScannerRayVisual
        model = self.env.model
        self.scanner_ray = ScannerRayVisual(self.env)
        hidden = set(hidden_floor_visual_ids(model, self.env.scene))
        door_occluders = (door_handle_overhead_occluders(model)
                          if self.env.scene == 'factory'
                          and (self.env.task or {}).get('id') == 'I06' else set())
        for gid in range(model.ngeom):
            name = (model.geom(gid).name or '')+' '+model.body(int(model.geom_bodyid[gid])).name
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
                name += ' '+model.mesh(int(model.geom_dataid[gid])).name
            if any(token in name.lower() for token in ('ceiling', 'roof_beam')):
                hidden.add(gid)

        def hide(scene):
            self.viewer.tactile_display.scene(scene)
            hide_mujoco_visuals(scene, hidden)
            if self.follow_i06_handle:
                hide_mujoco_visuals(scene, door_occluders)
            self.camera_markers(scene)
            self.scanner_ray.append_to_scene(scene)

        from g1_humanoidbench_camera_mounts import WristCameraMarkers
        self.camera_markers = WristCameraMarkers(model, self.env.data)
        self.viewer.scene_overlay = hide

    def focus(self):
        from factory_scoring_20261123 import uses_updated_scoring
        from g1_factory_parts_camera import PartsTrayFollowCamera
        self.parts_follow = None
        self.follow_i06_handle = (self.env.scene == 'factory'
                                  and (self.env.task or {}).get('id') == 'I06')
        if self.follow_i06_handle:
            self.follow_g1 = False
            self.fixed_view = None
            door_handle_overhead_camera(self.env, self.viewer.cam, reset_distance=True)
            return
        if uses_updated_scoring(self.env.scene, (self.env.task or {}).get('id')):
            self.follow_g1 = False
            self.fixed_view = None
            self.parts_follow = PartsTrayFollowCamera(self.env.model, self.env.data)
            self.viewer.cam.distance = self.parts_follow.default_distance
            self.parts_follow.update(self.viewer.cam)
            return
        self.follow_g1 = (self.env.scene == 'factory'
                          and (self.env.task or {}).get('id') == 'I10')
        if self.follow_g1:
            self.fixed_view = None
            rear_follow_camera(self.env, self.viewer.cam, reset_distance=True)
            return
        self.fixed_view = (self.env.task or {}).get('fixed_world_camera')
        if self.fixed_view:
            self._fixed_focus()
            return
        from humanoidbench.execution.camera import choose, ignore_robot_for_rays
        # The camera planner's temporary ray masks never change physics or
        # the persistent viewer masks.
        groups = self.env.model.geom_group.copy()
        try:
            ignore_robot_for_rays(self.env)
            eye, target = choose(self.env)
        except RuntimeError:
            body = self.env.model.body('g1_pelvis').id
            target = self.env.data.xpos[body]+[0, 0, .15]
            eye = target+[-1.5, -1.5, 1.5]
        finally:
            self.env.model.geom_group[:] = groups
        delta = np.asarray(eye)-np.asarray(target)
        cam = self.viewer.cam
        cam.lookat[:] = target
        cam.distance = np.linalg.norm(delta)
        cam.azimuth = 180+np.degrees(np.arctan2(delta[1], delta[0]))
        cam.elevation = -np.degrees(np.arctan2(delta[2], np.linalg.norm(delta[:2])))

    def _fixed_focus(self):
        target = np.asarray(self.fixed_view['target_m'], dtype=float)
        forward = target - np.asarray(self.fixed_view['eye_m'], dtype=float)
        cam = self.viewer.cam
        cam.lookat[:] = target
        cam.distance = np.linalg.norm(forward)
        cam.azimuth = np.degrees(np.arctan2(forward[1], forward[0]))
        cam.elevation = np.degrees(np.arctan2(forward[2], np.linalg.norm(forward[:2])))

    def _update_control_camera(self):
        # Run after mouse events, immediately before drawing. Scroll distance
        # remains adjustable while heading and target follow the robot.
        if self.follow_i06_handle:
            door_handle_overhead_camera(self.env, self.viewer.cam)
        elif self.parts_follow is not None:
            self.parts_follow.update(self.viewer.cam)
        elif self.follow_g1:
            rear_follow_camera(self.env, self.viewer.cam)
        elif self.fixed_view:
            self._fixed_focus()

    def sync(self, epoch, status, returned_images=None, sonic=None, *, mujoco_images=None):
        glfw = self.glfw
        if not self.viewer.is_running():
            raise TeleopStopped('MuJoCo control window closed')
        self.image_source.latest_images = returned_images.images_for(epoch) if returned_images else {}
        self.mujoco_image_source.latest_images = mujoco_images.images_for(epoch) if mujoco_images else {}
        if self.panel:
            for name, receiver in [('mujoco', mujoco_images), ('isaac', returned_images)]:
                age = receiver.age_for(epoch) if receiver and hasattr(receiver, 'age_for') else None
                self.panel.status[name] = ('WAITING' if age is None else
                                           f'{age*1000:.0f} ms'+(' STALE' if age > .5 else ''))
        self.viewer.status = f'{self.env.scene} / {self.env.task["id"]} | {status}\nMuJoCo t={self.env.data.time:.3f}s'
        if status == 'benchmark_finished':
            self.viewer.status += '\n任务已结束，结果保留 | 左 Grip+A 保存 / 左 Grip+B 丢弃 | 右摇杆长按1秒 / R 重试 / Esc 退出'
        now = time.monotonic()
        lag = (now-(sonic.wall_anchor+self.env.data.time-sonic.sim_anchor)
               if status == 'running' and sonic is not None and sonic.wall_anchor is not None else 0.)
        draw = should_render_live(now, self.last_render, lag)
        self.viewer.sync(render=draw)
        if draw:
            self.last_render = now
            self.draws += 1
        keys = self.keys[:]
        self.keys.clear()
        if any(k in (glfw.KEY_ESCAPE, glfw.KEY_SPACE) for k in keys):
            raise TeleopStopped('Local stop requested in MuJoCo')
        if glfw.KEY_R in keys:
            raise SceneReset()
        for key in keys:
            if key == glfw.KEY_1:
                self.parts_follow = None
                self.follow_g1 = False
                self.follow_i06_handle = False
                self.fixed_view = None
                cam = self.env.camera('overview')
                for attr in ('lookat', 'distance', 'azimuth', 'elevation'):
                    if attr == 'lookat':
                        self.viewer.cam.lookat[:] = cam.lookat
                    else:
                        setattr(self.viewer.cam, attr, getattr(cam, attr))
            elif key == glfw.KEY_2:
                self.focus()
            elif sonic is not None and not sonic.teleop:
                if key == glfw.KEY_ENTER:
                    sonic.key('\n')
                elif 32 <= key <= 126 and chr(key).lower() in 'np-+=':
                    sonic.key(chr(key).lower())
        if sonic is not None and not sonic.teleop and now-self.last_held >= .1:
            for char in 'wasd,.':
                if ord(char.upper()) in self.viewer.held_keys:
                    sonic.key(char)
            self.last_held = now

    def close(self):
        self.viewer.close()
