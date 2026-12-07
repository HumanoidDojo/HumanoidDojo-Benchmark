"""Check MuJoCo input ownership and Isaac RGB return without starting a GPU backend."""
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from g1_camera_preview import CameraPreviewPanel, DualCameraPreviewPanel
from g1_humanoidbench_cameras import capture_isaac_rgb, CameraFrameUnavailable, camera_rigs, world_camera, set_mujoco_camera
from g1_humanoidbench_stream import send_images
from g1_humanoidbench_teleop import RenderProcess, parser
from g1_humanoidbench_viewer import MuJoCoTeleopViewer, current_images, decode_rgb_group
from g1_sonic_demo import SceneReset, TeleopStopped


def check_images():
    class MemoryStream:
        def sendall(self, raw):
            self.raw = raw
    stream = MemoryStream()
    jpegs = {}
    colors = {'ego_view': (200, 20, 30), 'left_wrist': (20, 200, 30), 'right_wrist': (20, 30, 200)}
    for name, color in colors.items():
        buf = io.BytesIO()
        Image.new('RGB', (64, 48), color).save(buf, format='JPEG', quality=95)
        jpegs[name] = buf.getvalue()
    meta = dict(epoch='new-scene', sequence=72, status='running', sim_time=1.25, source_unix_s=time.time())
    send_images(stream, meta, jpegs)
    n_meta, n_jpeg = struct.unpack('!II', stream.raw[:8])
    packet = json.loads(stream.raw[8:8+n_meta])
    payload = stream.raw[8+n_meta:]
    assert len(payload) == n_jpeg and packet['source_unix_s'] == meta['source_unix_s']
    images = decode_rgb_group(packet, payload)
    for name, rgb in images.items():
        assert rgb.shape == (48, 64, 3)
        np.testing.assert_allclose(rgb[20, 20], colors[name], atol=2)
    now = meta['source_unix_s']+.1
    latest = (packet, images)
    assert current_images(latest, 'new-scene', now=now) is images
    assert not current_images(latest, 'old-scene', now=now)
    assert not current_images(latest, 'new-scene', now=now+1)
    assert current_images(latest, 'new-scene', now=now+1, max_age=None) is images
    assert not current_images(latest, 'new-scene', now=now-1)
    assert current_images((dict(packet, status='pose_paused'), images), 'new-scene', now=now) is images
    assert current_images((dict(packet, status='waiting'), images), 'new-scene', now=now) is images
    assert not current_images((dict(packet, status='resetting'), images), 'new-scene', now=now)
    try:
        decode_rgb_group(packet, payload[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError('Truncated JPEG group accepted')
    return images


def check_panel(images):
    viewer = SimpleNamespace(camera_panel=None, arrange_windows=Mock(), sync=Mock(),
                             scene_viewport=CameraPreviewPanel.scene_viewport)
    source = SimpleNamespace(latest_images=images)
    # Returned RTX images must never cause MuJoCo to draw substitute cameras.
    with patch('mujoco.Renderer', side_effect=AssertionError('Local camera renderer created')):
        panel = CameraPreviewPanel(viewer, image_source=source)
        panel.refresh()
        assert panel.renderer is None and panel.source == 'isaac_rtx'
        assert panel.images is images and not panel.local_views
        with patch('mujoco.mjr_drawPixels') as draw:
            panel.draw(1280, 900, None)
        assert draw.call_count == 1 and all(count == 1 for count in panel.draws.values())
        source.latest_images = {'ego_view': images['ego_view']}
        panel.refresh()
        assert set(panel.images) == {'ego_view'}  # No fallback for a missing wrist.
        panel.close()
        assert viewer.camera_panel is None


def check_dual_panel(images):
    viewer = SimpleNamespace(camera_panel=None, arrange_windows=Mock(), sync=Mock())
    native = {name: 255-rgb for name, rgb in images.items()}
    with patch('mujoco.Renderer', side_effect=AssertionError('Rendering on the UI thread')):
        panel = DualCameraPreviewPanel(viewer, SimpleNamespace(latest_images=native),
                                       SimpleNamespace(latest_images=images))
        panel.refresh()
        assert panel.images['mujoco'] is native and panel.images['isaac'] is images
        for width, height in [(960, 720), (1280, 900), (1440, 960)]:
            with patch('mujoco.mjr_drawPixels') as draw:
                panel.draw(width, height, None)
            assert draw.call_count == 1
            rect = draw.call_args.args[2]
            assert rect.left > 0 and rect.left+rect.width == width
        assert all(count == 3 for backend in panel.draws.values() for count in backend.values())
        panel.close()


def check_explicit_capture():
    ready = [False]
    annotations = {name: SimpleNamespace(get_data=lambda: np.zeros((480, 640, 4), np.uint8)
                                        if ready[0] else np.array([])) for name in camera_rigs()}
    timeline = SimpleNamespace(get_current_time=lambda: 7., is_playing=lambda: False, pause=Mock())
    def capture(**kwargs):
        assert kwargs == dict(rt_subframes=1, pause_timeline=True, delta_time=0.0, wait_for_render=True)
        ready[0] = True
    orchestrator = SimpleNamespace(step=Mock(side_effect=capture))
    images = capture_isaac_rgb(orchestrator, timeline, annotations)
    assert len(images) == 3 and all(rgb.shape == (480, 640, 3) for rgb in images.values())
    assert orchestrator.step.call_count == 1
    ready[0] = False
    try:
        capture_isaac_rgb(SimpleNamespace(step=Mock()), timeline, annotations)
    except CameraFrameUnavailable:
        pass
    else:
        raise AssertionError('Empty annotators silently accepted')
    times = iter([7., 7.01])
    advancing = SimpleNamespace(get_current_time=lambda: next(times), is_playing=lambda: False, pause=Mock())
    try:
        capture_isaac_rgb(orchestrator, advancing, annotations)
    except RuntimeError:
        assert advancing.pause.call_count == 1
    else:
        raise AssertionError('Isaac timeline advancement accepted')


def check_background_launch():
    for headless, preview, backend in [(False, True, 'isaac'), (False, False, 'isaac'),
                                      (True, True, 'isaac'), (False, True, 'mujoco')]:
        args = parser().parse_args([])
        args.headless, args.camera_preview = headless, preview
        args.factory_background_physics = 'full' if backend == 'mujoco' else 'fixed'
        args.task = 'H05'
        args.isaac_python = Path('/unused/python')
        with tempfile.TemporaryDirectory() as output:
            args.output_dir = Path(output)
            receiver = SimpleNamespace(peer=SimpleNamespace(fileno=lambda: 987, close=Mock()),
                                       close=Mock(), error=None, groups=0)
            state_pair = tuple(SimpleNamespace(setsockopt=Mock(), fileno=lambda: 654, close=Mock()) for _ in range(2))
            with patch('g1_humanoidbench_viewer.ReturnedImages', return_value=receiver) as factory, \
                 patch('g1_humanoidbench_teleop.socket.socketpair', return_value=state_pair), \
                 patch('g1_humanoidbench_teleop.subprocess.Popen', return_value=SimpleNamespace(poll=lambda: 0)) as popen:
                process = RenderProcess(args, backend=backend)
                command = popen.call_args.args[0]
                assert '--headless' in command
                assert command[command.index('--factory-background-physics')+1] == args.factory_background_physics
                assert ('--return-images-fd' in command) == (not headless and preview)
                assert factory.call_count == int(not headless and preview)
                assert f'g1_humanoidbench_{"isaac" if backend == "isaac" else "mujoco_cameras"}.py' in command[2]
                process.close()


def check_mujoco_window(images):
    import glfw
    import mujoco
    root = Path('/home/wbc/projects/humanoidbench')
    sys.path.insert(0, str(root))
    from humanoidbench.env import SceneEnv
    args = parser().parse_args([])
    args.task = 'H05'
    args.teleop_source = 'keyboard'
    with SceneEnv('reference_apartment', robot=True, task='H05') as env:
        groups = env.model.geom_group.copy()
        qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
        native = SimpleNamespace(window=object(), camera_panel=None, cam=mujoco.MjvCamera(),
                                 opt=mujoco.MjvOption(), held_keys=set(), status='', help_text='',
                                 scene=mujoco.MjvScene(), tactile_display=SimpleNamespace(enabled=True, scene=Mock()),
                                 arrange_windows=Mock(), sync=Mock(), is_running=lambda: True, close=Mock(),
                                 scene_viewport=CameraPreviewPanel.scene_viewport)
        with patch('g1_viewer.G1Viewer', return_value=native), patch.object(glfw, 'set_window_title') as title:
            ui = MuJoCoTeleopViewer(env, args)
        assert 'MuJoCo' in title.call_args.args[1]
        assert not native.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE]
        assert native.opt.geomgroup[0] and not native.opt.geomgroup[2]
        assert ui.panel.source == 'mujoco+isaac_rtx' and ui.panel.renderer is None
        scene = mujoco.MjvScene()
        for rig in camera_rigs().values():
            eye, forward, up = world_camera(env.model, env.data, rig)
            np.testing.assert_allclose(np.linalg.norm(forward), 1)
            np.testing.assert_allclose(np.linalg.norm(up), 1)
            np.testing.assert_allclose(forward@up, 0, atol=1e-12)
            set_mujoco_camera(scene, eye, forward, up)
            for camera in scene.camera:
                np.testing.assert_allclose(camera.pos, eye, atol=1e-6)
                np.testing.assert_allclose(camera.frustum_width/(camera.frustum_top-camera.frustum_bottom), 640/480, rtol=1e-6)
        np.testing.assert_array_equal(env.model.geom_group, groups)
        sonic = SimpleNamespace(teleop=False, wall_anchor=None, key=Mock())
        returned = SimpleNamespace(images_for=lambda epoch: images)
        native.held_keys = {ord('W')}
        ui.keys.append(glfw.KEY_ENTER)
        native_images = {name: 255-rgb for name, rgb in images.items()}
        native_return = SimpleNamespace(images_for=lambda epoch: native_images)
        ui.sync('new-scene', 'running', returned, sonic, mujoco_images=native_return)
        assert ui.image_source.latest_images is images
        assert ui.mujoco_image_source.latest_images is native_images
        assert [c.args[0] for c in sonic.key.call_args_list] == ['\n', 'w']
        sonic.wall_anchor = time.monotonic()-20
        sonic.sim_anchor = env.data.time
        ui.last_render = time.monotonic()-.05
        ui.sync('new-scene', 'pose_paused', returned, sonic)
        assert native.sync.call_args.kwargs['render'], 'Menu pause froze the operator display'
        ui.keys.append(glfw.KEY_R)
        try:
            ui.sync('new-scene', 'running', returned, sonic)
        except SceneReset:
            pass
        else:
            raise AssertionError('MuJoCo reset key did not reset the task')
        ui.keys.append(glfw.KEY_SPACE)
        try:
            ui.sync('new-scene', 'running', returned, sonic)
        except TeleopStopped:
            pass
        else:
            raise AssertionError('MuJoCo stop key did not stop teleop')
        np.testing.assert_array_equal(env.data.qpos, qpos)
        np.testing.assert_array_equal(env.data.qvel, qvel)
        ui.close()


def main():
    images = check_images()
    check_panel(images)
    check_dual_panel(images)
    check_explicit_capture()
    check_background_launch()
    check_mujoco_window(images)
    report = {'status': 'passed', 'mujoco_controls_reset_stop_keyboard': True,
              'isaac_always_headless': True, 'rgb_return_protocol_and_freshness': True,
              'preview_uses_returned_rgb_without_local_camera_renderer': True,
              'preview_available_without_publish_data': True,
              'explicit_zero_time_capture_required': True,
              'mujoco_and_isaac_three_camera_columns': True,
              'matching_camera_extrinsics_and_intrinsics': True,
              'ui_does_not_mutate_physics': True, 'actual_gl_window_tested': False,
              'actual_rtx_images_tested': False, 'jpeg_test_input': 'synthetic protocol fixtures'}
    output = Path(__file__).parent/'g1-humanoidbench-frontend-validation.json'
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
