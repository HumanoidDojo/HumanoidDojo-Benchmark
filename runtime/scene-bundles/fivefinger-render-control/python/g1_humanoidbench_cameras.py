"""Identical virtual camera rigs and explicit, zero-time Isaac capture."""
import numpy as np

from g1_humanoidbench_camera_mounts import CONFIG

RESOLUTION = (640, 480)
FOCAL_LENGTH_MM = 18.
APERTURE_MM = (24., 18.)
RIGS = {
    'ego_view': ('g1_torso_link', [.06, 0, .42], [1, 0, -.12]),
}
for _side, _cfg in CONFIG['sides'].items():
    RIGS[_side+'_wrist'] = ('g1_'+_cfg['parent_body'], _cfg['camera']['pos'],
                           _cfg['camera']['forward_in_wrist'])


DOWNWARD_HEAD_TASKS = {('factory', task) for task in ('I01', 'I02', 'I03', 'I07', 'I09')}


DOWNWARD_HEAD_TASKS.add(('tabletop_grill', 'S02'))
DOWNWARD_HEAD_TASKS.add(('tabletop_grill', 'ODEN'))
DOWNWARD_HEAD_TASKS.add(('tabletop_grill', 'COFFEE'))

def camera_fovy(name, *, task=None):
    if name == 'ego_view' and task in DOWNWARD_HEAD_TASKS:
        return 78.
    if name.endswith('_wrist'):
        return CONFIG['sides'][name.removesuffix('_wrist')]['camera']['fovy_deg']
    return np.degrees(2*np.arctan(APERTURE_MM[1]/(2*FOCAL_LENGTH_MM)))


def camera_up(name):
    if name.endswith('_wrist'):
        return CONFIG['sides'][name.removesuffix('_wrist')]['camera']['up_in_wrist']
    return [0, 0, 1]


def camera_rigs(wrists=True, *, task=None):
    rigs = {name: rig for name, rig in RIGS.items() if wrists or name == 'ego_view'}
    if task in DOWNWARD_HEAD_TASKS or task == ('factory', 'I08'):
        body, eye, _ = rigs['ego_view']
        rigs['ego_view'] = (body, eye, [1., 0., -1.])
    return rigs


def world_camera(model, data, rig):
    body, local_eye, local_forward = rig
    bid = model.body(body).id
    rotation = data.xmat[bid].reshape(3, 3)
    eye = data.xpos[bid]+rotation@np.asarray(local_eye)
    forward = rotation@np.asarray(local_forward)
    forward /= np.linalg.norm(forward)
    local_up = next((cfg['camera']['up_in_wrist'] for cfg in CONFIG['sides'].values()
                     if body == 'g1_'+cfg['parent_body']), [0., 0., 1.])
    right = np.cross(forward, rotation@np.asarray(local_up))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return eye, forward, up


def observer_camera(eye, forward, up, angles):
    yaw, pitch = angles
    side = np.cross(forward, up)
    horizontal = forward * np.cos(yaw) + side * np.sin(yaw)
    return (eye, horizontal * np.cos(pitch) + up * np.sin(pitch),
            up * np.cos(pitch) - horizontal * np.sin(pitch))


def set_mujoco_camera(scene, eye, forward, up, *, fovy=None):
    # Set the GL cameras, not model.cam_*: no mutation of physics or MJCF.
    for camera in scene.camera:
        camera.pos[:] = eye
        camera.forward[:] = forward
        camera.up[:] = up
        camera.frustum_near = .01
        camera.frustum_far = 1000.
        camera.frustum_center = 0.
        camera.frustum_top = (.01*APERTURE_MM[1]/(2*FOCAL_LENGTH_MM) if fovy is None
                              else .01*np.tan(np.radians(fovy)/2))
        camera.frustum_bottom = -camera.frustum_top
        camera.frustum_width = 2*camera.frustum_top*RESOLUTION[0]/RESOLUTION[1]
        camera.orthographic = False


class CameraFrameUnavailable(RuntimeError):
    pass


def capture_isaac_rgb(orchestrator, timeline, annotators):
    """Trigger the SDG graph explicitly and wait for current-frame readback.

    app.update() alone does not capture annotators when captureOnPlay is false.
    delta_time=0 prevents advancing Isaac's timeline; the scene has no physics
    schemas and MuJoCo remains the sole physics authority.
    """
    before = timeline.get_current_time()
    orchestrator.step(rt_subframes=1, pause_timeline=True, delta_time=0.0, wait_for_render=True)
    if timeline.is_playing() or abs(timeline.get_current_time()-before) > 1e-9:
        timeline.pause()
        raise RuntimeError('Isaac capture unexpectedly advanced the timeline')
    images, shapes = {}, {}
    for name, annotator in annotators.items():
        raw = annotator.get_data()
        if isinstance(raw, dict):
            raw = raw.get('data', [])
        array = np.asarray(raw)
        shapes[name] = list(array.shape)
        if array.ndim == 3 and array.shape[:2] == (RESOLUTION[1], RESOLUTION[0]) and array.shape[2] >= 3:
            images[name] = np.ascontiguousarray(array[:, :, :3], dtype=np.uint8)
    if len(images) != len(annotators):
        raise CameraFrameUnavailable(f'Isaac RGB annotators not ready: {shapes}')
    return images

DOWNWARD_HEAD_TASKS.add(('tabletop_grill', 'S03'))
