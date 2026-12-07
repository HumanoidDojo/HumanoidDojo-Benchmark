"""Identical virtual camera rigs and explicit, zero-time Isaac capture."""
import numpy as np

from g1_humanoidbench_camera_mounts import CONFIG

RESOLUTION = (640, 480)
FOCAL_LENGTH_MM = 18.
APERTURE_MM = (24., 18.)
H10_HEAD_PITCH_DEG = 50.
H10_HEAD_FOVY_DEG = 70.
R06_HEAD_PITCH_DEG = 40.
RIGS = {
    'ego_view': ('g1_torso_link', [.06, 0, .42], [1, 0, -.12]),
}
for _side, _cfg in CONFIG['sides'].items():
    RIGS[_side+'_wrist'] = ('g1_'+_cfg['parent_body'], _cfg['camera']['pos'],
                           _cfg['camera']['forward_in_wrist'])


def _uses_downward_head_view(scene, task):
    task_id = task.get('id') if isinstance(task, dict) else task
    return ((scene == 'reference_apartment' and task_id in {'H09', 'H10'})
            or (scene == 'office' and task_id in {'O01','O02','O03','O04','O05','O06','O07','O08','O09','O10'})
            or (scene == 'factory' and task_id in {'I01', 'I02', 'I03', 'I09'})
            or (scene == 'retail' and task_id == 'R06'))


def camera_fovy(name, *, scene=None, task=None, recorded_metadata=None):
    if recorded_metadata is not None:
        fovy = float(recorded_metadata[name]['fovy_deg'])
        if not np.isfinite(fovy) or not 0 < fovy < 180:
            raise ValueError(f'Invalid recorded camera FOV: {name}')
        return fovy
    if name.endswith('_wrist'):
        return CONFIG['sides'][name.removesuffix('_wrist')]['camera']['fovy_deg']
    if name == 'ego_view' and _uses_downward_head_view(scene, task):
        return H10_HEAD_FOVY_DEG
    return np.degrees(2*np.arctan(APERTURE_MM[1]/(2*FOCAL_LENGTH_MM)))


def camera_up(name):
    if name.endswith('_wrist'):
        return CONFIG['sides'][name.removesuffix('_wrist')]['camera']['up_in_wrist']
    return [0, 0, 1]


def camera_rigs(wrists=True, *, scene=None, task=None, recorded_metadata=None):
    """Task-specific live rigs, or the exact rigs sealed with a recording."""
    rigs = {name: (body, list(eye), list(forward))
            for name, (body, eye, forward) in RIGS.items()
            if wrists or name == 'ego_view'}
    if recorded_metadata is not None:
        for name in rigs:
            row = recorded_metadata[name]
            body = row['parent_body']
            eye = np.asarray(row['position_in_parent_m'], dtype=float)
            forward = np.asarray(row['forward_in_parent'], dtype=float)
            if (not isinstance(body, str) or not body
                    or eye.shape != (3,) or forward.shape != (3,)
                    or not np.isfinite(np.r_[eye, forward]).all()
                    or np.linalg.norm(forward) <= 1e-12):
                raise ValueError(f'Invalid recorded camera rig: {name}')
            rigs[name] = (body, eye.tolist(), forward.tolist())
        return rigs
    if _uses_downward_head_view(scene, task):
        # R06 looks 10 degrees higher; the other selected tasks use H10's rig.
        # At a 20 cm toe-to-bin gap the pedal is about 78 degrees below
        # horizontal. Cover 15 to 85 degrees below horizontal so both the
        # close pedal and the initial tabletop bottle remain in view.
        body, eye, _ = rigs['ego_view']
        task_id = task.get('id') if isinstance(task, dict) else task
        pitch = np.radians(R06_HEAD_PITCH_DEG if scene == 'retail' and task_id == 'R06'
                           else H10_HEAD_PITCH_DEG)
        rigs['ego_view'] = (body, eye, [float(np.cos(pitch)), 0., -float(np.sin(pitch))])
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
