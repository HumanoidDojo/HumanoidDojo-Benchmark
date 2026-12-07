"""Run inside Isaac Sim after the recorder has created its actual cameras.

Example:
    apply_recording_profile(['/World/Robot/head_camera', '/World/Robot/left_wrist_camera'])
This does not move cameras or change their calibrated projection/distortion.
"""
import json
from pathlib import Path

def load_profile(profile_path=None):
    return json.loads(Path(profile_path or Path(__file__).resolve().parent/'recording_profile.json').read_text(encoding='utf8'))

def apply_recording_profile(camera_paths, profile_path=None):
    import carb,omni.usd
    from pxr import UsdGeom,Sdf
    if not camera_paths:
        raise ValueError('Pass the actual robot camera prim paths; review cameras are not robot camera calibration.')
    stage=omni.usd.get_context().get_stage()
    cameras=[stage.GetPrimAtPath(path) for path in camera_paths]
    if not all(p and p.IsA(UsdGeom.Camera) for p in cameras):
        raise ValueError('Every camera_paths entry must be an existing USD Camera prim.')
    profile=load_profile(profile_path)
    settings=carb.settings.get_settings()
    for key,value in profile['rtx_settings'].items():settings.set('/'+key.lstrip('/'),value)
    from pxr import Usd
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for p in cameras:
            p.AddAppliedSchema('OmniRtxCameraExposureAPI_1')
            for name,value in profile['camera_exposure'].items():p.CreateAttribute(name,Sdf.ValueTypeNames.Float).Set(value)
    assert_recording_profile(camera_paths, profile_path)
    return {'camera_paths':camera_paths,'capture_hz':profile['capture_hz'],'default_resolution':profile['default_resolution'],
            'note':'Keep calibrated camera resolution/K/distortion/pose. If resized, update K consistently. No robot timing or trajectory validation is implied.'}

def assert_recording_profile(camera_paths, profile_path=None):
    import carb,omni.usd
    s=carb.settings.get_settings();stage=omni.usd.get_context().get_stage()
    if s.get('/rtx/useViewLightingMode'):
        raise RuntimeError('Camera Light was enabled. Stop this capture batch and restore scene lighting before recording.')
    if s.get('/rtx/post/histogram/enabled'):
        raise RuntimeError('Automatic exposure was enabled; stop this capture batch.')
    profile=load_profile(profile_path)
    # Validate critical process settings as well as camera attributes.
    for key in ('rtx/rendermode', 'rtx/translucency/worldEps',
                'rtx/post/tonemap/filmIso', 'rtx/post/tonemap/exposureTime',
                'rtx/post/tonemap/fNumber'):
        if key not in profile['rtx_settings']:
            continue
        value=profile['rtx_settings'][key]
        actual=s.get('/'+key)
        matches=(actual == value) if isinstance(value, str) else (
            isinstance(actual, (int, float)) and abs(actual-value) <= 1e-5)
        if not matches:
            raise RuntimeError(f'Render setting changed: /{key}={actual}; expected {value}.')
    expected=profile['camera_exposure']
    for path in camera_paths:
        for name,value in expected.items():
            actual=stage.GetPrimAtPath(path).GetAttribute(name).Get()
            if actual is None or abs(actual-value)>1e-5:
                raise RuntimeError(f'Camera exposure changed: {path} {name}={actual}; expected {value}.')
    return True

if __name__=='__main__':
    print('Import this script, then call apply_recording_profile([...actual robot camera paths...]).')
