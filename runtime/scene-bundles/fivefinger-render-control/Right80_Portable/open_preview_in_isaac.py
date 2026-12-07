"""Isaac Sim Script Editor: File > Open this script, then Run."""
import asyncio
import runpy
from pathlib import Path
import omni.usd

stage = omni.usd.get_context().get_stage()
root_path = stage.GetRootLayer().realPath if stage else ''
if root_path and Path(root_path).name == 'Open_MovingCamera.usdc':
    PACKAGE = Path(root_path).resolve().parent
elif '__file__' in globals() and Path(__file__).name == 'open_preview_in_isaac.py':
    PACKAGE = Path(__file__).resolve().parent
else:
    raise RuntimeError('First use File > Open to load Open_MovingCamera.usdc, then run this script in Script Editor.')

async def open_preview():
    import omni.usd
    import omni.timeline
    import omni.kit.app
    from omni.kit.viewport.utility import get_active_viewport
    await omni.usd.get_context().open_stage_async(str(PACKAGE / 'Open_MovingCamera.usdc'))
    app = omni.kit.app.get_app()
    for _ in range(10):
        await app.next_update_async()
    helper = runpy.run_path(str(PACKAGE / 'Store_Right80/apply_recording_profile.py'))
    cameras = ['/World/MotionTestObserverCamera', '/World/MotionTestWristCamera']
    helper['apply_recording_profile'](cameras)
    guard = runpy.run_path(str(PACKAGE / 'fixed_exposure_guard.py'))
    guard['install'](cameras, helper['assert_recording_profile'])
    viewport = get_active_viewport()
    if viewport:
        viewport.camera_path = '/World/MotionTestObserverCamera'
        viewport.set_texture_resolution((1280, 720))
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    timeline.set_start_time(0.0)
    timeline.set_end_time(2.0)
    timeline.set_current_time(0.0)
    print('new_store ready. Auto exposure and CameraLight are locked OFF. Press Play for the 2-second preview.')

asyncio.ensure_future(open_preview())
