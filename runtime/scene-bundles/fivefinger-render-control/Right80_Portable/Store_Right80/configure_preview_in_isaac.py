import carb,omni.usd
from omni.kit.viewport.utility import get_active_viewport
s=carb.settings.get_settings()
s.set('/rtx/rendermode','RealTimePathTracing')
s.set('/rtx/useViewLightingMode',False)
s.set('/rtx/viewLighting/intensity',100.0)
s.set('/rtx/post/histogram/enabled',False)
s.set('/app/viewport/grid/enabled',False)
viewport=get_active_viewport()
viewport.camera_path='/World/Choice_Floor_Scene/Choice_Floor_Scene'
viewport.set_texture_resolution((1280,880))
print('Stage Lights selected; camera exposure is authored on the USD camera. Formal RGB settings: recording_profile.json')
