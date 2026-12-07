Store Right80: Isaac Sim Visual Scene

Open Store_Right80_Preview_5060.usda for textures capped at 2K, or Store_Right80.usda for the high-resolution entry. Example cameras are /World/Choice_Floor_Scene/Choice_Floor_Scene and /World/Review_Counter/Review_Counter. Retain textures, materials, provenance, and all other subdirectories.

Material and lighting adaptations
- USD PreviewSurface color, roughness, and normal textures, together with MDL glass, avoid the historical Kit MaterialX JIT stall.
- Original MaterialX networks remain as inactive backups.
- UV mappings were regenerated for 190 components and three approved materials were rebaked to remove countertop artifacts.
- Six original area lights are retained, together with an explicitly named fixed indoor fill and an environment light.
- Use Stage Lights, with Camera Light disabled. Its inactive fallback intensity is 100.

Corrected default preview profile
- recording_profile.json: 1280x720, 30 Hz simulation timing, RaytracedLighting.
- ISO 1200, exposure time 1/60 s, exposure f/2.8, compensation -0.65 EV; automatic exposure disabled, ACES tone mapping, neutral fixed white point.
- rtx/translucency/worldEps=0 corrects the oden-cooker refraction artifact.
- Camera fStop=0 disables depth of field; motion blur is disabled. Depth-of-field aperture and exposure aperture are separate settings.
- Call apply_recording_profile.py after creating the actual camera prims. Preserve robot camera calibration and mounting transforms; retain calibrated resolution or explicitly rescale intrinsics if resizing.
- The 30 Hz sampling interval does not guarantee real-time rendering. Wait for each captured frame; do not drop or duplicate frames to manufacture a frame rate.
- Raw capture may include PNG, simulation timestamps, intrinsics/distortion, and per-frame camera poses. MP4 is a review format.
- Task ego profiles are supplied separately under training_camera_reference and use 640x480 at 30 or 50 Hz.

Validation history
Historical authoring validation on Isaac Sim 6.2 and RTX5060 captured 30 static 1280x720 frames. Its records remain in provenance/recording_smoke_report.json; archived historical results are not claims that every original review artifact is distributed here. The 2026-12-07 corrected profiles were separately checked in Isaac Sim 5.1. These static checks do not establish robot-motion accuracy, hardware calibration, or multi-camera synchronization. Blender AgX and RTX ACES differ; pixel equivalence is not claimed.

Physics
This USD is a visual/replay scene, not a replacement PhysX task. Use the separate CPU bundle for MuJoCo XML/MJB models, collisions, masses, friction, and initial states. The historical original_mujoco directory is excluded from this public rendering supplement.
