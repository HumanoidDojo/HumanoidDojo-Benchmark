Store Right80: Portable Isaac Sim Visual Scene

Extract the complete archive and retain all subdirectories. Use a short path, such as D:/Scenes/Right80_Portable, especially on Windows. Do not copy only one USD file.

Moving-camera and robot-pose preview:
1. In Isaac Sim, use File > Open to load Open_MovingCamera.usdc.
2. In Script Editor, open open_preview_in_isaac.py and click Run. It resolves resources relative to the package, loads the USD, applies the fixed profile, and disables CameraLight and automatic exposure.
3. Wait for textures and materials, then press Play. Frames 0-59 at 30 fps represent approximately two seconds.
4. If opening the USD directly, select /World/MotionTestObserverCamera. Run the helper script to apply process-level rendering settings; loading USD alone is insufficient.

Store-only entry: Store_Right80/Store_Right80_Preview_5060.usda, using textures capped at 2K.
High-resolution entry: Store_Right80/Store_Right80.usda.

The visual package contains the store USD, G1 visual geometry, a 60-frame pose animation, moving-camera animation, PBR textures, glass MDL, lights, and exposure configuration. Asset references are relative to the package.

The historical authoring package also contained G1_moving_camera_2s.mp4 and Store_Right80/original_mujoco. These are not included in this public rendering supplement; use the separate CPU bundle for physics assets.

The embedded robot animation is a deterministic forward-kinematics visual preview, not a PhysX-controlled robot or a complete interactive task. Historical authoring validation used Isaac Sim 6.2.0-rc.14 and RTX5060. The corrected task-rendering configuration was checked in Isaac Sim 5.1 with RaytracedLighting. A 30 fps timeline does not guarantee 30 fps wall-clock performance. Fixed exposure does not eliminate all temporal noise from reflections and fine textures.
