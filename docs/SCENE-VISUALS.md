# 741 visual assets for Office, Retail and Factory

The v1.1 full40 asset archive replaces legacy compatibility USD contents with references to the unchanged 741 main scenes. Robot visuals are separated into `robot.usdc`. Thirty task entries retain the same composed scene content; the MuJoCo archive is unchanged. Seventy unreferenced legacy textures are removed. No policy or controller weights are distributed.

Follow [asset installation](SCENE-ASSET-INSTALLATION.md) to download and assemble assets with Git-managed runtime files. The assembled `bundle/scene-visuals.json` maps public task IDs to runtime task IDs, USD stages, profiles and body bindings. Public O01/O02/O03 map to O03/O01/O02; R01/R02/R03 map to R08/R03/R01.

With a separately installed Isaac Sim 5.1 Python, run:

```bash
/path/to/isaac/python tools/render_scene_preview.py --bundle /absolute/assembled/bundle --task O01 --output /absolute/new-preview
```

This produces a static preview and exits. It performs no policy inference or physics stepping, and does not measure task success. The live renderer must use the MuJoCo camera pose and field of view; the saved preview camera is not a policy observation.

The preserved profiles use PathTracing, four samples per pixel, OptiX denoising and fixed exposure. Profile files and canonical visual assets are unchanged. `visual-assets.json` and `visual-validation.json` in the assembled bundle record replacement and integrity checks. The separate XR-1 H01/01 reproduction remains unchanged.
