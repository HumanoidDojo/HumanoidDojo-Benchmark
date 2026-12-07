"""Render the authored kitchen faucet in the actual apartment RTX scene."""
import argparse
import asyncio
import hashlib
import json
import os
import sys
import traceback
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', type=Path, required=True)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
os.environ['OMNI_KIT_ACCEPT_EULA'] = 'YES'

from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'renderer': 'RayTracedLighting',
    'width': 1200, 'height': 900,
    'extra_args': ['--/app/useFabricSceneDelegate=false']})
import carb
import numpy as np
import omni.usd
import omni.timeline
import omni.kit.renderer_capture
import omni.replicator.core as rep
from PIL import Image
from pxr import Gf, UsdGeom
from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
from humanoidbench.dual_engine import DualEngine

def wait(coroutine):
    task = asyncio.ensure_future(coroutine)
    while not task.done():
        app.update()
    return task.result()

engine = None
try:
    settings = carb.settings.get_settings()
    for key in ('/app/asyncRendering', '/omni/replicator/asyncRendering',
                '/exts/isaacsim.core.throttling/enable_async',
                '/app/viewport/grid/enabled'):
        settings.set(key, False)
    settings.set('/omni/replicator/captureOnPlay', False)
    stage_path = ROOT / 'isaac_assets/reference_apartment/dual_render.usdc'
    wait(omni.usd.get_context().open_stage_async(str(stage_path)))
    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    engine = DualEngine('reference_apartment', stage, robot=False)
    engine.sync()
    for prim in stage.Traverse():
        if prim.GetTypeName() == 'Xform' and any(
                name in prim.GetName().lower() for name in ('ceiling', 'roof_beam')):
            UsdGeom.Imageable(prim).MakeInvisible()
    looks = json.loads((ROOT / 'isaac_assets/source_looks.json').read_text())['reference_apartment']
    calibration = looks.get('render_calibration', {}).get('isaac', {})
    if calibration.get('ocio_config'):
        settings.set('/rtx/post/tonemap/ocio/cfgFilePath',
            str((ROOT / calibration['ocio_config']).with_name('isaac_agx.ocio')))
        settings.set('/rtx/post/tonemap/ocio/currentDisplay', 'sRGB')
        settings.set('/rtx/post/tonemap/ocio/currentView', looks['view']['transform'])
        settings.set('/rtx/post/tonemap/ocio/currentLook', '')
        settings.set('/rtx/post/tonemap/ocio/enabled', True)
    camera = UsdGeom.Camera.Define(stage, '/World/FaucetDetailCamera')
    camera.CreateHorizontalApertureAttr().Set(24.)
    camera.CreateVerticalApertureAttr().Set(18.)
    camera.CreateClippingRangeAttr().Set(Gf.Vec2f(.01, 1000.))
    transform = UsdGeom.Xformable(camera).MakeMatrixXform()
    product = rep.create.render_product(str(camera.GetPath()), (1200, 900))
    rgb = rep.AnnotatorRegistry.get_annotator('rgb')
    rgb.attach([product])
    body = engine.env.model.body('kitchen_sink').id
    rotation = engine.env.data.xmat[body].reshape(3, 3)
    origin = engine.env.data.xpos[body]
    def world(point):
        return origin + rotation @ np.asarray(point)
    views = (
        ('kitchen_faucet_isaac_context.png', (.52, -.88, 1.62), (0., -.02, 1.11), 20.),
        ('kitchen_faucet_isaac_detail.png', (.32, -.51, 1.48), (0., .07, 1.18), 30.),
        ('kitchen_faucet_isaac_side.png', (-.48, -.30, 1.42), (0., .09, 1.18), 29.),
    )
    records = []
    for name, eye, target, focal in views:
        camera.CreateFocalLengthAttr().Set(focal)
        transform.Set(Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*map(float, world(eye))),
            Gf.Vec3d(*map(float, world(target))),
            Gf.Vec3d(0., 0., 1.)).GetInverse())
        for _ in range(36):
            engine.sync()
            app.update()
        path = args.output_dir / name
        deadline = time.monotonic() + 15.
        while True:
            before = timeline.get_current_time()
            rep.orchestrator.step(rt_subframes=1, pause_timeline=True,
                                  delta_time=0., wait_for_render=True)
            assert not timeline.is_playing()
            assert abs(timeline.get_current_time() - before) < 1e-9
            pixels = np.asarray(rgb.get_data())
            if pixels.shape[:2] == (900, 1200):
                break
            if time.monotonic() >= deadline:
                raise ValueError(f'RGB frame unavailable: {pixels.shape}')
            app.update()
        pixels = pixels[:, :, :3]
        assert pixels.std() > 3. and pixels.max() > 30, 'Empty RGB render'
        Image.fromarray(pixels).save(path)
        assert path.is_file() and path.stat().st_size > 1000, path
        records.append({'image': str(path), 'eye_local': eye, 'target_local': target,
                        'focal_length_mm': focal,
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        print('RENDERED', path, flush=True)
    error = engine.pose_error()
    assert all(error[key] < 1e-5 for key in (
        'position_m', 'rotation_rad', 'deformed_vertices_m')), error
    assert not timeline.is_playing() and float(engine.env.data.time) == 0.
    report = {'status': 'pass', 'renderer': 'Isaac Sim RTX RayTracedLighting',
        'scene': 'reference_apartment', 'source_blend_sha256':
        hashlib.sha256((ROOT / 'source/blender_master/reference_apartment.blend').read_bytes()).hexdigest(),
        'physics_steps': 0, 'pose_error': error, 'views': records}
    (args.output_dir / 'isaac_render_validation.json').write_text(json.dumps(report, indent=2) + '\n')
except BaseException as exc:
    (args.output_dir / 'isaac_render_validation.json').write_text(json.dumps({
        'status': 'failed', 'reason': str(exc), 'traceback': traceback.format_exc()
    }, indent=2) + '\n')
    traceback.print_exc()
    raise
finally:
    if engine is not None:
        engine.close()
    app.close()
