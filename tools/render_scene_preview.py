"""Render one static 741 task-stage preview and exit (no policy or physics).

Run with Isaac Sim 5.1's Python after separately accepting NVIDIA's terms.
This validates assets and rendering, not task success or a policy observation.
"""
import argparse
import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_assets import resolve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', required=True, type=Path)
    p.add_argument('--task', required=True, help='Public task ID')
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    row = resolve(a.bundle.resolve(), a.task)
    if a.output.exists():
        p.error('Output must be a new directory')
    a.output.mkdir(parents=True)
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'renderer': 'PathTracing',
                         'width': 640, 'height': 480, 'multi_gpu': False,
                         'extra_args': ['--/app/useFabricSceneDelegate=false']})
    try:
        import carb
        import numpy as np
        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        from PIL import Image
        from pxr import UsdGeom, Sdf
        future = asyncio.ensure_future(omni.usd.get_context().open_stage_async(row['stage']))
        while not future.done():
            app.update()
        if not future.result()[0]:
            raise RuntimeError('Stage loading failed')
        stage = omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        omni.timeline.get_timeline_interface().stop()
        profile = json.loads(Path(row['profile']).read_text())
        for key, value in profile['settings'].items():
            if key.endswith('cfgFilePath'):
                value = str((a.bundle / value).resolve(strict=True))
            carb.settings.get_settings().set(key, value)
        camera = '/World/ExoFollow'
        if not stage.GetPrimAtPath(camera):
            raise ValueError('Task preview camera missing')
        UsdGeom.Camera(stage.GetPrimAtPath(camera)).GetFStopAttr().Set(0.0)
        product = rep.create.render_product(camera, (640, 480))
        prim = stage.GetPrimAtPath(str(product.path))
        for key, value in profile['render_product_attributes'].items():
            kind = Sdf.ValueTypeNames.Bool if isinstance(value, bool) else Sdf.ValueTypeNames.Float if isinstance(value, float) else Sdf.ValueTypeNames.Int
            prim.CreateAttribute(key, kind).Set(value)
        annotator = rep.AnnotatorRegistry.get_annotator('rgb')
        annotator.attach([product])
        for _ in range(32):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
        rgb = np.asarray(annotator.get_data())[:, :, :3].copy()
        if rgb.shape != (480, 640, 3) or rgb.std() <= 1:
            raise ValueError('Blank or malformed render')
        Image.fromarray(rgb).save(a.output / 'preview.png')
        (a.output / 'validation.json').write_text(json.dumps({
            'status': 'passed', 'task': row['public_task'], 'runtime_task': row['runtime_task'],
            'scope': 'static task-stage render; not policy inference or success evaluation',
            'physics_steps': 0, 'renderer': 'PathTracing', 'profile': profile,
            'rgb_std': float(rgb.std()), 'frames': 32,
        }, ensure_ascii=False, indent=2) + '\n')
        annotator.detach([product])
        product.destroy()
    finally:
        app.close()


if __name__ == '__main__':
    main()
