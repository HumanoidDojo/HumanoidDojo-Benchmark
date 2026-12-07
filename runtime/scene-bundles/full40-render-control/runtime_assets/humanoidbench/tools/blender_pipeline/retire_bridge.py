"""Retire the pose-bridge implementation after validating native scene migration."""
from pathlib import Path
import zipfile,json
R=Path(__file__).resolve().parents[2];keys=['office','retail','factory','reference_apartment']
reports=[json.loads((R/'artifacts/isaac_native'/f'{k}_validation.json').read_text()) for k in keys]
assert all(not r['mujoco_imported'] and r['finite_after_60_steps'] and r['save_restore_passed'] and not r.get('diagnostic_no_collisions') and all(t.get('responded',t.get('passed',False)) for t in r['tests']) for r in reports)
for key,r in zip(keys,reports):
 assert r['source_sha256']==json.loads((R/'isaac_assets'/key/'authoring_manifest.json').read_text())['source_sha256']
paths=[R/'isaac_view.py',R/'tools/build_isaac_stage.py',R/'tools/build_native_isaac.py',R/'README.md']
for key in keys:
 paths += [R/'isaac_assets'/key/name for name in ['scene.usdc','scene_g1.usdc','bridge.json','bridge_g1.json']]
archive=R/'source/history/retired_pose_bridge.zip';archive.parent.mkdir(exist_ok=True)
if not archive.exists():
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in paths:
   if p.exists():z.write(p,p.relative_to(R))
for p in paths:
 if p.exists() and p.name!='README.md':p.unlink()
(R/'isaac_view.py').write_text('"""Compatibility command: native Isaac only; the MuJoCo pose bridge was removed."""\nfrom pathlib import Path\nimport runpy\nrunpy.run_path(str(Path(__file__).with_name("isaac_native_view.py")),run_name="__main__")\n')
(R/'tools/build_native_isaac.py').write_text('"""Compatibility command: build native physics from Blender authoring manifest."""\nfrom pathlib import Path\nimport runpy\nrunpy.run_path(str(Path(__file__).parent/"blender_pipeline/build_native.py"),run_name="__main__")\n')
print('RETIRED_BRIDGE',archive)
