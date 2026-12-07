"""Real H01 pose fixture for testing per-episode appearance in Isaac.

No headset, SONIC, live collection, or physics execution. Actions supplied by
the subsequent native schema builder are synthetic zeros.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys

sys.path.insert(0, '/home/wbc/projects/humanoidbench')
from humanoidbench.env import SceneEnv
from g1_humanoidbench_tasks import configure
from g1_humanoidbench_camera_mounts import attach_camera_mounts
from g1_scene_appearance import apply_mujoco
from g1_scene_recording import write_manifest, scene_snapshot
from g1_humanoidbench_bridge import SonicAdapter
from appearance_randomization import ResetAppearance

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', type=Path, required=True)
args = parser.parse_args()
root = args.output_dir.resolve(); root.mkdir(exist_ok=False)
producer = root / 'producer'; producer.mkdir()
r = ResetAppearance('random', 42)
a = SimpleNamespace(task='H01', humanoidbench_root=Path('/home/wbc/projects/humanoidbench'),
    sonic_root=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'),
    factory_background_physics='task_selective', appearance_profile=r.current,
    capture_wrist_cameras=True, capture_camera_fps=50, output_dir=producer)
with SceneEnv('reference_apartment', robot=True, task='H01') as env:
    configure(env)
    attach_camera_mounts(env, appearance_profile=r.current); apply_mujoco(env, r.current)
    r.compile_variants(env)
    path, sha, manifest = write_manifest(env, a)
    snapshots = []
    attach_camera_mounts(env, appearance_profile='midday'); apply_mujoco(env, 'midday')
    adapter = SonicAdapter(env, a.sonic_root); adapter.initialize(None)
    for index in range(2):
        env.data.time = index * .02
        snapshots.append(scene_snapshot(env, 'RANDOM-STYLE-RENDER-TEST', 'running', index, path, sha))
    (root / 'snapshots.json').write_text(json.dumps(dict(snapshots=snapshots, fps=50)))
    print('Real scene pose fixture: initial evening / episode midday; synthetic zero actions.', flush=True)
