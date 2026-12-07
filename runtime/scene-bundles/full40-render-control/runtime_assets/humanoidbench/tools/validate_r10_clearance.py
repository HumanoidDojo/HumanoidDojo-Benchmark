"""Current R10 trolley cargo clearance; static geometry, not robot execution."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(os.environ.get('ROBOCASA_TOOLS', '/home/wbc/projects_5090/BenchMark/robocasa-tools'))
sys.path[:0] = [str(ROOT), str(TOOLS)]

from humanoidbench.env import SceneEnv
from humanoidbench.execution.geometry import Geometry
from g1_humanoidbench_camera_mounts import attach_camera_mounts
import g1_humanoidbench_tasks as runtime_tasks
from g1_humanoidbench_r10_cart import BODY, PUSH_HANDLE_SITE


@contextmanager
def runtime_r10():
    # The task-only articulated cart is compiled by the production launcher.
    with SceneEnv('retail', robot=True, task='R10') as env:
        runtime_tasks.configure(env)
        attach_camera_mounts(env, appearance_profile='original')
        yield env


def check_clearance(env):
    geometry = Geometry(env)
    model, data = env.model, env.data
    contents = ['R20', 'R23']
    initial = data.qpos.copy()
    pairs = []
    for first, second in [('R20', 'R23')] + [(name, BODY) for name in contents]:
        distance = min(mujoco.mj_geomDistance(model, data, a, b, 1., None)
                       for a in geometry.ids(first) for b in geometry.ids(second))
        assert distance > -.0002, (first, second, distance)
        pairs.append({'a': first, 'b': second, 'clearance_mm': float(distance * 1000)})
    checks = []
    for name in contents:
        joint = int(model.body_jntadr[model.body(name).id])
        address = int(model.jnt_qposadr[joint])
        others = [BODY] + [other for other in contents if other != name]
        for dz in np.linspace(0., .4, 41):
            data.qpos[:] = initial
            data.qpos[address + 2] += dz
            mujoco.mj_forward(model, data)
            distance = min(mujoco.mj_geomDistance(model, data, a, b, 1., None)
                           for other in others for a in geometry.ids(name)
                           for b in geometry.ids(other))
            assert distance >= -.0002, (name, dz, distance)
        checks.append({'object': name, 'vertical_extraction_m': .4,
                       'samples': 41, 'collision_free': True})
    data.qpos[:] = initial
    mujoco.mj_forward(model, data)
    return {'scope': 'R10 trolley inter-object and 0.4 m vertical extraction clearance; '
                     'no robot grasp execution.',
            'cart': BODY, 'pair_clearances': pairs, 'extraction': checks}


def check_handle(env):
    model, data = env.model, env.data
    handle = data.site_xpos[model.site(PUSH_HANDLE_SITE).id]
    assert .89 <= handle[2] <= .93
    assert handle[0] > data.xpos[model.body(BODY).id, 0]
    return {'scope': 'Current R10 fixed trolley push handle; no folding basket handle.',
            'cart': BODY, 'push_handle_world_m': handle.tolist(),
            'height_m': float(handle[2]),
            'free_base_joint': model.joint(int(model.body_jntadr[model.body(BODY).id])).name}


def main():
    with runtime_r10() as env:
        report = check_clearance(env)
        report['handle'] = check_handle(env)
    output = ROOT / 'artifacts/r10_grasp_clearance'
    output.mkdir(exist_ok=True)
    (output / 'checks.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
