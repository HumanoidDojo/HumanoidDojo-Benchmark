"""Validate the pallet-side two-tier cart with the production MuJoCo model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco
import numpy as np


def hashes(paths):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def placement_probe(env, height):
    """Release the real carton onto either deck, then run the real cargo rule."""
    from humanoidbench.execution.geometry import Geometry
    from humanoidbench.execution.evaluator import Evaluator
    env.reset()
    m, d = env.model, env.data
    g = Geometry(env)
    cart = m.body('F06').id
    box = m.body('F11').id
    qa = int(m.jnt_qposadr[m.body_jntadr[box]])
    lo, _ = g.bounds('F11')
    bottom_offset = lo[2] - d.xpos[box, 2]
    target = d.xpos[cart] + d.xmat[cart].reshape(3, 3) @ np.array([0., 0., height + .003])
    d.qpos[qa:qa+3] = target - [0., 0., bottom_offset]
    d.qpos[qa+3:qa+7] = d.xquat[cart]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    # The carton starts 3 mm above the deck; no scripted support force.
    env.step(nstep=150)
    mujoco.mj_forward(m, d)
    evaluator = Evaluator(env, Geometry(env))
    success, evidence = evaluator.check(
        {'kind': 'cargo', 'object': 'F11', 'destination': 'F06', 'mode': 'surface'}, {})
    assert evidence['destination_support'], evidence
    assert success == (height > .5), evidence
    return {'height_local_m': height, 'cargo_success': success, 'evidence': evidence}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    p.add_argument('--sonic-root', type=Path, default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.humanoidbench_root))
    from humanoidbench.env import SceneEnv
    from humanoidbench.execution.geometry import Geometry
    from g1_humanoidbench_tasks import configure, spec
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    from g1_humanoidbench_bridge import SonicAdapter
    from g1_humanoidbench_factory_cart import BOXES, PROFILE, UPPER_TOP
    from g1_spatial_randomization import SpatialRandomizer
    from check_g1_spatial_randomization import test_task

    root = args.humanoidbench_root
    sources = [root/'scenes/factory/scene.xml', root/'scenes/factory/scene_g1.xml',
               root/'scenes/factory/task40_authoring.json',
               root/'source/blender_master/factory.blend',
               root/'isaac_assets/factory/dual_render.usdc']
    original = hashes(sources)
    report = {'status': 'running', 'profile': PROFILE, 'upper_top_local_m': UPPER_TOP,
              'actual_dds_gui_rtx_tested': False, 'tasks': []}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for task in ('I08', 'I10', 'I09'):
        e = SceneEnv('factory', robot=True, task=task)
        try:
            old = e.model
            preserved = {k: getattr(old, k).copy() for k in
                         ('body_mass', 'body_ipos', 'body_inertia', 'body_iquat')}
            source_cart_geoms = {old.geom(i).name for i in range(old.ngeom)
                                 if old.geom_bodyid[i] == old.body('F06').id}
            site = old.site('F06_grasp').pos.copy()
            source_joints = {old.joint(i).name for i in range(old.njnt)
                             if (old.joint(i).name or '').startswith('F06')}
            configure(e)
            attach_camera_mounts(e)
            m = e.model
            assert all(np.array_equal(getattr(m, k), v) for k, v in preserved.items())
            np.testing.assert_array_equal(m.site('F06_grasp').pos, site)
            assert source_cart_geoms <= {m.geom(i).name for i in range(m.ngeom)}
            live = 'F06' in e.task['physics_profile']['active_props']
            assert live == (task != 'I09')
            if live:
                assert source_joints <= {m.joint(i).name for i in range(m.njnt)}
            for name, pos, size, _ in BOXES:
                contact, visual = [m.geom(f'hb_F06_upper_{name}_{suffix}').id
                                   for suffix in ('contact', 'visual')]
                np.testing.assert_allclose(m.geom_pos[contact], pos, atol=1e-12)
                np.testing.assert_array_equal(m.geom_pos[contact], m.geom_pos[visual])
                np.testing.assert_allclose(m.geom_size[contact], size, atol=1e-12)
                np.testing.assert_array_equal(m.geom_size[contact], m.geom_size[visual])
                assert bool(m.geom_contype[contact]) == live
                assert not m.geom_contype[visual] and not m.geom_conaffinity[visual]
            model_id = id(m)
            attach_camera_mounts(e)
            assert id(e.model) == model_id
            for _ in range(2):
                e.reset()
                assert e.model.geom('hb_F06_upper_deck_contact').id >= 0
            if task == 'I10':
                g = Geometry(e)
                lo, _ = g.region('F06')
                assert abs(lo[2] - (e.data.xpos[m.body('F06').id, 2] + UPPER_TOP)) < 1e-10
                report['placement_probes'] = [placement_probe(e, UPPER_TOP), placement_probe(e, .22)]
            e.reset()
            adapter = SonicAdapter(e, args.sonic_root)
            adapter.initialize()
            new_geoms = {g for g in range(m.ngeom) if (m.geom(g).name or '').startswith('hb_F06_upper_')}
            for c in e.data.contact:
                if c.geom1 in new_geoms or c.geom2 in new_geoms:
                    other = c.geom2 if c.geom1 in new_geoms else c.geom1
                    if m.body(int(m.geom_bodyid[other])).name.startswith('g1_'):
                        assert c.dist >= -.002, ('new G1 penetration', task, c.dist)
            report['tasks'].append({'task': task, 'active': live,
                                    'chassis_casters_handle_and_inertia_preserved': True,
                                    'reset_and_recompile_idempotent': True})
        finally:
            e.close()
    # Reuse the established spatial checks for the two affected real tasks.
    random_args = SimpleNamespace(sonic_root=args.sonic_root, seed=20261031)
    report['spatial_resets'] = [test_task(random_args, SpatialRandomizer, 'factory', task)
                               for task in ('I08', 'I10')]
    assert 'cart_structure_overrides' not in spec('retail', 'R05')
    assert hashes(sources) == original
    report.update(status='passed', source_files_unchanged=original,
                  physics_steps=300, other_scene_unchanged=True)
    (args.output_dir/'mujoco.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'report': str(args.output_dir/'mujoco.json')}))


if __name__ == '__main__':
    main()
