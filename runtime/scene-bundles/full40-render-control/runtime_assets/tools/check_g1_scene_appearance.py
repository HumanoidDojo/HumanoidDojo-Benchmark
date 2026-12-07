"""Check appearance-only variants against the current four production scenes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from g1_scene_appearance import (CONFIG_PATH, MATERIAL_FIELDS, LIGHT_FIELDS,
                                 HEADLIGHT_FIELDS, PROFILE_NAMES, apply_mujoco)


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def model_arrays(model):
    return {name: array_hash(value) for name in dir(model)
            if isinstance(value := getattr(model, name), np.ndarray)}


def light_hash(model):
    return {name: array_hash(getattr(model.vis.headlight, name)) for name in HEADLIGHT_FIELDS}


def files_hash(paths):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.humanoidbench_root))
    from humanoidbench.env import SceneEnv
    from g1_humanoidbench_tasks import configure
    from g1_humanoidbench_camera_mounts import attach_camera_mounts

    root = args.humanoidbench_root
    cases = [('office', 'O06'), ('retail', 'R05'), ('factory', 'I10'), ('reference_apartment', 'H01')]
    paths = [root/'isaac_assets/source_looks.json']
    for scene, _ in cases:
        paths += [root/'scenes'/scene/'scene.xml', root/'scenes'/scene/'scene_g1.xml',
                  root/'isaac_assets'/scene/'dual_render.usdc']
    sources = files_hash(paths)
    report = {'status': 'running', 'config_sha256': hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
              'scenes': [], 'actual_rtx_tested_by_this_check': False}
    for scene, task in cases:
        e = SceneEnv(scene, robot=True, task=task)
        try:
            configure(e)
            attach_camera_mounts(e)
            m = e.model
            baseline, lights = model_arrays(m), light_hash(m)
            qpos, qvel = e.data.qpos.copy(), e.data.qvel.copy()
            scene_report = {'scene': scene, 'task': task, 'model_arrays_checked': len(baseline), 'profiles': []}
            # The existing default must be identical, including unselected materials.
            apply_mujoco(e, 'original')
            assert model_arrays(m) == baseline and light_hash(m) == lights
            allowed = set(MATERIAL_FIELDS + LIGHT_FIELDS) | {
                '_sizes', 'mat_texid', 'mesh_pathadr', 'mesh_texcoord',
                'name_actuatoradr', 'name_excludeadr', 'name_matadr', 'name_sensoradr',
                'name_texadr', 'names_map', 'tex_adr', 'tex_data', 'tex_height',
                'tex_nchannel', 'tex_pathadr', 'tex_type', 'tex_width'}
            for profile in PROFILE_NAMES[1:]:
                attach_camera_mounts(e, appearance_profile=profile)
                m = e.model
                manifest = apply_mujoco(e, profile)
                current = model_arrays(m)
                changed = {key for key, value in current.items() if value != baseline[key]}
                assert changed and changed <= allowed, changed - allowed
                # Every non-visual array, including mesh vertices/faces and all
                # collisions, physical parameters, camera poses and joints is exact.
                np.testing.assert_array_equal(e.data.qpos, qpos)
                np.testing.assert_array_equal(e.data.qvel, qvel)
                apply_mujoco(e, profile)
                assert model_arrays(m) == current
                cached = e.model
                attach_camera_mounts(e, appearance_profile=profile)
                assert e.model is cached
                e.reset()
                assert model_arrays(m) == current, 'reset changed fixed appearance/model'
                mids = {m.material(scene+'_'+name.replace(' ', '_')).id for name in manifest['materials']}
                selected_texture_ids = {int(m.mat_texid[mid, 1]) for mid in mids}
                assert all(tid >= 0 for tid in selected_texture_ids)
                scene_report['profiles'].append({'profile': profile, 'changed_arrays': sorted(changed),
                                                 'selected_materials': len(mids),
                                                 'idempotent_and_reset_stable': True})
                attach_camera_mounts(e, appearance_profile='original')
                apply_mujoco(e, 'original')
                assert model_arrays(e.model) == baseline and light_hash(e.model) == lights
            scene_report.update(original_exactly_preserved=True, original_exactly_restored=True,
                                recompilation_invalidates_cache=True,
                                layout_physics_camera_mesh_geometry_unchanged=True)
            report['scenes'].append(scene_report)
            print(scene, 'passed', flush=True)
        finally:
            e.close()
    assert files_hash(paths) == sources
    report.update(status='passed', source_files_unchanged=sources)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'mujoco.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'status': 'passed', 'report': str(args.output_dir/'mujoco.json')}))


if __name__ == '__main__':
    main()
