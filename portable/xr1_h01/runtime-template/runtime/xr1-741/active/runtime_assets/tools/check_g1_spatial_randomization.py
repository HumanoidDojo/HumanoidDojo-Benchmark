"""CPU checks for per-episode spatial initialization; no DDS, GUI or renderer."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time
from unittest.mock import patch

import mujoco
import numpy as np


FINE_TASKS = {
    'H08', 'O02', 'O04', 'O07', 'O08', 'R02', 'R04', 'R05',
    'R09', 'R07', 'R10', 'I05', 'I07',
}
QUICK_CASES = [
    ('reference_apartment', 'H01'), ('reference_apartment', 'H03'),
    ('reference_apartment', 'H06'), ('reference_apartment', 'H08'),
    ('office', 'O02'), ('office', 'O06'), ('retail', 'R03'),
    ('factory', 'I08'), ('factory', 'I09'), ('factory', 'I10'),
]
MODEL_FIELDS = (
    'body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_pos', 'body_quat',
    'jnt_type', 'jnt_range', 'jnt_stiffness', 'dof_damping', 'dof_armature',
    'dof_frictionloss', 'actuator_gainprm', 'actuator_biasprm', 'actuator_gear',
    'actuator_ctrlrange', 'actuator_forcerange', 'jnt_actfrcrange',
    'geom_size', 'geom_pos', 'geom_quat', 'geom_contype', 'geom_conaffinity',
    'geom_friction', 'geom_solref', 'geom_solimp', 'geom_rgba', 'geom_matid',
    'mat_rgba', 'mat_texid', 'mat_shininess', 'mat_specular', 'mat_reflectance',
    'tex_data', 'mesh_vert', 'cam_pos', 'cam_quat', 'cam_fovy',
    'light_pos', 'light_dir', 'light_ambient', 'light_diffuse', 'light_specular',
)


def digest(value):
    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.tobytes()).hexdigest()


def fixed_parameters(model):
    result = {name: digest(getattr(model, name)) for name in MODEL_FIELDS if hasattr(model, name)}
    for name in ('timestep', 'integrator', 'solver', 'iterations', 'tolerance', 'gravity'):
        result['opt.' + name] = digest(getattr(model.opt, name))
    from g1_humanoidbench_cameras import CONFIG, RIGS, RESOLUTION
    result['virtual_camera_rigs'] = hashlib.sha256(
        json.dumps([CONFIG, RIGS, RESOLUTION], sort_keys=True).encode()).hexdigest()
    return result


def root_addresses(model):
    result = {}
    for joint in range(model.njnt):
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            body = int(model.jnt_bodyid[joint])
            result[model.body(body).name] = int(model.jnt_qposadr[joint])
    return result


def yaw(quaternion):
    w, x, y, z = quaternion
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def angle_difference(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


def test_distribution(sample_robot_delta, seed, count):
    from g1_spatial_randomization import load_config
    limits = load_config()['robot']
    radius, yaw_limit = limits['radius_m'], limits['yaw_deg']
    rng = np.random.default_rng(seed)
    values = np.asarray([sample_robot_delta(rng, radius, yaw_limit) for _ in range(count)])
    assert values.shape == (count, 3) and np.isfinite(values).all()
    r2 = np.sum(values[:, :2] ** 2, axis=1) / radius ** 2
    assert r2.max() <= 1 + 1e-12
    assert np.max(np.abs(values[:, 2])) <= np.deg2rad(yaw_limit) + 1e-12
    # r^2/R^2, rather than r/R, must be uniform for uniform disk area.
    ordered = np.sort(r2)
    ks = max(np.max(np.arange(1, count + 1) / count - ordered),
             np.max(ordered - np.arange(count) / count))
    assert ks < .03, ('disk_area_ks', ks)
    assert abs(r2.mean() - .5) < .02
    assert np.max(np.abs((values[:, :2]/radius).mean(axis=0))) < .027
    yaw_unit = values[:, 2] / np.deg2rad(yaw_limit)
    assert abs(yaw_unit.mean()) < .03
    assert abs(np.mean(yaw_unit ** 2) - 1 / 3) < .025
    quadrants = [(values[:, 0] >= 0) & (values[:, 1] >= 0),
                 (values[:, 0] < 0) & (values[:, 1] >= 0),
                 (values[:, 0] < 0) & (values[:, 1] < 0),
                 (values[:, 0] >= 0) & (values[:, 1] < 0)]
    fractions = [float(mask.mean()) for mask in quadrants]
    assert max(abs(fraction - .25) for fraction in fractions) < .025
    return {'samples': count, 'robot_limits': limits,
            'mean_radius_m': float(np.linalg.norm(values[:, :2], axis=1).mean()),
            'fraction_beyond_old_15cm_radius': float((np.linalg.norm(values[:, :2], axis=1)>.15).mean()),
            'disk_r2_mean': float(r2.mean()), 'disk_area_ks': float(ks),
            'quadrant_fractions': fractions, 'yaw_mean_deg': float(np.rad2deg(values[:, 2].mean()))}


@contextmanager
def build_environment(args, scene, task):
    from humanoidbench.env import SceneEnv
    from g1_humanoidbench_tasks import configure
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    from g1_humanoidbench_bridge import SonicAdapter
    env = SceneEnv(scene, robot=True, task=task)
    try:
        configure(env, factory_background_physics='task_selective')
        attach_camera_mounts(env)
        adapter = SonicAdapter(env, args.sonic_root)
        adapter.initialize()
        yield env, adapter
    finally:
        env.close()


def assert_candidate(env, adapter, nominal, task, manifest):
    from g1_spatial_randomization import load_config
    config = load_config()
    limits, profiles = config['robot'], config['profiles']
    qpos = env.data.qpos
    assert np.isfinite(qpos).all() and np.isfinite(env.data.qvel).all()
    root = adapter.rootqa
    delta_xy = qpos[root:root + 2] - nominal[root:root + 2]
    assert np.linalg.norm(delta_xy) <= limits['radius_m'] + 1e-9, ('G1 disk range', delta_xy)
    delta_yaw = angle_difference(yaw(qpos[root + 3:root + 7]), yaw(nominal[root + 3:root + 7]))
    assert abs(delta_yaw) <= np.deg2rad(limits['yaw_deg']) + 1e-9
    assert manifest['sampling_limits'] == {'robot': limits, 'profiles': profiles}
    assert manifest['config_revision'] == config['revision']
    for name, address in root_addresses(env.model).items():
        np.testing.assert_allclose(np.linalg.norm(qpos[address + 3:address + 7]), 1, atol=1e-10)
        if not name.startswith('g1_') and task in FINE_TASKS:
            np.testing.assert_allclose(qpos[address:address + 7], nominal[address:address + 7], atol=1e-12)
    # High-level randomization must preserve all robot articulation targets.
    np.testing.assert_allclose(qpos[adapter.qa], nominal[adapter.qa], atol=1e-12)
    cart_name = {'I08': 'F06', 'I09': 'F05', 'I10': 'F06'}.get(task)
    if cart_name:
        address = root_addresses(env.model)[cart_name]
        np.testing.assert_allclose(qpos[address + 3:address + 7], nominal[address + 3:address + 7], atol=1e-12)
        assert np.max(np.abs(qpos[address:address + 2] - nominal[address:address + 2])) <= profiles['cart']['xy_m'] + 1e-9
    addresses = root_addresses(env.model)
    assert len(manifest['groups']) == len(manifest['group_deltas'])
    for group, delta in zip(manifest['groups'], manifest['group_deltas']):
        profile = profiles[group['profile']]
        assert max(abs(delta['dx_m']), abs(delta['dy_m'])) <= profile['xy_m'] + 1e-12
        assert abs(delta['yaw_rad']) <= np.deg2rad(profile['yaw_deg']) + 1e-12
        pivot = np.asarray(delta['pivot'])
        c, s = np.cos(delta['yaw_rad']), np.sin(delta['yaw_rad'])
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        shift = np.array([delta['dx_m'], delta['dy_m'], 0])
        for name in group['members']:
            address = addresses[name]
            expected = pivot + rotation @ (nominal[address:address + 3] - pivot) + shift
            np.testing.assert_allclose(qpos[address:address + 3], expected, atol=1e-10)
            # World-yaw perturbation preserves the original tilt relative to gravity.
            before, after = np.empty(9), np.empty(9)
            mujoco.mju_quat2Mat(before, nominal[address + 3:address + 7])
            mujoco.mju_quat2Mat(after, qpos[address + 3:address + 7])
            np.testing.assert_allclose(after.reshape(3, 3)[2], before.reshape(3, 3)[2], atol=1e-10)
    return {'robot_delta_xy_m': delta_xy.tolist(), 'robot_delta_yaw_deg': float(np.rad2deg(delta_yaw))}


def assert_transport_roundtrip(env):
    from g1_humanoidbench_bridge import encode_state, decode_state
    mirror = SimpleNamespace(model=env.model, data=mujoco.MjData(env.model),
                             whiteboard=SimpleNamespace(erased=np.zeros_like(env.whiteboard.erased)))
    metadata = decode_state(encode_state(env, 'spatial-check', 'running', 73), mirror)
    np.testing.assert_array_equal(mirror.data.qpos, env.data.qpos)
    np.testing.assert_array_equal(mirror.data.qvel, env.data.qvel)
    np.testing.assert_array_equal(mirror.whiteboard.erased, env.whiteboard.erased)
    assert metadata['epoch'] == 'spatial-check' and metadata['sequence'] == 73


def test_task(args, SpatialRandomizer, scene, task, deep=False):
    started = time.monotonic()
    with build_environment(args, scene, task) as (env, adapter):
        xml_path = Path(env.xml_path)
        source_hash = hashlib.sha256(xml_path.read_bytes()).hexdigest()
        SpatialRandomizer(env, seed=args.seed, enabled=False).reset(adapter=adapter)
        nominal = env.data.qpos.copy()
        fixed = fixed_parameters(env.model)
        randomizer = SpatialRandomizer(env, seed=args.seed)
        manifests, states, ranges = [], [], []
        for _ in range(2 if deep else 1):
            # Deliberately corrupt the previous final pose. reset must start
            # from the author/adapter baseline rather than accumulate it.
            env.data.qpos[adapter.rootqa:adapter.rootqa + 2] += [3., -4.]
            for name, address in root_addresses(env.model).items():
                if not name.startswith('g1_'):
                    env.data.qpos[address:address + 2] += [2., -3.]
            manifest = randomizer.reset(adapter=adapter)
            assert manifest['enabled'] is True
            assert manifest.get('scene') == scene and manifest.get('task') == task
            json.dumps(manifest, allow_nan=False)
            manifests.append(manifest)
            states.append(env.data.qpos.copy())
            ranges.append(assert_candidate(env, adapter, nominal, task, manifest))
            assert fixed_parameters(env.model) == fixed, 'Changed physical/visual/camera model parameters'
            assert_transport_roundtrip(env)
        if deep:
            assert manifests[0]['episode_seed'] != manifests[1]['episode_seed']
            assert not np.array_equal(states[0], states[1]), 'Consecutive resets reused the same pose'
            replay = SpatialRandomizer(env, seed=args.seed)
            for expected in states:
                replay.reset(adapter=adapter)
                np.testing.assert_array_equal(env.data.qpos, expected)
            other = SpatialRandomizer(env, seed=args.seed + 1)
            other.reset(adapter=adapter)
            assert not np.array_equal(env.data.qpos, states[0]), 'Different master seeds reused identical state'
            SpatialRandomizer(env, seed=args.seed, enabled=False).reset(adapter=adapter)
            np.testing.assert_array_equal(env.data.qpos, nominal)
            rejection = test_rejection(env, adapter, SpatialRandomizer, args.seed)
        else:
            rejection = None
        assert hashlib.sha256(xml_path.read_bytes()).hexdigest() == source_hash
        return {'scene': scene, 'task': task, 'status': 'passed', 'seconds': time.monotonic() - started,
                'fine_objects_fixed': task in FINE_TASKS, 'cart_yaw_fixed': task in {'I08', 'I09', 'I10'},
                'ranges': ranges, 'fixed_parameter_fields': len(fixed),
                'attempt_counts': [manifest['attempt_count'] for manifest in manifests],
                'rejection_reasons': [[row.get('reason', 'unknown') for row in manifest['rejections']] for manifest in manifests],
                'qpos_roundtrip': True, 'reproducibility_checked': deep, 'rejection': rejection}


def test_rejection(env, adapter, SpatialRandomizer, seed):
    from g1_spatial_randomization import SpatialRandomizationError
    invalid = SpatialRandomizer(env, seed=seed)
    validate = invalid._validate_candidate
    actual_rejection = None

    def displace_off_support(nominal, candidate_groups):
        nonlocal actual_rejection
        if actual_rejection is None:
            group, delta = candidate_groups[0]
            # A real, finite MuJoCo candidate moved ten metres from its source
            # support must be rejected by the actual geometry validator.
            delta[0] += 10.
            for body in group['roots']:
                joint = invalid._free_joint(body)
                address = int(env.model.jnt_qposadr[joint])
                env.data.qpos[address] += 10.
            mujoco.mj_forward(env.model, env.data)
            accepted, details = validate(nominal, candidate_groups)
            assert not accepted, 'An object moved off its original support was accepted'
            actual_rejection = details
            return accepted, details
        return validate(nominal, candidate_groups)

    with patch.object(invalid, '_validate_candidate', side_effect=displace_off_support):
        invalid.reset(adapter=adapter)
    assert actual_rejection is not None
    randomizer = SpatialRandomizer(env, seed=seed)
    original = randomizer._validate_candidate
    calls = 0

    def reject_first_two(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls <= 2:
            return False, {'reason': 'test_forced_infeasible', 'details': 'controlled rejection-path check'}
        return original(*args, **kwargs)

    with patch.object(randomizer, '_validate_candidate', side_effect=reject_first_two):
        manifest = randomizer.reset(adapter=adapter)
    assert calls >= 3 and len(manifest['rejections']) >= 2
    failure = SpatialRandomizer(env, seed=seed)
    with patch.object(failure, '_validate_candidate', return_value=(False, {'reason': 'test_all_infeasible'})):
        try:
            failure.reset(adapter=adapter)
        except SpatialRandomizationError as exc:
            failed_manifest = exc.manifest
            json.dumps(failed_manifest, allow_nan=False)
            assert failed_manifest.get('rejections'), 'No failure evidence in exhausted manifest'
        else:
            raise AssertionError('Exhausted candidates silently accepted/fell back to nominal')
    return {'actual_off_support_rejection': actual_rejection, 'forced_rejections': 2,
            'retry_path_passed': True, 'exhaustion_raises': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    parser.add_argument('--sonic-root', type=Path, default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--full', action='store_true', help='Smoke all current tasks, rather than ten representative cases')
    parser.add_argument('--samples', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=20261031)
    args = parser.parse_args()
    assert args.samples >= 5000, 'Distribution checks require at least 5000 independent proposals'
    sys.path.insert(0, str(args.humanoidbench_root))
    from g1_spatial_randomization import SpatialRandomizer, sample_robot_delta
    from humanoidbench.tasks import catalog
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'actual_dds_gui_rtx_tested': False, 'physics_steps': 0,
              'mode': 'full' if args.full else 'quick', 'seed': args.seed, 'tasks': []}
    try:
        report['proposal_distribution'] = test_distribution(sample_robot_delta, args.seed, args.samples)
        cases = [(row['scenes'][0], row['id']) for row in catalog()] if args.full else QUICK_CASES
        if args.full:
            assert len(cases) == 43 and len({task for _, task in cases}) == 43
        for index, (scene, task) in enumerate(cases):
            print(f'[{index + 1}/{len(cases)}] {scene}/{task}', flush=True)
            report['tasks'].append(test_task(args, SpatialRandomizer, scene, task, deep=index == 0))
        report['status'] = 'passed'
    except BaseException as exc:
        report['status'] = 'failed'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        (args.output_dir / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({'status': report['status'], 'tasks': len(report['tasks']),
                      'report': str(args.output_dir / 'validation.json')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
