"""Focused I09 static-guard audit; no robot execution or live-process changes.

Compiles the previous and current task models, compares assets and task rules,
and exercises proximity masks plus the production render-state transport.
Performance and actual task execution are outside this audit's scope.
"""
import sys
sys.dont_write_bytecode = True

from contextlib import contextmanager
import copy
import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path('/home/wbc/projects/humanoidbench')
TOOLS = Path('/home/wbc/BenchMark/robocasa-tools')
BEFORE = ROOT / 'artifacts/i09_realtime_fix_20261124/before/g1_humanoidbench_regions.py'
OUT = ROOT / 'artifacts/i09_realtime_guards_20261124'
sys.path[:0] = [str(TOOLS), str(ROOT)]

from humanoidbench.env import SceneEnv
from g1_humanoidbench_tasks import spec
from g1_humanoidbench_camera_mounts import attach_camera_mounts
from g1_humanoidbench_bridge import encode_state, decode_state
from g1_scoring_runtime import resolve_scoring_timeout
import g1_humanoidbench_regions as regions

CORE = {'F05', 'F12', 'F13', 'F14', 'F15'}
PHYSICS_FIELDS = {'physics_profile', 'dynamic_collision'}


@contextmanager
def previous_regions():
    loader = importlib.util.spec_from_file_location('_i09_previous_regions', BEFORE)
    previous = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(previous)
    # Both implementations inspect the same immutable source assets. Reuse
    # their cache to avoid compiling the full source twice per scene.
    previous._source = regions._source
    sys.modules['g1_humanoidbench_regions'] = previous
    try:
        yield
    finally:
        sys.modules['g1_humanoidbench_regions'] = regions


def old_spec(scene, task):
    with previous_regions():
        return spec(scene, task)


def compile_task(row):
    env = SceneEnv('factory', robot=True, task='I09')
    env.task = copy.deepcopy(row)
    env.reset()
    attach_camera_mounts(env)
    return env


def descendants(model, name):
    result = {model.body(name).id}
    for body in range(1, model.nbody):
        if int(model.body_parentid[body]) in result:
            result.add(body)
    return result


def free_joint(model, name):
    body = model.body(name).id
    joint = int(model.body_jntadr[body])
    assert model.body_jntnum[body] and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE, name
    return joint


def compare_models(before, after, guards):
    old, new = before.model, after.model
    old_geoms = {old.geom(i).name: i for i in range(old.ngeom)}
    new_geoms = {new.geom(i).name: i for i in range(new.ngeom)}
    assert old_geoms.keys() == new_geoms.keys()
    # Preserve every visual and collision primitive, its geometry, friction,
    # solver settings and material. Only guard masks and joints may change.
    fields = ('geom_type', 'geom_size', 'geom_pos', 'geom_quat', 'geom_aabb',
              'geom_friction', 'geom_condim', 'geom_solref', 'geom_solimp',
              'geom_matid', 'geom_group', 'geom_dataid', 'geom_rgba')
    a = np.array([old_geoms[name] for name in sorted(old_geoms)])
    b = np.array([new_geoms[name] for name in sorted(old_geoms)])
    for field in fields:
        np.testing.assert_array_equal(getattr(old, field)[a], getattr(new, field)[b], err_msg=field)
    for name in CORE:
        free_joint(old, name)
        free_joint(new, name)
        for body in descendants(new, name):
            body_name = new.body(body).name
            old_body = old.body(body_name).id
            for field in ('body_mass', 'body_inertia', 'body_iquat', 'body_ipos',
                          'body_pos', 'body_quat', 'body_jntnum'):
                np.testing.assert_array_equal(getattr(old, field)[old_body],
                                              getattr(new, field)[body], err_msg=(name, field))
    for name in guards:
        assert name not in after.task['visual_only_bodies']
        for body in descendants(new, name):
            assert new.body_jntnum[body] == 0, new.body(body).name
    proximity = after.proximity_collision
    for ids, types, affinity in zip(proximity.ids,
                                    np.split(proximity.types, np.cumsum([len(x) for x in proximity.ids])[:-1]),
                                    np.split(proximity.affinity, np.cumsum([len(x) for x in proximity.ids])[:-1])):
        old_ids = [old_geoms[new.geom(int(i)).name] for i in ids]
        np.testing.assert_array_equal(old.geom_contype[old_ids], types)
        np.testing.assert_array_equal(old.geom_conaffinity[old_ids], affinity)
    return dict(nq_before=old.nq, nq_after=new.nq, nv_before=old.nv, nv_after=new.nv,
                retained_geom_count=new.ngeom, preserved_geom_fields=list(fields),
                core_free_joints_mass_inertia_and_geometry_unchanged=True,
                all_31_guards_fixed_with_collision_geometry_retained=True)


def exercise_masks(env):
    m, d, proximity = env.model, env.data, env.proximity_collision
    env.reset()
    target = 'F31_part_1_0'
    index = proximity.names.index(target)
    ids = proximity.ids[index]
    assert target not in proximity.active
    assert not m.geom_contype[ids].any() and not m.geom_conaffinity[ids].any()
    far = sorted(proximity.active)
    # Move one original dynamic part's collision center into a guard's
    # collision center. No physics step or external process is involved.
    probe_body = m.body('F13').id
    probe_geom = next(int(g) for g in proximity.probes if m.geom_bodyid[g] == probe_body)
    guard_geom = int(ids[0])
    center = lambda geom: d.geom_xpos[geom] + d.geom_xmat[geom].reshape(3, 3) @ m.geom_aabb[geom, :3]
    delta = center(guard_geom) - center(probe_geom)
    address = int(m.jnt_qposadr[free_joint(m, 'F13')])
    d.qpos[address:address+3] += delta
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    proximity.update()
    mujoco.mj_forward(m, d)
    assert target in proximity.active
    enabled = np.isin(proximity.geoms, ids)
    np.testing.assert_array_equal(m.geom_contype[ids], proximity.types[enabled])
    np.testing.assert_array_equal(m.geom_conaffinity[ids], proximity.affinity[enabled])
    contacts = [c for c in d.contact if
                (int(c.geom1) in set(map(int, ids)) and int(m.geom_bodyid[c.geom2]) == probe_body) or
                (int(c.geom2) in set(map(int, ids)) and int(m.geom_bodyid[c.geom1]) == probe_body)]
    assert contacts, 'Near guard must create real compiled contacts with F13'
    selected = sorted(proximity.active)
    packet = encode_state(env, 'i09-guard-audit', 'running', 1)
    proximity.set_active([])
    decode_state(packet, env)
    assert sorted(proximity.active) == selected
    # Verify the collision body aggregate masks as well as the geom masks.
    proximity.set_active(proximity.names)
    np.testing.assert_array_equal(m.geom_contype[proximity.geoms], proximity.types)
    np.testing.assert_array_equal(m.geom_conaffinity[proximity.geoms], proximity.affinity)
    np.testing.assert_array_equal(m.body_contype[proximity.bodies], proximity.body_types)
    np.testing.assert_array_equal(m.body_conaffinity[proximity.bodies], proximity.body_affinity)
    env.reset()
    assert target not in proximity.active
    assert not m.geom_contype[ids].any() and not m.geom_conaffinity[ids].any()
    return dict(target=target, far_active_guards=far, near_active_guards=selected,
                real_near_contact_count=len(contacts), far_masks_disabled=True,
                near_masks_restored=True, reset_restores_far_masks=True,
                production_encode_decode_restores_masks=True,
                all_guard_geom_and_body_masks_restore_exactly=True,
                selection_policy='5 dynamic core objects; imminent contacts override preferred count; 4 cm plus velocity lookahead')


def main():
    baseline = old_spec('factory', 'I09')
    current = spec('factory', 'I09')
    assert {k: v for k, v in baseline.items() if k not in PHYSICS_FIELDS} == {
        k: v for k, v in current.items() if k not in PHYSICS_FIELDS}
    assert set(current['dynamic_collision']['core']) == CORE
    guards = set(current['dynamic_collision']['guards'])
    assert len(guards) == 31 and 'F32_cart' in guards
    assert len([n for n in guards if n.startswith('F31_part_')]) == 30
    assert guards.isdisjoint(current['visual_only_bodies'])
    assert set(current['physics_profile']['active_props']) == CORE
    assert set(baseline['physics_profile']['active_props']) == CORE | guards
    expected_goal = [8.021904635995835, 1.2823500148103446]
    np.testing.assert_array_equal(current['goals']['push']['F05']['position_xy'], expected_goal)
    assert resolve_scoring_timeout('I09') == 300.
    print('I09 specs: 5 core + 31 static guards; task rules preserved', flush=True)
    before, after = compile_task(baseline), compile_task(current)
    try:
        report = compare_models(before, after, guards)
        m, d = after.model, after.data
        deck = m.geom('factory_c222').id
        top = float(m.geom_pos[deck, 2] + m.geom_size[deck, 2])
        assert abs(top - .58) < 3e-6
        axles = []
        for i in range(4):
            assert m.body(f'F05_wheel_{i}_swivel').jntnum == 0
            joint = m.joint(f'F05_wheel_{i}_joint').id
            old_joint = before.model.joint(f'F05_wheel_{i}_joint').id
            np.testing.assert_array_equal(m.jnt_axis[joint], before.model.jnt_axis[old_joint])
            # Fixed steering retains its current relationship to the handle.
            axis = d.xaxis[joint]
            handle_axis = d.xmat[m.body('F05').id].reshape(3, 3)[:, 1]
            assert abs(np.dot(axis, handle_axis)) > 1 - 1e-6
            axles.append(axis.tolist())
        report['task_invariants'] = dict(goal_xy=expected_goal, task_deadline_s=300.,
                                         upper_deck_local_m=top, free_rolling_axles_world=axles,
                                         fixed_steering_count=4, unchanged_nonphysics_task_fields=True)
        report['proximity'] = exercise_masks(after)
    finally:
        before.close()
        after.close()
    comparisons = []
    for scene, task in [('factory', 'I08'), ('factory', 'I10'), ('retail', 'R05')]:
        previous, active = old_spec(scene, task), spec(scene, task)
        assert previous == active, (scene, task, 'Unexpected task-spec difference')
        comparisons.append(dict(scene=scene, task=task, complete_spec_equal=True))
        print(f'{scene}/{task}: full spec unchanged', flush=True)
    report.update(all_passed=True, task='I09', core=sorted(CORE), guards=sorted(guards),
                  other_task_comparisons=comparisons,
                  scope=__doc__.strip(), previous_regions=str(BEFORE),
                  actual_robot_execution=False, live_process_modified=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(all_passed=True, nv_before=report['nv_before'], nv_after=report['nv_after'],
                          real_near_contact_count=report['proximity']['real_near_contact_count'],
                          report=str(OUT / 'validation.json'))), flush=True)


if __name__ == '__main__':
    main()
