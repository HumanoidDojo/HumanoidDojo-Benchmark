"""Genuine MuJoCo contact regressions for the R07 freezer opening rule.

Only CPU contact/geometry observations are exercised. These controlled fixtures
are not robot rollouts and do not start DDS, a viewer or an active collector.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from check_g1_scoring_observer import sample, set_free, toy
from g1_scoring_observer import SceneScoringObserver


HERE = Path(__file__).resolve().parent
XML = '''<mujoco><option timestep=".002"/><worldbody>
 <body name="door"><joint name="door_hinge" type="hinge" axis="0 0 1"/>
  <geom name="door_panel" type="box" pos=".5 0 1" size=".5 .03 .5" mass="2"/>
  <geom name="door_handle" type="sphere" pos=".8 -.08 1" size=".035" mass=".1"/>
  <site name="door_grasp" pos=".8 -.08 1"/>
 </body>
 <body name="bottle" pos="0 1 .4"><freejoint/>
  <geom type="box" size=".03 .03 .06" mass=".2"/>
 </body>
 <body name="table" pos="0 2 .3"><geom type="box" size=".4 .4 .05"/></body>
 <body name="g1_pelvis" pos="2 2 .8"/>
 <body name="g1_left_hand_palm_link" pos="2 2 1">
  <geom type="sphere" size=".035"/>
 </body>
 <body name="g1_right_hand_palm_link" pos="2 2 1.5">
  <geom type="box" size=".02 .02 .04"/>
 </body>
</worldbody></mujoco>'''


def setup(task='R07'):
    objects = ['door'] if task == 'I06' else ['door', 'bottle', 'table']
    env = toy(XML, task, objects)
    observer = SceneScoringObserver(env, dict(sample_hz=100, hold_s=.02,
                                             grasp_hold_s=.02)).start()
    return env, observer


def pose_door(env, angle, contact=None):
    """Place a real hand collider at the handle or a distant door-panel point."""
    joint = env.model.joint('door_hinge').id
    env.data.qpos[env.model.jnt_qposadr[joint]] = angle
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    local = {'handle': [.8, -.135, 1.], 'panel': [.25, -.055, 1.]}.get(contact)
    hand = env.model.body('g1_left_hand_palm_link').id
    if local is None:
        env.model.body_pos[hand] = [2., 2., 1.]
    else:
        door = env.model.body('door').id
        rotation = env.data.xmat[door].reshape(3, 3)
        env.model.body_pos[hand] = env.data.xpos[door] + rotation @ local
    mujoco.mj_forward(env.model, env.data)


def lift_bottle(env):
    set_free(env, 'bottle', [0., 1., .6])
    hand = env.model.body('g1_right_hand_palm_link').id
    env.model.body_pos[hand] = [.049, 1., .6]
    mujoco.mj_forward(env.model, env.data)


def hold_samples(observer, start):
    for tick in range(5):
        result = sample(observer, start + tick*.01)
    return result


def run_checks():
    passed = []
    evidence = {}
    env, ob = setup()
    lift_bottle(env)
    before = hold_samples(ob, .01)
    assert not before['phases']['R07-02']['complete'], before
    passed.append('r07_acquire_waits_for_observed_opening')

    pose_door(env, .206, 'handle')
    result = hold_samples(ob, .07)
    ev = result['phases']['R07-01']['evidence']
    assert ev['handle_control_observed']['door'], ev
    assert np.isclose(ev['first_handle_contact_open_delta_rad']['door'], .206), ev
    assert not ev['handle_contact_preceded_opening']['door'], ev
    assert not result['phases']['R07-01']['complete'], result
    passed.append('r07_late_real_handle_contact_with_insufficient_opening_rejected')

    pose_door(env, .7)
    result = hold_samples(ob, .14)
    ev = result['phases']['R07-01']['evidence']
    assert result['phases']['R07-01']['complete'], result
    assert result['phases']['R07-02']['complete'], result
    assert ev['opening_policy'] == 'r07_handle_contact_and_opening_v1', ev
    assert ev['handle_precontact_required'] is False, ev
    assert not ev['handle_contact_preceded_opening']['door'], ev
    assert np.isclose(ev['first_handle_contact_open_delta_rad']['door'], .206), ev
    evidence['late_handle_then_open'] = ev
    passed += ['r07_late_real_handle_contact_then_sufficient_opening_accepted',
               'r07_late_handle_diagnostics_preserved',
               'r07_acquire_prerequisite_unblocked_after_opening']

    env, ob = setup()
    pose_door(env, .8)
    result = hold_samples(ob, .01)
    ev = result['phases']['R07-01']['evidence']
    assert not result['phases']['R07-01']['complete'], result
    assert not ev['handle_control_observed']['door'], ev
    passed.append('r07_open_angle_without_real_handle_contact_rejected')

    env, ob = setup()
    pose_door(env, .8, 'panel')
    result = hold_samples(ob, .01)
    ev = result['phases']['R07-01']['evidence']
    assert ob._seen['door']['hand_contact_seen'], ev
    assert not ev['handle_control_observed']['door'], ev
    assert not result['phases']['R07-01']['complete'], result
    evidence['panel_only_rejected'] = ev
    passed.append('r07_real_panel_contact_without_handle_contact_rejected')

    env, ob = setup()
    pose_door(env, 0., 'handle')
    sample(ob, .01)
    pose_door(env, .64)
    result = hold_samples(ob, .03)
    assert not result['phases']['R07-01']['complete'], result
    pose_door(env, .65)
    result = hold_samples(ob, .10)
    assert result['phases']['R07-01']['complete'], result
    passed += ['r07_real_handle_contact_below_open_threshold_rejected',
               'r07_real_handle_contact_at_open_threshold_accepted']

    env, ob = setup('I06')
    pose_door(env, .206, 'handle')
    sample(ob, .01)
    pose_door(env, .7)
    result = hold_samples(ob, .03)
    assert not result['phases']['I06-01']['complete'], result
    assert not result['phases']['I06-01']['evidence']['handle_contact_preceded_opening']['door'], result
    passed.append('other_door_task_still_rejects_late_handle_contact')

    env, ob = setup('I06')
    pose_door(env, .10, 'handle')
    sample(ob, .01)
    pose_door(env, .7)
    result = hold_samples(ob, .03)
    assert result['phases']['I06-01']['complete'], result
    passed.append('other_door_task_still_accepts_early_handle_contact')

    env, ob = setup('H08')
    pose_door(env, .8, 'panel')
    result = hold_samples(ob, .01)
    ev = result['phases']['H08-01']['evidence']
    assert result['phases']['H08-01']['complete'], result
    assert ev['opening_policy'] == 'h08_hand_contact_and_opening_v2', ev
    assert not ev['handle_control_observed']['door'], ev
    passed.append('h08_existing_panel_hand_contact_policy_preserved')
    return passed, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--humanoidbench-root', type=Path,
                        default=Path('/home/wbc/projects/humanoidbench'))
    parser.add_argument('--output', type=Path,
                        default=HERE/'r07-checkout-freeze-validation-20261119/handle.json')
    args = parser.parse_args()
    sys.path.insert(0, str(args.humanoidbench_root))
    report = dict(status='running', gpu_dds_gui_started=False,
                  validation_kind='genuine_mujoco_contacts_in_controlled_fixtures')
    try:
        report['checks'], report['evidence'] = run_checks()
        report['observer_sha256'] = hashlib.sha256((HERE/'g1_scoring_observer.py').read_bytes()).hexdigest()
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps(dict(status=report['status'], checks=len(report['checks']), output=str(args.output))))


if __name__ == '__main__':
    main()
