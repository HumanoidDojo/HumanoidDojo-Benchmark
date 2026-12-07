"""H10 deposit timing regression with real MuJoCo contacts and recorded inputs.

Prescribed states test scoring only. No policy, renderer, DDS or GUI is started;
the recorded input is read without rewriting its historical scoring result.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco
import numpy as np

from check_g1_scoring_observer import fingerprint, toy
from g1_scoring_observer import SceneScoringObserver, DEFAULT_THRESHOLDS, task_rules


XML = '''<mujoco><option timestep=".002"/><worldbody>
 <body name="trash" pos="1 1 .2"><geom type="box" size=".16 .16 .01"/>
  <geom type="box" pos="-.17 0 .15" size=".01 .16 .15"/>
  <geom type="box" pos=".17 0 .15" size=".01 .16 .15"/>
  <geom type="box" pos="0 -.17 .15" size=".16 .01 .15"/>
  <geom type="box" pos="0 .17 .15" size=".16 .01 .15"/>
  <body name="lid" pos="0 .16 .32"><joint type="hinge" axis="-1 0 0"/>
   <geom type="box" pos="0 -.16 0" size=".17 .16 .01" mass=".35"/></body>
  <body name="pedal" pos="0 -.25 -.15"><joint type="hinge" axis="1 0 0"/>
   <geom type="box" size=".08 .05 .01" mass=".1"/></body>
 </body>
 <body name="bottle" pos="1.5 1 .5"><freejoint/>
  <geom type="box" size=".02 .02 .04" mass=".1"/></body>
 <body name="g1_pelvis" pos="2 2 .8"/>
 <body name="g1_right_wrist_link" pos="3 3 .8"><geom type="box" size=".01 .02 .03"/></body>
 <body name="g1_left_foot" pos="3 3 .1"><geom type="box" size=".04 .04 .02"/></body>
</worldbody></mujoco>'''


class Fixture:
    def __init__(self):
        self.env = toy(XML, 'H10', ['bottle', 'trash', 'lid', 'pedal'])
        self.ob = SceneScoringObserver(self.env).start()
        self.time = 0.
        self.tick(xyz=(1.5, 1, .5))

    def tick(self, *, angle=0., foot=False, xyz=(1, 1, .2499), hand=False,
             spin=0., velocity=0.):
        m, d = self.env.model, self.env.data
        lid_joint = int(m.body_jntadr[m.body('lid').id])
        d.qpos[m.jnt_qposadr[lid_joint]] = angle
        bottle_joint = int(m.body_jntadr[m.body('bottle').id])
        q, v = int(m.jnt_qposadr[bottle_joint]), int(m.jnt_dofadr[bottle_joint])
        d.qpos[q:q+7] = [*xyz, 1, 0, 0, 0]
        d.qvel[:] = 0.
        d.qvel[v] = velocity
        d.qvel[v+5] = spin
        m.body_pos[m.body('g1_right_wrist_link').id] = (np.asarray(xyz)+[.029, 0, 0]
                                                       if hand else [3, 3, .8])
        m.body_pos[m.body('g1_left_foot').id] = [3, 3, .1]
        mujoco.mj_forward(m, d)
        if foot:
            m.body_pos[m.body('g1_left_foot').id] = d.xpos[m.body('pedal').id]+[0, 0, .027]
            mujoco.mj_forward(m, d)
        self.time += .05
        d.time = self.time
        before = fingerprint(self.env)
        self.ob.capture_step()
        result = self.ob.observe()
        assert fingerprint(self.env) == before, 'Observer mutated the physics'
        json.dumps(result, allow_nan=False)
        assert bool(self.ob._contact_snapshot['bottle']['hands']) == hand
        assert self.ob._contact_snapshot['pedal']['foot'] == foot
        return result

    def foot_open(self):
        for _ in range(23):
            self.tick(angle=.7, foot=True, xyz=(1.5, 1, .5))
        assert self.ob._foot_open_seen


def phase(result):
    return result['phases']['H10-03']


def contact_checks():
    passed = []
    f = Fixture()
    f.foot_open()
    r = f.tick(angle=.7, foot=True, spin=2.2)
    ev = phase(r)['evidence']
    assert ev['deposit_while_open_observed'] and ev['destination_support'] and ev['released'], ev
    assert not ev['current'] and not phase(r)['complete']
    witness = copy.deepcopy(ev['deposit_while_open_evidence'])
    for _ in range(25):
        r = f.tick(spin=.33)
    assert not phase(r)['complete'] and not r['terminal']
    assert phase(r)['evidence']['deposit_while_open_evidence'] == witness
    passed.append('open_deposit_witness_survives_lid_closing_while_bottle_still_spins')
    for _ in range(10):
        r = f.tick()
    assert not phase(r)['complete'], 'Half-second settling bypassed one-second hold'
    for _ in range(13):
        r = f.tick()
    assert phase(r)['complete'] and r['terminal'], r
    assert r['phases']['H10-04']['complete']
    passed.append('bottle_can_settle_and_hold_after_lid_closes_without_relaxing_hold')

    f = Fixture()
    f.foot_open()
    for _ in range(30):
        r = f.tick()
    assert not phase(r)['complete'] and not phase(r)['evidence']['deposit_while_open_observed']
    passed.append('closed_lid_deposit_with_old_foot_history_is_not_accepted')

    f = Fixture()
    for _ in range(25):
        r = f.tick(angle=.7)
    assert not phase(r)['complete'] and not phase(r)['evidence']['deposit_while_open_observed']
    passed.append('open_lid_without_foot_history_is_not_accepted')

    f = Fixture()
    f.foot_open()
    for _ in range(25):
        r = f.tick(angle=.7, hand=True)
    assert not phase(r)['evidence']['released']
    assert not phase(r)['evidence']['deposit_while_open_observed']
    passed.append('hand_supported_bottle_inside_is_not_a_released_deposit')

    f = Fixture()
    f.foot_open()
    r = f.tick(angle=.7, xyz=(1, 1, .35))
    assert phase(r)['evidence']['location_ok'] and not phase(r)['evidence']['destination_support']
    assert not phase(r)['evidence']['deposit_while_open_observed']
    passed.append('airborne_bottle_inside_has_no_bin_support_witness')

    for label, invalid in [('removed', dict(xyz=(1.5, 1, .5))),
                           ('lifted_into_hand', dict(xyz=(1, 1, .35), hand=True))]:
        f = Fixture()
        f.foot_open()
        assert phase(f.tick(angle=.7, spin=2.2))['evidence']['deposit_while_open_observed']
        assert not phase(f.tick(**invalid))['evidence']['deposit_while_open_observed']
        for _ in range(25):
            r = f.tick()
        assert not phase(r)['complete']
        passed.append(label+'_invalidates_witness_before_closed_lid_redeposit')

    f = Fixture()
    f.foot_open()
    f.tick(angle=.7, spin=2.2)
    r = f.tick(xyz=(1, 1, .35))
    assert phase(r)['evidence']['deposit_while_open_observed']
    passed.append('unsupported_bounce_inside_preserves_existing_witness')
    r = f.tick(hand=True)
    assert phase(r)['evidence']['destination_support'] and not phase(r)['evidence']['released']
    assert phase(r)['evidence']['deposit_while_open_observed']
    for _ in range(25):
        r = f.tick()
    assert phase(r)['complete']
    passed.append('incidental_hand_touch_on_supported_bottle_does_not_erase_witness')

    f.ob.start()
    r = f.tick()
    assert not phase(r)['evidence']['deposit_while_open_observed']
    passed.append('episode_reset_clears_deposit_witness')
    return passed


def replay_recorded(path):
    rows = json.loads(path.read_text())['observations']
    names = ['H_bottle', 'H_trash', 'H_trash_lid', 'H_trash_pedal']
    ob = SceneScoringObserver.__new__(SceneScoringObserver)
    ob.task_id = 'H10'
    ob.thresholds = dict(DEFAULT_THRESHOLDS)
    ob.initial = {names[0]: {}}
    ob._hidden_contact_objects = set()
    ob._seen = {names[0]: {}}
    ob._durations = {}
    ob.d = SimpleNamespace(time=0.)
    state = dict(contact=dict(sides=set(), hands=set(), handles=set(), waist=set(),
                              side_upward_load_n={'left': 0., 'right': 0.}),
                 lift=0., v=0., w=0., velocity_available=True)
    ob._held = lambda name, rule: (False, state)
    rule = task_rules('H10', names)[2]
    first_witness = first_current = first_complete = None
    previous = None
    old_current_count = 0
    for row in rows:
        ev = row['place_evidence']
        ob.d.time = row['sim_time']
        ob._foot_open_seen = ev.get('foot_pedal_open_observed', False)
        ob._joint = lambda name: row['lid_angle_rad']
        base_ok = (ev['location_ok'] and ev['released'] and ev['destination_support']
                   and ev['velocity_available'] and ev['relative_speed_mps'] <= ob.thresholds['linear_speed_mps']
                   and ev['relative_angular_speed_rps'] <= ob.thresholds['angular_speed_rps'])
        ob._placement = lambda *args: (base_ok, copy.deepcopy(ev))
        ok, evidence = ob._evaluate(rule)
        hold = ob._advance_phase_hold('H10-03', rule, ok, evidence,
                                     0. if previous is None else row['sim_time']-previous)
        previous = row['sim_time']
        old_current_count += bool(ev.get('current'))
        if evidence['deposit_while_open_observed'] and first_witness is None:
            first_witness = row['sim_time']
        if ok and first_current is None:
            first_current = row['sim_time']
        if ok and hold >= ob.thresholds['hold_s'] and first_complete is None:
            first_complete = row['sim_time']
    assert first_witness is not None and first_current is not None
    assert abs(first_witness-40.92) < .02 and abs(first_current-44.88) < .02
    assert first_complete is not None and abs(first_complete-45.84) < .02
    assert old_current_count == 0
    return dict(input_path=str(path.resolve()), samples=len(rows),
                first_open_deposit_witness_s=first_witness,
                first_stable_placement_after_lid_closed_s=first_current,
                first_placement_phase_complete_after_required_hold_s=first_complete,
                original_current_true_samples=old_current_count,
                recorded_episode_modified=False,
                scope='Recorded physical predicates through actual phase evaluator; not raw-state physics replay')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    p.add_argument('--recorded-input', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.humanoidbench_root))
    report = dict(status='passed', contact_checks=contact_checks(),
                  recorded_predicate_replay=replay_recorded(args.recorded_input) if args.recorded_input else None,
                  actual_robot_execution=False, physics_read_only=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
