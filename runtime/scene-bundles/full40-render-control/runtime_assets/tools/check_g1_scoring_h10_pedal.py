"""CPU regression for H10 opening attribution using solved MuJoCo contacts.

Prescribed counterfactual positions/velocities test the observer, not robot task
execution. No controller, DDS, renderer, UI or recorded episode is modified.
"""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from g1_scoring_observer import SceneScoringObserver
from check_g1_scoring_observer import fingerprint, toy


XML = '''<mujoco><option gravity="0 0 0" timestep=".002"/><worldbody>
 <body name="trash" pos="0 0 .2"><geom type="box" size=".16 .16 .01"/>
  <body name="lid" pos="0 .16 .32">
   <joint type="hinge" axis="-1 0 0" range="0 90"/>
   <geom type="box" pos="0 -.16 0" size=".17 .16 .01" mass=".35"/>
  </body>
  <body name="pedal" pos="0 -.25 -.15"><joint type="hinge" axis="1 0 0"/>
   <geom type="box" size=".08 .05 .01" mass=".1"/>
  </body>
 </body>
 <body name="bottle" pos="1 1 .5"><freejoint/><geom type="box" size=".02 .02 .04" mass=".1"/></body>
 <body name="g1_pelvis" pos="2 2 .8"/>
 <body name="g1_left_wrist_link" pos="2 0 1"><freejoint/>
  <geom type="box" size=".02 .02 .02" mass="1"/>
 </body>
 <body name="g1_left_foot" pos="2 0 .1"><geom type="box" size=".04 .04 .02"/></body>
</worldbody></mujoco>'''


class Fixture:
    def __init__(self, reverse_geom_order=False):
        xml = XML
        if reverse_geom_order:
            root = ET.fromstring(xml)
            world = root.find('worldbody')
            hand = world.find("body[@name='g1_left_wrist_link']")
            world.remove(hand)
            world.insert(0, hand)
            xml = ET.tostring(root, encoding='unicode')
        self.env = toy(xml, 'H10', ['bottle', 'trash', 'lid', 'pedal'])
        self.ob = SceneScoringObserver(self.env).start()
        self.time = 0.
        self.tick(0.)

    def tick(self, angle, *, hand=None, speed=0., foot=False, step=.02):
        m, d = self.env.model, self.env.data
        lid = m.body('lid').id
        joint = int(m.body_jntadr[lid])
        d.qvel[:] = 0.
        d.qpos[m.jnt_qposadr[joint]] = angle
        hand_body = m.body('g1_left_wrist_link').id
        hand_q = int(m.jnt_qposadr[m.body_jntadr[hand_body]])
        hand_v = int(m.jnt_dofadr[m.body_jntadr[hand_body]])
        d.qpos[hand_q:hand_q+3] = [2, 0, 1]
        m.body_pos[m.body('g1_left_foot').id] = [2, 0, .1]
        mujoco.mj_forward(m, d)
        if hand is not None:
            # Below the front edge pushes upward; above pushes toward closure.
            local = np.array([0., -.15, -.027 if hand == 'below' else .027])
            point = d.xpos[lid] + d.xmat[lid].reshape(3, 3) @ local
            d.qpos[hand_q:hand_q+3] = point
            tangent = np.cross(d.xaxis[joint], point-d.xanchor[joint])
            d.qvel[hand_v:hand_v+3] = speed*tangent/np.linalg.norm(tangent)
        if foot:
            m.body_pos[m.body('g1_left_foot').id] = d.xpos[m.body('pedal').id]+[0, 0, .027]
        mujoco.mj_forward(m, d)
        self.time += step
        d.time = self.time
        before = fingerprint(self.env)
        self.ob.capture_step()
        result = self.ob.observe()
        assert fingerprint(self.env) == before, 'Scoring changed physics/model state'
        json.dumps(result, allow_nan=False)
        ev = self.ob.constraint_evidence['foot_pedal_opens_lid']
        assert bool(self.ob._contact_snapshot['lid']['hands']) == (hand is not None)
        assert self.ob._contact_snapshot['pedal']['foot'] == foot
        return ev

    def failed(self):
        return 'constraint:foot_pedal_opens_lid' in self.ob.events


def checks():
    passed = []
    f = Fixture()
    for angle in np.linspace(.1, .7, 40):
        f.tick(float(angle), foot=True)
    assert f.ob._foot_open_seen and not f.failed()
    for angle in np.linspace(.71, .36, 45):
        ev = f.tick(float(angle), hand='below', speed=.1)
        assert ev['hand_opening_torque_nm'] > .01, ev
    assert not f.failed(), f.ob.events
    passed.append('foot_open_then_withdrawing_wrist_during_closure_is_legal')

    f = Fixture()
    f.tick(.70, foot=True)
    for _ in range(30):
        f.tick(.70, hand='below', speed=.1)
    assert not f.failed()
    passed.append('already_open_static_lid_contact_is_legal')
    for angle in [.70, .72, .69, .71]*12:
        f.tick(angle, hand='below', speed=.1)
    assert not f.failed()
    passed.append('small_oscillations_do_not_accumulate_opening')

    f = Fixture()
    for angle in np.linspace(.4, .8, 40):
        f.tick(float(angle), hand='below', speed=0.)
    assert not f.failed()
    passed.append('stationary_hand_stop_or_passive_rebound_is_not_active_opening')

    f = Fixture()
    for angle in np.linspace(.1, .7, 40):
        ev = f.tick(float(angle), hand='above', speed=.01)
        assert ev['hand_opening_torque_nm'] < 0, ev
    assert not f.failed()
    passed.append('hand_moving_open_without_opening_force_is_not_attributed')

    f = Fixture()
    for angle in np.linspace(.05, .7, 50):
        f.tick(float(angle), hand='below', speed=.1)
    assert f.failed() and not f.ob._foot_open_seen, f.ob.events
    evidence = f.ob.events['constraint:foot_pedal_opens_lid']['evidence']
    assert evidence['hand_opening_delta_rad'] >= .08
    assert evidence['hand_driving_torque_nm'] >= .01
    assert evidence['hand_opening_speed_mps'] >= 1e-5
    passed.append('manual_open_without_pedal_is_rejected_with_causal_evidence')

    f = Fixture(reverse_geom_order=True)
    for angle in np.linspace(.05, .7, 50):
        f.tick(float(angle), hand='below', speed=.1)
    assert f.failed()
    passed.append('contact_geom_order_preserves_opening_force_sign')

    f = Fixture()
    for angle in np.linspace(.05, .7, 100):
        f.tick(float(angle), hand='below', speed=.004, step=.1)
    assert f.failed()
    passed.append('slow_deliberate_manual_open_is_rejected')

    f = Fixture()
    for base in np.arange(.13, .65, .04):
        for angle in np.linspace(base, base+.035, 6):
            f.tick(float(angle), hand='below', speed=.1)
        f.tick(float(base+.035))
    for _ in range(20):
        f.tick(.7)
    assert f.failed()
    passed.append('segmented_small_pushes_in_one_opening_stroke_are_rejected')

    f = Fixture()
    for angle in np.linspace(.13, .34, 20):
        f.tick(float(angle), hand='below', speed=.1)
    for _ in range(20):
        f.tick(.5)
    assert f.failed()
    assert f.ob.events['constraint:foot_pedal_opens_lid']['evidence']['last_hand_drive']
    passed.append('manual_flick_followed_by_inertia_retains_driving_evidence')

    f = Fixture()
    for angle in np.linspace(.1, .7, 40):
        f.tick(float(angle), foot=True)
    for angle in np.linspace(.7, .0, 20):
        f.tick(float(angle))
    for angle in np.linspace(.05, .7, 50):
        f.tick(float(angle), hand='below', speed=.1)
    assert f.ob._foot_open_seen and f.failed()
    passed.append('earlier_valid_foot_open_does_not_exempt_manual_reopen')

    f = Fixture()
    for angle in np.linspace(.1, .7, 40):
        f.tick(float(angle), foot=True)
    for angle in np.linspace(.7, .95, 20):
        f.tick(float(angle), hand='below', speed=.1)
    for _ in range(20):
        f.tick(.95)
    assert f.failed()
    passed.append('manually_lifting_further_after_foot_release_is_rejected')

    f = Fixture()
    for angle in np.linspace(.1, .5, 10):
        f.tick(float(angle), hand='below', speed=.5, step=.002)
    assert f.ob._h10_manual_open and not f.failed()
    for _ in range(20):
        f.tick(0., foot=True)
    assert f.failed()
    passed.append('quick_release_or_later_foot_press_cannot_erase_confirmed_hand_open')

    f.ob.start()
    f.tick(0.)
    assert not f.failed() and not f.ob._h10_manual_open and not f.ob._foot_open_seen
    passed.append('episode_reset_clears_opening_history')

    f = Fixture()
    # Exercise the former stale timer bug using a previously accumulated timer.
    f.ob._constraint_duration['foot_pedal_opens_lid'] = .24
    f.tick(.1, hand='below', speed=.1)
    assert f.ob._constraint_duration['foot_pedal_opens_lid'] == 0 and not f.failed()
    passed.append('inactive_below_open_threshold_resets_constraint_timer')
    assert not f.ob._foot_open_seen
    for _ in range(20):
        f.tick(0.)
    assert not f.ob.observe()['phases']['H10-04']['complete']
    passed.append('lid_closed_without_pedal_history_does_not_complete_release_phase')
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.humanoidbench_root))
    report = dict(status='passed', checks=checks(), physics_state_read_only=True,
                  actual_robot_execution=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
