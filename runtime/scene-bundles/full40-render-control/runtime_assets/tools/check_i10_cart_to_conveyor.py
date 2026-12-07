"""Focused I10 sequence checks with genuine MuJoCo contact fixtures.

These controlled fixtures move bodies between measurements to test the physical
observer's predicates and history. They are not robot demonstrations, successful
policy executions, or trajectory replay evidence. No running simulator is used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco
import numpy as np

sys.path.insert(0, '/home/wbc/projects/humanoidbench')
from check_g1_scoring_observer import sample, set_free, toy
from g1_scoring_observer import PHASE_COUNTS, SceneScoringObserver, task_rules


XML = '''<mujoco><option timestep=".002"/><worldbody>
  <geom type="plane" size="10 10 .1"/>
  <body name="pallet" pos="1 1 .3"><geom type="box" size=".3 .3 .3"/></body>
  <body name="F11" pos="1 1 .6998"><freejoint/>
    <geom type="box" size=".1 .1 .1" mass="1"/></body>
  <body name="F06" pos="2 1 -.0001"><freejoint/>
    <geom type="box" pos="0 0 .3" size=".5 .4 .3" mass="5"/>
    <geom name="hb_F06_upper_deck_contact" type="box" pos="0 0 .65" size=".5 .4 .05" mass="1"/>
    <geom type="box" pos=".4 0 .95" size=".02 .2 .02" mass=".1"/>
    <site name="cart_handle" pos=".4 0 .95"/></body>
  <body name="F03" pos="4 1 0"><geom name="factory_c151" type="box" pos="0 0 .75" size=".5 .4 .05"/></body>
  <body name="other_table" pos="6 1 0"><geom type="box" pos="0 0 .75" size=".5 .4 .05"/></body>
  <body name="g1_pelvis" pos="8 8 .8"/>
  <body name="g1_left_hand_palm_link" pos="8 8 1.2"><geom type="box" size=".02 .06 .04"/></body>
  <body name="g1_right_hand_palm_link" pos="8 8 1.5"><geom type="box" size=".02 .06 .04"/></body>
</worldbody></mujoco>'''


class Scenario:
    def __init__(self):
        catalog = {'movable': [
            {'id': 'F11', 'body': 'F11', 'asset': 'carton'},
            {'id': 'F06', 'body': 'F06', 'handle_site': 'cart_handle'}]}
        self.env = toy(XML, 'I10', ['F11', 'F06', 'F03'], catalog=catalog,
                       goals={'push': {'F06': {'position_xy': [3., 1.]}},
                              'placement': {'F06': {'local_min': [-.48, -.38, .7],
                                                   'local_max': [.48, .38, 1.3]},
                                            'F03': {'local_min': [-.48, -.38, .8],
                                                    'local_max': [.48, .38, 1.4],
                                                    'support_geoms': ['factory_c151']}}})
        self.env.size = [10., 10., 3.]
        self.env.task['constraints'] = ['bimanual_box_carry', 'no_box_handles']
        self.observer = SceneScoringObserver(self.env, dict(
            sample_hz=100., hold_s=.04, grasp_hold_s=.02)).start()
        self.time = 0.
        self.result = sample(self.observer, self.time)

    def hands(self, center=None, *, single=False, handle=False):
        for side, sign in (('left', -1), ('right', 1)):
            position = np.array([8., 8., 1.2 if side == 'left' else 1.5])
            if center is not None and not (single and side == 'right'):
                position = np.asarray(center, dtype=float) + [sign*(.0398 if handle else .1198), 0., 0.]
            self.env.model.body_pos[self.env.model.body('g1_' + side + '_hand_palm_link').id] = position
        mujoco.mj_forward(self.env.model, self.env.data)

    def box(self, position, *, held=False, single=False):
        set_free(self.env, 'F11', position)
        self.hands(position if held else None, single=single)

    def advance(self, count=8):
        for _ in range(count):
            self.time += .01
            self.result = sample(self.observer, self.time)
        return self.result

    def first_load(self):
        self.box([1., 1., .9], held=True)
        self.advance()
        assert self.result['phases']['I10-01']['complete'], self.result
        self.box([2., 1., .7997])
        self.advance()
        assert self.result['phases']['I10-02']['complete'], self.result
        assert not self.result['terminal'], 'Loaded cart alone is the obsolete final goal'

    def arrive(self):
        self.hands([2.4, 1., .9499], handle=True)
        self.advance()
        assert self.result['phases']['I10-03']['complete'], self.result
        self.hands()
        set_free(self.env, 'F06', [3., 1., -.0001])
        self.box([3., 1., .7997])
        self.advance()
        assert self.result['phases']['I10-04']['complete'], self.result
        assert not self.result['phases']['I10-05']['complete'], self.result


def quality_activation_checks():
    """Exercise production quality phase selection against the new sequence."""
    from g1_motion_quality_observer import MotionQualityObserver
    observer = MotionQualityObserver.__new__(MotionQualityObserver)
    observer.task_id = 'I10'
    observer.rules = task_rules('I10', ['F11', 'F06', 'F03'])
    observer.bindings = [dict(phase_id=f'I10-{i:02d}',
        maintain_contact=rule['kind'] != 'place',
        hand_requirement=rule.get('hand', 'any'), metric_applicability={})
        for i, rule in enumerate(observer.rules, 1)]
    observer.config = {'tasks': {'I10': {'parallel_object_phases': []}}}
    observer._phase_history = {p['phase_id']: dict(started=False, complete_latched=False,
        attempt=0, engaged=False) for p in observer.bindings}
    observer._anchors = {('F11', side): {} for side in ('left', 'right')}
    observer._initial_pelvis_up = np.array([0., 0., 1.])
    observer._last_sample = 0.
    observer.thresholds = dict(motion_speed_mps=.005, engagement_radius_m=.30,
        joint_progress_rps=.015, rotation_progress_rps=.02)
    observer.scoring_observer = SimpleNamespace(rules=observer.rules,
        _contact_snapshot={name: {'sides': {'left', 'right'}} for name in ('F11', 'F06', 'F03')})
    frame = dict(position=np.zeros(3), rotation=np.eye(3), linear_velocity=np.zeros(3))
    state = dict(robot=dict(hands={side: dict(frame) for side in ('left', 'right')},
        joint_velocities=np.zeros(43), pelvis_position=np.zeros(3), pelvis_rotation=np.eye(3)),
        objects={name: dict(position=np.array([i+1., 1., .8]), rotation=np.eye(3),
            linear_velocity=np.array([.1, 0., 0.]), angular_velocity=np.zeros(3),
            articulation={'joint_velocities': {}}) for i, name in enumerate(('F11', 'F06', 'F03'))})

    def rows(completed=(), current=()):
        observer.set_phase_context({'phases': {f'I10-{i:02d}': dict(available=True,
            complete=i in completed, evidence=dict(current=i in current,
                hold_seconds=0., required_hold_seconds=.15)) for i in range(1, 7)}})
        return observer._phases(state)

    first = rows()
    assert first[0]['active'] and not any(p['active'] for p in first[1:])
    loaded = rows((1, 2))
    assert loaded[2]['active'] and not loaded[4]['active']
    transport = rows((1, 2, 3))
    assert transport[3]['active'] and any(
        relation['object_id'] == 'F11' and relation['frame'] == 'F06'
        for relation in transport[3]['relations'])
    arrived = rows((1, 2, 3, 4))
    assert arrived[4]['active'] and arrived[4]['holding_expected']
    for phase in arrived[:4]:
        assert phase['completion_latched'] and not phase['active'] and not phase['monitor']
        assert not phase['maintain_contact'] and not phase['holding_expected']
        assert not phase['relations'] and not phase['relationship_frames']
        assert phase['quality_window']['closed']
        assert not phase['planned_release'], 'Historical release must not mask later real retries'
    final = rows(tuple(range(1, 7)), (6,))
    assert final[4]['planned_release'] and not final[4]['holding_expected']
    # Use the production object-level retry tracker on the exact descriptors.
    # Initial load -> planned cart release -> required unload is a free cycle;
    # a real grip loss/recovery during the second carry must still be charged.
    from g1_recoverable_deviations import RegraspOnlyTracker
    tracker = RegraspOnlyTracker('I10')
    observer._phase_history = {p['phase_id']: dict(started=False, complete_latched=False,
        attempt=0, engaged=False) for p in observer.bindings}
    now = 0.

    def stream(completed, current, *, support, sides=('left', 'right'), z=1., count=50):
        nonlocal now
        for _ in range(count):
            descriptors = rows(completed, current)
            facts = dict(available=True, arm_contact_sides=list(sides),
                arm_normal_force_n={side: 10. if side in sides else 0. for side in ('left', 'right')},
                externally_supported=support, root_motion_type='free', independent_free_root=True,
                external_support_force_z_n=10. if support else 0., weight_n=10.,
                minimum_contact_force_n=.1)
            tracker.begin_sample(now, .01)
            tracker.observe_sample(dict(phases=descriptors,
                objects={'F11': dict(position=[0., 0., z], grasp_support=facts)}))
            now += .01

    stream((1,), (1,), support=False)
    stream((1, 2), (2,), support=True, sides=(), z=.8)
    stream((1, 2, 3, 4), (), support=True, sides=(), z=.8)
    stream((1, 2, 3, 4), (), support=True, z=.8)
    stream((1, 2, 3, 4, 5), (5,), support=False)
    assert tracker.events == [], tracker.events
    stream((1, 2, 3, 4, 5), (), support=False, sides=())
    stream((1, 2, 3, 4, 5), (5,), support=False)
    assert [event['code'] for event in tracker.events] == ['regrasp'], tracker.events
    stream((1, 2, 3, 4, 5), (), support=True, sides=(), z=.8)
    stream((1, 2, 3, 4, 5), (5,), support=False)
    assert [event['code'] for event in tracker.events] == ['regrasp', 'repickup'], tracker.events
    return ['quality_sequence_waits_for_load_and_arrival',
            'quality_transport_retains_cart_load_only_through_arrival',
            'quality_unload_requires_bimanual_contact_until_conveyor_release',
            'quality_initial_load_windows_retire_all_hand_and_cart_relations_after_arrival',
            'required_second_pickup_has_no_retry_fee_but_real_unload_retries_still_count']


def checks():
    passed = []
    assert PHASE_COUNTS['I10'] == 6 and sum(PHASE_COUNTS.values()) == 141
    rules = task_rules('I10', ['F11', 'F06', 'F03'])
    assert [r['object'] for r in rules] == ['F11', 'F11', 'F06', 'F06', 'F11', 'F11']
    assert [r['destination'] for r in rules if r['kind'] == 'place'] == ['F06', 'F03']
    assert [i+1 for i, r in enumerate(rules) if r.get('retain')] == [6]

    case = Scenario()
    case.first_load()
    # An early second lift must not get unloading credit from the first pickup.
    case.box([2., 1., .98], held=True)
    case.advance()
    assert not case.result['phases']['I10-05']['complete']
    passed.append('unload_before_cart_arrival_rejected')
    case.box([2., 1., .7997])
    case.advance()
    case.arrive()
    passed.append('loaded_cart_arrival_latches_without_finishing_task')
    case.box([3., 1., .98], held=True, single=True)
    case.advance(3)
    assert not case.result['phases']['I10-05']['complete']
    passed.append('single_hand_unload_rejected')
    case.box([3., 1., .7997])
    case.advance()
    case.box([3., 1., .82], held=True)
    case.advance()
    assert not case.result['phases']['I10-05']['complete']
    passed.append('prior_pickup_height_does_not_replace_fresh_cart_clearance')
    case.box([3., 1., .98], held=True)
    case.advance()
    assert case.result['phases']['I10-05']['complete'], case.result
    passed.append('bimanual_fresh_lift_from_arrived_cart_accepted')
    case.box([4., 1., .9], held=True)
    case.advance()
    assert not case.result['terminal']
    passed.append('held_conveyor_box_rejected')
    case.box([6., 1., .8998])
    case.advance()
    assert not case.result['terminal']
    passed.append('wrong_support_surface_rejected')
    case.box([4., 1., .8998])
    case.advance(2)
    assert not case.result['phases']['I10-06']['complete']
    case.advance()
    assert case.result['terminal'] and all(p['complete'] for p in case.result['phases'].values()), case.result
    passed.append('conveyor_release_and_stability_complete_all_six_phases')
    case.box([4., 1., 1.2])
    case.advance()
    assert not case.result['terminal']
    passed.append('conveyor_support_loss_invalidates_final_goal')

    case = Scenario()
    case.first_load()
    case.arrive()
    # A different support invalidates the source witness before acquisition.
    case.box([6., 1., .8998])
    case.advance()
    case.box([6., 1., 1.1], held=True)
    case.advance()
    assert not case.result['phases']['I10-05']['complete']
    passed.append('pickup_from_other_surface_cannot_reuse_cart_support_witness')

    case = Scenario()
    case.first_load()
    case.arrive()
    assert ('F11', 'F06') in case.observer._source_cart_lifts
    # The intermediate support exists only at physics-capture cadence: the
    # next phase observation sees a held box, not its brief table contact.
    case.box([6., 1., .8998])
    case.time += .002
    case.env.data.time = case.time
    case.observer.capture_step()
    assert case.env.model.body('other_table').id in (
        case.observer._contact_snapshot['F11']['upward_load_bodies'])
    case.box([6., 1., 1.1], held=True)
    case.advance()
    assert not case.result['phases']['I10-05']['complete'], case.result
    assert ('F11', 'F06') not in case.observer._source_cart_lifts
    passed.append('capture_only_intermediate_support_clears_cart_pickup_witness')

    # The plan's final cargo check must describe the conveyor, never the cart.
    from unittest.mock import patch
    from humanoidbench.execution.plans import program
    spec = dict(objects=['F11', 'F06', 'F03'], instruction='I10 fixture',
                constraints=[], goals={'push': {'F06': {'position_xy': [3., 1.]}}})
    with patch('humanoidbench.execution.plans.spec', return_value=spec):
        steps = program('factory', 'I10')['steps']
    assert [(s['object'], s['destination']) for s in steps if s['kind'] == 'place'] == [('F11', 'F06'), ('F11', 'F03')]
    assert [(s['object'], s['destination']) for s in steps if s['kind'] == 'cargo'] == [('F11', 'F03')]
    assert len([s for s in steps if s['kind'] == 'grasp' and s['hand'] == 'both']) == 2
    passed.append('scripted_plan_loads_pushes_then_unloads_and_retains_only_conveyor')
    return passed + quality_activation_checks()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    report = dict(all_passed=True, checks=checks(),
                  scope='Controlled genuine MuJoCo contact fixtures and production observer/plans; no robot policy or trajectory execution.')
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + '\n')
    print(text)
