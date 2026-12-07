"""CPU-only physical scoring-observer checks; no DDS, UI or external writes.

Uses small genuine MuJoCo contacts for controlled positive/negative cases and
the actual task assets for scene coverage. --full checks every current task initial
states; default checks representative mechanisms in the four scene families.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import mujoco
import numpy as np

from g1_scoring_observer import SceneScoringObserver, PHASE_COUNTS, task_rules

HERE = Path(__file__).resolve().parent


def fingerprint(env):
    digest = hashlib.sha256()
    for name in ('qpos', 'qvel', 'ctrl', 'qacc_warmstart', 'xfrc_applied'):
        digest.update(np.asarray(getattr(env.data, name)).tobytes())
    digest.update(str(env.data.time).encode())
    for name in ('body_pos', 'body_quat', 'body_mass', 'body_inertia', 'geom_pos', 'geom_size',
                 'geom_rgba', 'geom_friction', 'geom_contype', 'jnt_range', 'dof_damping'):
        digest.update(np.asarray(getattr(env.model, name)).tobytes())
    if getattr(env, 'magnet', None):
        digest.update(np.asarray(env.magnet.previous).tobytes())
        digest.update(np.asarray(getattr(env.magnet, 'previous_drag', [])).tobytes())
    if getattr(env, 'whiteboard', None):
        digest.update(np.asarray(env.whiteboard.erased).tobytes())
    return digest.hexdigest()


def toy(xml, task, objects, *, catalog=None, goals=None):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return SimpleNamespace(model=model, data=data, task=dict(id=task, objects=objects, goals=goals or {}, constraints=[]),
                           catalog=catalog or {}, size=[4., 4., 3.])


def set_free(env, body, xyz, quat=(1, 0, 0, 0)):
    q = int(env.model.jnt_qposadr[env.model.body_jntadr[env.model.body(body).id]])
    env.data.qpos[q:q+7] = [*xyz, *quat]
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)


def sample(observer, at):
    observer.d.time = at
    observer.capture_step()
    before = fingerprint(observer.env)
    result = observer.observe()
    assert fingerprint(observer.env) == before, 'Observer changed physics/model state'
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def pan_placement_checks():
    """Stable small edge overhang is legal; unsupported or precarious pans are not."""
    from humanoidbench.execution.geometry import Geometry
    xml = '''<mujoco><worldbody>
      <body name="table" pos="0 0 .15"><geom type="box" size=".3 .3 .05"/></body>
      <body name="H_frying_pan" pos=".17 0 .1999"><freejoint/>
       <geom name="pan_bottom" type="cylinder" pos="0 0 .003" size=".125 .003" mass=".7"/>
       <geom name="handle" type="box" pos=".25 0 .04" size=".085 .0175 .0125" mass=".05"/></body>
      <body name="g1_pelvis" pos="2 2 .8"/>
      <body name="g1_right_hand_palm_link" pos="2 2 1"><geom type="box" size=".02 .02 .02"/></body>
    </worldbody></mujoco>'''
    e = toy(xml, 'H03', ['H_frying_pan', 'table'])
    ob = SceneScoringObserver(e, dict(sample_hz=100, hold_s=.02)).start()
    angle = np.deg2rad(26)
    quat = [np.cos(angle/2), 0, 0, np.sin(angle/2)]
    set_free(e, 'H_frying_pan', (.17, 0, .1999), quat)
    lo, hi = Geometry(e).geom_bounds(e.model.geom('pan_bottom').id)
    np.testing.assert_allclose((hi-lo)[:2], [.25, .25], atol=1e-12)
    for tick in range(5):
        result = sample(ob, tick*.01)
    assert result['terminal'], result
    ev = result['phases']['H03-03']['evidence']
    assert ev['object_bounds'][1][0] > ev['target_region'][1][0] + ev['placement_xy_tolerance_m']
    assert ev['placement_xy_basis'] == 'pan_bottom_footprint' and ev['destination_support']
    set_free(e, 'H_frying_pan', (.32, 0, .1999), quat)
    assert not sample(ob, .06)['terminal'], 'Pan base outside tabletop accepted'
    set_free(e, 'H_frying_pan', (.17, 0, .4), quat)
    result = sample(ob, .08)
    assert not result['terminal'] and not result['phases']['H03-03']['evidence']['destination_support']
    set_free(e, 'H_frying_pan', (.17, 0, .1999), quat)
    hand = e.model.body('g1_right_hand_palm_link').id
    e.model.body_pos[hand] = e.data.geom_xpos[e.model.geom('handle').id]
    mujoco.mj_forward(e.model, e.data)
    result = sample(ob, .10)
    assert not result['terminal'] and not result['phases']['H03-03']['evidence']['released']
    missing_base = xml.replace('type="cylinder" pos="0 0 .003" size=".125 .003"',
                               'type="box" pos="0 0 .003" size=".125 .125 .003"')
    missing_base = missing_base.replace('type="box" pos=".25 0 .04" size=".085 .0175 .0125"',
                                        'type="cylinder" pos=".25 0 .04" size=".018 .003"')
    e = toy(missing_base, 'H03', ['H_frying_pan', 'table'])
    ob = SceneScoringObserver(e).start()
    assert not ob._placement_footprints, 'Off-center handle cylinder mistaken for pan base'
    e = toy(xml, 'H03', ['H_frying_pan', 'table'])
    ob = SceneScoringObserver(e, dict(sample_hz=100, hold_s=.02)).start()
    # The actual tabletop ends at y=-.3: a 17 mm circular segment overhangs.
    set_free(e, 'H_frying_pan', (0, -.192, .1999))
    for tick in range(5):
        result = sample(ob, tick*.01)
    ev = result['phases']['H03-03']['evidence']
    assert result['terminal'] and .90 < ev['table_coverage_ratio'] < 1, ev
    assert ev['com_inside_actual_table'] and ev['destination_support']
    set_free(e, 'H_frying_pan', (0, -.24, .1999))
    result = sample(ob, .06)
    assert not result['terminal'] and result['phases']['H03-03']['evidence']['table_coverage_ratio'] < .9
    set_free(e, 'H_frying_pan', (.17, 0, .1999))
    e.model.body_ipos[e.model.body('H_frying_pan').id, 0] = .2
    mujoco.mj_forward(e.model, e.data)
    result = sample(ob, .08)
    assert not result['terminal'] and not result['phases']['H03-03']['evidence']['com_inside_actual_table']
    # A tilted pan handle can extend below the tabletop, without moving the
    # actual base-table contact below the support-height test.
    e = toy(xml, 'H03', ['H_frying_pan', 'table'])
    ob = SceneScoringObserver(e, dict(sample_hz=100, hold_s=.02)).start()
    tilt = np.deg2rad(21)
    set_free(e, 'H_frying_pan', (.17, 0, .1999+.125*np.sin(tilt)),
             [np.cos(tilt/2), 0, np.sin(tilt/2), 0])
    for tick in range(5):
        result = sample(ob, tick*.01)
    ev = result['phases']['H03-03']['evidence']
    assert result['terminal'] and ev['destination_support'], ev
    assert ev['support_bottom_z_m']-ev['object_bounds'][0][2] > .025, ev
    state = ob._state('H_frying_pan')
    for contact in state['contact']['support_contacts']:
        contact['force_on_object_world_n'][2] = .01
    ok, ev = ob._placement('H_frying_pan', 'table')
    assert not ok and not ev['destination_support'], 'Incidental table touch accepted as load bearing'
    # A capsule's spherical radius is rotation-invariant too.
    e = toy('<mujoco><worldbody><body name="cap"><freejoint/>'
            '<geom type="capsule" size=".125 .003" mass="1"/>'
            '</body></worldbody></mujoco>', 'H01', ['cap'])
    set_free(e, 'cap', (0, 0, 0), quat)
    lo, hi = Geometry(e).geom_bounds(0)
    np.testing.assert_allclose(hi-lo, [.25, .25, .256], atol=1e-12)
    return ['round_primitive_bounds_yaw_invariant', 'h03_pan_handle_overhang_on_supported_base',
            'h03_pan_base_outside_rejected', 'h03_pan_airborne_rejected', 'h03_pan_hand_contact_rejected',
            'h03_missing_base_does_not_select_handle_cylinder', 'h03_small_supported_edge_overhang',
            'h03_low_coverage_rejected', 'h03_com_outside_rejected',
            'h03_tilted_low_handle_uses_base_support_height', 'h03_tiny_table_load_rejected']


def marker_pickup_checks():
    """Real MuJoCo contact fixtures: a lifted marker ends O02 without a cup."""
    xml = '''<mujoco><worldbody>
      <body name="table" pos="0 0 .15"><geom type="box" size=".3 .3 .05"/></body>
      <body name="pen" pos="0 0 .2099"><freejoint/>
       <geom type="box" size=".08 .01 .01" mass=".05"/></body>
      <body name="g1_pelvis" pos="2 2 .8"/>
      <body name="g1_left_hand_palm_link" pos="0 -.019 .2699">
       <geom type="box" size=".06 .01 .02"/></body>
    </worldbody></mujoco>'''
    passed = []

    def setup():
        e = toy(xml, 'O02', ['pen'])
        ob = SceneScoringObserver(e).start()
        assert ob.thresholds['lift_m'] == .03 and ob.thresholds['hold_s'] == .5
        result = sample(ob, 0.)
        assert list(result['phases']) == ['O02-01'] and not result['terminal']
        return e, ob

    e, ob = setup()
    set_free(e, 'pen', (0, 0, .2699))
    for tick in range(1, 5):
        result = sample(ob, tick*.05)
    assert result['phases']['O02-01']['evidence']['current'] and not result['terminal']
    passed.append('o02_brief_contact_does_not_finish')
    for tick in range(5, 13):
        result = sample(ob, tick*.05)
    assert result['terminal'] and result['phases']['O02-01']['complete'], result
    assert result['phases']['O02-01']['evidence']['no_environment_support']
    passed.append('o02_single_phase_real_hand_contact_lift_hold_without_cup')
    set_free(e, 'pen', (.5, 0, .2699))
    result = sample(ob, .65)
    assert not result['terminal'] and not result['phases']['O02-01']['complete']
    passed.append('o02_lost_grip_clears_current_goal')

    for label, position, hand, raised_support in [
        ('no_hand', (0, 0, .4), (0, -.019, .2699), False),
        ('only_horizontal_move', (.6, 0, .2099), (.6, -.019, .2099), False),
        ('insufficient_lift', (0, 0, .2299), (0, -.019, .2299), False),
        ('environment_still_supports', (0, 0, .2699), (0, -.019, .2699), True),
    ]:
        e, ob = setup()
        e.model.body_pos[e.model.body('g1_left_hand_palm_link').id] = hand
        if raised_support:
            e.model.body_pos[e.model.body('table').id, 2] += .06
        set_free(e, 'pen', position)
        for tick in range(1, 14):
            result = sample(ob, tick*.05)
        assert not result['terminal'] and not result['phases']['O02-01']['complete'], (label, result)
        if raised_support:
            assert not result['phases']['O02-01']['evidence']['no_environment_support']
        passed.append('o02_reject_' + label)
    return passed


def controlled_checks():
    passed = []
    xml = '''<mujoco><option timestep=".002"/><worldbody>
      <geom name="floor" type="plane" size="3 3 .1"/>
      <body name="table" pos="0 0 .15"><geom type="box" size=".3 .3 .05"/></body>
      <body name="box" pos="0 0 .25"><freejoint/><geom type="box" size=".05 .05 .05" mass="1"/></body>
      <body name="g1_pelvis" pos="1 0 .8"/>
      <body name="g1_left_hand_palm_link" pos="-.059 0 .45"><geom type="box" size=".01 .04 .04"/></body>
      <body name="g1_right_hand_palm_link" pos=".059 0 .45"><geom type="box" size=".01 .04 .04"/></body>
    </worldbody></mujoco>'''
    e = toy(xml, 'H01', ['box', 'table'])
    ob = SceneScoringObserver(e, dict(sample_hz=100, hold_s=.05, grasp_hold_s=.02)).start()
    set_free(e, 'box', (0, 0, .45))
    for tick in range(8):
        result = sample(ob, tick*.01)
    assert result['terminal'] and all(p['complete'] for p in result['phases'].values())
    passed.append('real_bimanual_contacts_lift_hold')
    same = ob.observe()
    assert result == same
    passed.append('same_sample_exact_idempotence')
    set_free(e, 'box', (.5, 0, .45))
    result = sample(ob, .09)
    assert not result['terminal'] and result['phases']['H01-01']['complete']
    passed.append('retained_goal_rechecked_history_kept')
    e.data.qpos[0] = np.nan
    result = ob.observe()
    assert result.get('valid') is False and result['phases'] == {}
    assert not any(x['code'] == 'nonfinite_state' for x in result['fatal_events'])
    json.dumps(result, allow_nan=False)
    passed.append('nonfinite_system_invalid_json_safe_same_timestamp')
    e = toy(xml, 'H01', ['box', 'table'])
    ob = SceneScoringObserver(e, dict(sample_hz=100, hold_s=.02, grasp_hold_s=.01)).start()
    for name, x in [('g1_left_hand_palm_link', .341), ('g1_right_hand_palm_link', .459)]:
        e.model.body_pos[e.model.body(name).id] = [x, 0, .25]
    set_free(e, 'box', (.4, 0, .25))
    for tick in range(5):
        result = sample(ob, tick*.01)
    assert not result['terminal'] and not result['phases']['H01-02']['complete']
    passed.append('horizontal_displacement_does_not_replace_lift_clearance')
    e.data.warning[int(mujoco.mjtWarning.mjWARN_BADQPOS)].number += 1
    ob.capture_step()
    result = ob.observe()
    assert result.get('valid') is False and result['system_error']['code'] == 'numerical_warning'
    json.dumps(result, allow_nan=False)
    passed.append('solver_numerical_warning_invalid_even_after_finite_auto_reset')

    # Both target container and cargo are dynamic. The box receives DOWNWARD
    # force from cargo, while cargo receives UPWARD support from the box.
    xml = '''<mujoco><worldbody><geom type="plane" size="3 3 .1"/>
      <body name="box" pos="0 0 .15"><freejoint/><geom type="box" size=".15 .15 .05" mass="1"/></body>
      <body name="cargo" pos="0 0 .249"><freejoint/><geom type="box" size=".05 .05 .05" mass=".2"/></body>
      <body name="table" pos="1 1 .1"><geom type="box" size=".3 .3 .1"/></body>
      <body name="g1_pelvis" pos="2 2 .8"/>
    </worldbody></mujoco>'''
    e = toy(xml, 'H09', ['cargo', 'box', 'table'])
    ob = SceneScoringObserver(e).start()
    contacts = ob._contacts()
    assert e.model.body('box').id in contacts['cargo']['upward_load_bodies']
    assert e.model.body('cargo').id in contacts['box']['contact_bodies']
    assert e.model.body('cargo').id not in contacts['box']['upward_load_bodies']
    passed.append('contact_force_direction_cargo_does_not_support_container')

    xml = '''<mujoco><worldbody><geom type="plane" size="3 3 .1"/>
      <body name="table" pos="0 0 .18"><geom type="box" size=".3 .3 .05"/></body>
      <body name="other_table" pos="1 0 .18"><geom type="box" size=".3 .3 .05"/></body>
      <body name="soap" pos="0 0 .2499" quat=".70710678 0 .70710678 0"><freejoint/>
       <geom type="box" size=".02 .02 .07" mass=".2"/></body>
      <body name="g1_pelvis" pos="2 2 .8"/>
    </worldbody></mujoco>'''
    e = toy(xml, 'H04', ['soap'])
    ob = SceneScoringObserver(e, dict(sample_hz=100, hold_s=.02)).start()
    set_free(e, 'soap', (0, 0, .2999))
    for tick in range(5):
        result = sample(ob, tick*.01)
    assert result['terminal'] and not result['phases']['H04-01']['complete']
    passed.append('terminal_independent_missing_operation_history')
    set_free(e, 'soap', (1, 0, .2999))
    result = sample(ob, .06)
    assert not result['terminal']
    passed.append('upright_requires_bottom_contact_on_original_support')

    xml = '''<mujoco><worldbody><geom type="plane" size="3 3 .1"/>
      <body name="pot" pos="0 0 .2"><geom name="pot_bottom" type="box" size=".10 .10 .01"/>
       <geom name="pot_side" type="box" pos="-.11 0 .09" size=".01 .10 .1"/>
       <geom name="pot_side2" type="box" pos=".11 0 .09" size=".01 .10 .1"/>
       <geom name="pot_side3" type="box" pos="0 -.11 .09" size=".10 .01 .1"/>
       <geom name="pot_side4" type="box" pos="0 .11 .09" size=".10 .01 .1"/></body>
      <body name="pen" pos="0 0 .3599"><freejoint/><geom type="box" size=".01 .01 .15" mass=".05"/></body>
      <body name="g1_pelvis" pos="2 2 .8"/>
    </worldbody></mujoco>'''
    e = toy(xml, 'O02', ['pen'])
    ob = SceneScoringObserver(e, dict(sample_hz=100, hold_s=.02)).start()
    for tick in range(5):
        result = sample(ob, tick*.01)
    assert not result['terminal'] and not result['phases']['O02-01']['complete'], result
    passed.append('o02_pen_in_cup_is_not_pickup_success')

    # Fatal events remain latched even if physical state is later restored.
    e = toy(xml, 'O02', ['pen'])
    ob = SceneScoringObserver(e).start()
    set_free(e, 'pen', (0, 0, -.3))
    result = sample(ob, 0.)
    assert any(row['code'].startswith('target_lost:') for row in result['fatal_events'])
    set_free(e, 'pen', (0, 0, .36))
    result = sample(ob, .1)
    assert any(row['code'].startswith('target_lost:') for row in result['fatal_events'])
    passed.append('confirmed_out_of_scene_loss_latched')

    xml = '''<mujoco><worldbody><geom type="plane" size="4 4 .1"/>
      <body name="door" pos="0 0 0"><joint type="hinge"/><geom type="box" pos=".5 0 .9" size=".5 .03 .9"/>
       <site name="door_grasp" pos=".8 -.06 1"/></body>
      <body name="g1_pelvis" pos=".5 -.5 .8"><freejoint/><geom type="box" size=".1 .1 .3" mass="1"/>
       <body name="g1_left_hand_palm_link" pos="0 -.3 .1"><geom type="box" size=".08 .08 .08" mass=".1"/></body></body>
    </worldbody></mujoco>'''
    e = toy(xml, 'I06', ['door'])
    ob = SceneScoringObserver(e, dict(sample_hz=100, hold_s=.02)).start()
    set_free(e, 'g1_pelvis', (.5, .15, .8))
    result = sample(ob, 0.)
    assert not result['terminal'], 'Trailing hand has not crossed'
    set_free(e, 'g1_pelvis', (.5, 1.8, .8))
    for tick in range(1, 5):
        result = sample(ob, tick*.01)
    assert result['terminal'], result
    assert not result['phases']['I06-01']['complete']
    passed.append('whole_robot_crossing_and_no_extra_destination')

    xml = '''<mujoco><worldbody><geom type="plane" size="4 4 .1"/>
      <body name="door"><joint type="hinge"/><geom type="box" pos=".5 0 .9" size=".5 .03 .9"/>
       <site name="door_grasp" pos=".8 -.06 1"/></body>
      <body name="g1_pelvis" pos="2 2 .8"/>
      <body name="g1_left_hand_palm_link" pos="2 2 .8"><geom type="box" size=".04 .04 .04"/></body>
    </worldbody></mujoco>'''
    e = toy(xml, 'H07', ['door'])
    ob = SceneScoringObserver(e, dict(sample_hz=100, hold_s=.02, grasp_hold_s=.01)).start()
    e.data.qpos[0] = .8
    mujoco.mj_forward(e.model, e.data)
    e.model.body_pos[e.model.body('g1_left_hand_palm_link').id] = e.data.site_xpos[e.model.site('door_grasp').id]
    mujoco.mj_forward(e.model, e.data)
    for tick in range(5):
        result = sample(ob, tick*.01)
    assert result['terminal'] and result['phases']['H07-02']['complete']
    assert result['phases']['H07-02']['evidence']['hand_contact_observed']
    passed.append('h07_door_body_contact_needs_no_handle_or_preopening_contact')

    xml = '''<mujoco><worldbody><geom type="plane" size="4 4 .1"/>
      <body name="trash" pos="0 0 .2"><geom name="bottom" type="box" size=".16 .16 .01"/>
       <geom type="box" pos="-.17 0 .15" size=".01 .16 .15"/>
       <geom type="box" pos=".17 0 .15" size=".01 .16 .15"/>
       <geom type="box" pos="0 -.17 .15" size=".16 .01 .15"/>
       <geom type="box" pos="0 .17 .15" size=".16 .01 .15"/>
       <body name="lid" pos="0 0 .32"><joint type="hinge" axis="1 0 0"/><geom type="box" size=".17 .17 .01" mass=".1"/></body>
       <body name="pedal" pos="0 -.25 -.15"><joint type="hinge" axis="1 0 0"/><geom type="box" size=".08 .05 .01" mass=".1"/></body></body>
      <body name="bottle" pos="0 0 .2399"><freejoint/><geom type="box" size=".03 .03 .03" mass=".1"/></body>
      <body name="g1_pelvis" pos="2 2 .8"/>
    </worldbody></mujoco>'''
    e = toy(xml, 'H10', ['bottle', 'trash', 'lid', 'pedal'])
    ob = SceneScoringObserver(e, dict(sample_hz=100, hold_s=.02)).start()
    for tick in range(5):
        result = sample(ob, tick*.01)
    assert result['terminal'], result
    pedal_q = e.model.jnt_qposadr[e.model.body_jntadr[e.model.body('pedal').id]]
    e.data.qpos[pedal_q] = .1
    mujoco.mj_forward(e.model, e.data)
    result = sample(ob, .06)
    assert not result['terminal']
    assert result['terminal_evidence']['H10-04']['pedal_joint_reset_delta_rad'] > .04
    passed.append('pedal_itself_must_reset_independently_of_lid')


    xml = '''<mujoco><worldbody><geom type="plane" size="4 4 .1"/>
      <body name="basket" pos="2 1 .1"><geom type="box" size=".2 .2 .1"/></body>
      <body name="counter" pos="2 2 .1"><geom type="box" size=".2 .2 .1"/></body>
      <body name="box1" pos="-.05 0 .4"><freejoint/><geom type="box" size=".02 .02 .03" mass=".1"/></body>
      <body name="box2" pos=".05 0 .4"><freejoint/><geom type="box" size=".02 .02 .03" mass=".1"/></body>
      <body name="g1_pelvis" pos="2 2 .8"/>
      <body name="g1_left_hand_palm_link" pos="0 -.029 .4"><geom type="box" size=".1 .01 .04"/></body>
    </worldbody></mujoco>'''
    e = toy(xml, 'R10', ['basket', 'box1', 'box2', 'counter'])
    ob = SceneScoringObserver(e, dict(sample_hz=100, constraint_grace_s=.02)).start()
    for tick in range(5):
        result = sample(ob, tick*.01)
    assert not result['constraints_ok']
    assert any(e['code'] == 'constraint:one_item_at_a_time' for e in result['fatal_events'])
    passed.append('R10_simultaneous_two_item_transport_rejected')
    # The second item need not touch a hand: carrying two stacked items is also
    # a multiple-item transfer, unlike the explicitly permitted loaded basket.
    xml = xml.replace('size=".1 .01 .04"', 'size=".1 .01 .02"')
    e = toy(xml, 'R10', ['basket', 'box1', 'box2', 'counter'])
    set_free(e, 'box2', (-.05, 0, .4599))
    ob = SceneScoringObserver(e, dict(sample_hz=100, constraint_grace_s=.02)).start()
    for tick in range(5):
        result = sample(ob, tick*.01)
    assert not result['constraints_ok']
    passed.append('R10_stacked_two_item_transport_rejected')
    return passed + pan_placement_checks() + marker_pickup_checks()


def coverage_checks(root, full, selections=None):
    sys.path.insert(0, str(root))
    from humanoidbench.env import SceneEnv
    from humanoidbench.tasks import catalog
    from g1_humanoidbench_tasks import configure, spec
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    tasks = catalog()
    selected = set(selections or ['H03', 'H06', 'H10', 'O02', 'O03', 'O04', 'O07', 'O10', 'R10', 'I06', 'I07', 'I09', 'I10'])
    rows = []
    for task in tasks:
        scene, task_id = task['scenes'][0], task['id']
        bindings = spec(scene, task_id)
        rules = task_rules(task_id, bindings['objects'])
        assert len(rules) == PHASE_COUNTS[task_id]
        if not full and task_id not in selected:
            continue
        with SceneEnv(scene, robot=True, task=task_id) as env:
            configure(env)
            attach_camera_mounts(env)
            # Same robot initialization as the production path without DDS.
            from g1_humanoidbench_bridge import SonicAdapter
            sonic_root = Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')
            if sonic_root.is_dir():
                SonicAdapter(env, sonic_root).initialize()
            initial = fingerprint(env)
            observer = SceneScoringObserver(env).start()
            result = observer.observe()
            assert fingerprint(env) == initial
            assert len(result['phases']) == PHASE_COUNTS[task_id]
            json.dumps(result, allow_nan=False)
            assert not result['terminal'], 'Task initial state incorrectly satisfies complete final task'
            elapsed = []
            for tick in range(1, 5):
                env.data.time = tick*.05
                started = time.perf_counter()
                current = observer.observe()
                elapsed.append((time.perf_counter()-started)*1000)
                json.dumps(current, allow_nan=False)
            rows.append(dict(scene=scene, task_id=task_id, phases=len(result['phases']),
                             initial_terminal=result['terminal'], unavailable=result['unavailable'],
                             initial_fatal_events=result['fatal_events'], observe_ms=elapsed,
                             target_region_provenance=result['metrics'].get('target_region_provenance', {}),
                             read_only=True, json_safe=True))
            if task_id in ('O04', 'I07', 'I10'):
                neighbors = result['metrics']['constraint_evidence'].get('non_target_neighbors', [])
                assert neighbors and all(n['dynamic'] for n in neighbors), neighbors
                assert not [u for u in result['unavailable'] if u.get('required', True)], result['unavailable']
                rows[-1]['neighbor_bindings'] = neighbors
                # Counterfactual state on the real model: tilt a bound neighbor
                # in place, without dropping its root or running a controller.
                name = neighbors[0]['object']
                bid = env.model.body(name).id
                adr = env.model.jnt_qposadr[env.model.body_jntadr[bid]]
                original_quat = env.data.qpos[adr+3:adr+7].copy()
                rotated = np.zeros(4)
                mujoco.mju_mulQuat(rotated, original_quat, np.array([2**-.5, 2**-.5, 0., 0.]))
                env.data.qpos[adr+3:adr+7] = rotated
                env.data.qvel[:] = 0
                mujoco.mj_forward(env.model, env.data)
                for _ in range(12):
                    snap = sample(observer, float(env.data.time)+.05)
                expected_code = 'neighbour_toppled:' + name
                assert any(e['code'] == expected_code for e in snap['fatal_events']), snap['fatal_events']
                rows[-1]['same_height_topple_detected'] = next(e for e in snap['fatal_events'] if e['code'] == expected_code)
            if task_id in ('H06', 'I09'):
                capture_ms, observation_ms = [], []
                for _ in range(20):
                    env.data.time += .002
                    before = fingerprint(env)
                    started = time.perf_counter()
                    observer.capture_step()
                    capture_ms.append((time.perf_counter()-started)*1000)
                    assert fingerprint(env) == before
                for _ in range(12):
                    env.data.time += .05
                    observer.capture_step()
                    before = fingerprint(env)
                    started = time.perf_counter()
                    snap = observer.observe()
                    observation_ms.append((time.perf_counter()-started)*1000)
                    assert fingerprint(env) == before
                    json.dumps(snap, allow_nan=False)
                rows[-1]['stationary_state_microbenchmark'] = dict(
                    physics_steps_executed=0, capture_step_ms=capture_ms, observe_ms=observation_ms,
                    capture_p95_ms=float(np.quantile(capture_ms, .95)),
                    observe_p95_ms=float(np.quantile(observation_ms, .95)),
                    caveat='No physics stepping, DDS, policy, GUI or RTX; not a closed-loop throughput claim')
            print(task_id, 'PASS', round(max(elapsed), 3), 'ms', flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    p.add_argument('--full', action='store_true')
    p.add_argument('--controlled-only', action='store_true')
    p.add_argument('--tasks', nargs='+', help='Only these task IDs for the real-asset checks')
    p.add_argument('--output', type=Path, default=HERE/'scoring-validation/observer.json')
    args = p.parse_args()
    sys.path.insert(0, str(args.humanoidbench_root))
    report = dict(status='running', all_task_count=len(PHASE_COUNTS), all_phase_count=sum(PHASE_COUNTS.values()),
                  thresholds_status='candidate_unvalidated', gpu_dds_gui_started=False)
    try:
        report['controlled_checks'] = controlled_checks()
        report['tasks'] = [] if args.controlled_only else coverage_checks(args.humanoidbench_root, args.full, args.tasks)
        report['observer_sha256'] = hashlib.sha256((HERE/'g1_scoring_observer.py').read_bytes()).hexdigest()
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps(dict(status=report['status'], controlled_checks=len(report['controlled_checks']), output=str(args.output))))


if __name__ == '__main__':
    main()
