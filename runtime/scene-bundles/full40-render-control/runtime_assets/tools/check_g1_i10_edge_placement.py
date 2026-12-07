"""I10 receiving-surface regressions using isolated authored collision shapes.

CPU MuJoCo solves all contacts. Fixtures copy F11, the actual upper deck and
the 22 conveyor rollers from production geometry; they are endpoint tests,
not demonstrations or successful whole-task rollouts. Only phase-1 history
is explicitly supplied when exercising the phase-2 stable-deposit timer.
"""
import argparse
import copy
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from check_g1_scoring_observer import sample, set_free, toy
from g1_humanoidbench_factory_cart import BOXES
from g1_scoring_observer import SceneScoringObserver


SOURCE = Path('/home/wbc/projects/humanoidbench/scenes/factory/scene_g1.xml')
EVIDENCE = {}


def fixture(destination, case='edge', yaw=0.):
    source = ET.parse(SOURCE).getroot()
    root = ET.fromstring('<mujoco><option timestep=".002"/>'
        '<default><geom friction=".8 .015 .002" condim="6" solref=".008 1" solimp=".95 .99 .001"/></default>'
        '<worldbody><geom name="floor" type="plane" size="20 20 .1"/></worldbody></mujoco>')
    world = root.find('worldbody')
    carton = ET.SubElement(world, 'body', name='F11', pos='1 1 1')
    ET.SubElement(carton, 'freejoint', name='F11_free')
    carton.append(copy.deepcopy(source.find('.//body[@name="F11"]/inertial')))
    carton.append(copy.deepcopy(source.find('.//geom[@name="factory_c358"]')))
    cart = ET.SubElement(world, 'body', name='F06', pos='2 2 0',
                         quat=' '.join(map(str, [np.cos(yaw/2), 0., 0., np.sin(yaw/2)])))
    cart.append(copy.deepcopy(source.find('.//body[@name="F06"]/inertial')))
    cart.append(copy.deepcopy(source.find('.//geom[@name="factory_c246"]')))
    # Keep the real deck and one real side rim, independently testing whether
    # a rim can be confused with the receiving deck. The other cart hardware
    # is outside this isolated contact fixture.
    for name, pos, size, _ in BOXES:
        if name not in ('deck', 'rim_left'):
            continue
        ET.SubElement(cart, 'geom', name=f'hb_F06_upper_{name}_contact', type='box',
                      pos=' '.join(map(str, pos)), size=' '.join(map(str, size)))
    conveyor = ET.SubElement(world, 'body', name='F03', pos='6 2 0')
    conveyor.append(copy.deepcopy(source.find('.//body[@name="F03"]/inertial')))
    rollers = [f'factory_c{i}' for i in range(151, 173)]
    for name in rollers + ['factory_c105']:
        conveyor.append(copy.deepcopy(source.find(f'.//geom[@name="{name}"]')))
    ET.SubElement(world, 'body', name='g1_pelvis', pos='10 10 .8')
    hand = ET.SubElement(world, 'body', name='g1_right_hand_palm_link', pos='10 10 1')
    ET.SubElement(hand, 'geom', name='right_hand', type='box', size='.03 .03 .03')
    env = toy(ET.tostring(root, encoding='unicode'), 'I10', ['F11', 'F06', 'F03'],
        goals={'push': {'F06': {'position_xy': [3., 2.]}}, 'placement': {
            'F06': {'local_min': [-.45, -.27, .68], 'local_max': [.45, .27, 1.28]},
            'F03': {'local_min': [-1.54, -.44, .75], 'local_max': [1.542, .44, 1.35],
                    'support_geoms': rollers}}})
    env.scene, env.size = 'factory', [20., 20., 3.]
    observer = SceneScoringObserver(env).start()
    observer._completed['I10-01'] = True  # explicit prior history, never fabricated contact
    if destination == 'F06':
        local = np.array([.55, 0., .6799]) if case == 'edge' else np.array([0., 0., .6799])
        if case == 'rail': local = np.array([0., -.53, .6979])
        if case == 'lower_tier': local = np.array([0., 0., .2199])
        if case == 'floor': local = np.array([1., 0., -.0001])
        if case == 'outside_com': local = np.array([.65, 0., .6799])
    else:
        local = np.array([-1.40, 0., .7499]) if case == 'edge' else np.array([0., 0., .7499])
        if case == 'rail': local = np.array([0., -.60, .7299])
        if case == 'floor': local = np.array([0., 1., -.0001])
        if case == 'outside_com': local = np.array([-1.60, 0., .7499])
    if case == 'airborne': local[2] += .3
    if case == 'weak_load': local[2] += .0000999
    body = env.model.body(destination).id
    xyz = env.data.xpos[body] + env.data.xmat[body].reshape(3, 3) @ local
    set_free(env, 'F11', xyz)
    if case == 'held':
        # A side contact proves release is false without supplying support.
        env.model.body_pos[env.model.body('g1_right_hand_palm_link').id] = xyz + [.2298, 0., .13]
    if case in ('moving', 'spinning'):
        dof = env.model.jnt_dofadr[env.model.joint('F11_free').id]
        env.data.qvel[dof + (3 if case == 'spinning' else 0)] = .5
    if case == 'weak_load':
        env.data.xfrc_applied[env.model.body('F11').id, 2] = 9.7
    mujoco.mj_forward(env.model, env.data)
    return env, observer


def endpoint(destination, case='edge', *, duration=1.25, yaw=0.):
    env, observer = fixture(destination, case, yaw)
    result = None
    for at in np.arange(0., duration+.001, .05):
        result = sample(observer, float(at))
    pid = 'I10-02' if destination == 'F06' else 'I10-06'
    evidence = (result['phases'][pid]['evidence'] if destination == 'F06'
                else result['terminal_evidence'][pid])
    contacts = []
    for index, contact in enumerate(env.data.contact):
        force = np.zeros(6)
        mujoco.mj_contactForce(env.model, env.data, index, force)
        contacts.append(dict(geom1=env.model.geom(contact.geom1).name,
                             geom2=env.model.geom(contact.geom2).name,
                             normal_force_n=float(force[0])))
    EVIDENCE[f'{destination}/{case}/{duration}/{yaw}'] = dict(evidence=evidence,
        complete=result['phases'][pid]['complete'], terminal=result['terminal'], contacts=contacts)
    return result, evidence, contacts


class I10ReceivingSurfaceTests(unittest.TestCase):
    def test_actual_deck_accepts_overhang_and_retains_stability_hold(self):
        result, ev, _ = endpoint('F06')
        self.assertTrue(result['phases']['I10-02']['complete'], ev)
        self.assertTrue(ev['partial_overhang_allowed'])
        self.assertFalse(ev['authored_xy_inside'])
        self.assertGreater(ev['object_bounds'][1][0], 2.6)
        self.assertTrue(ev['com_inside_actual_surface'])
        self.assertEqual(ev['required_support_geoms'], ['hb_F06_upper_deck_contact'])
        self.assertGreaterEqual(ev['destination_support_force_n'], ev['required_destination_support_force_n'])
        self.assertGreaterEqual(ev['hold_seconds'], 1.)
        self.assertFalse(result['terminal'])

    def test_actual_rotated_deck_uses_surface_frame(self):
        result, ev, _ = endpoint('F06', yaw=.65)
        self.assertTrue(result['phases']['I10-02']['complete'], ev)
        self.assertTrue(ev['com_inside_actual_surface'])
        self.assertAlmostEqual(ev['com_in_surface_body_frame_m'][0], .55, delta=.001)

    def test_actual_conveyor_accepts_partial_edge_overhang(self):
        result, ev, _ = endpoint('F03')
        self.assertTrue(result['terminal'], ev)
        self.assertFalse(result['phases']['I10-06']['complete'])  # history remains missing
        self.assertFalse(ev['authored_xy_inside'])
        self.assertLess(ev['object_bounds'][0][0], 6.-1.54-.025)
        self.assertTrue(ev['com_inside_actual_surface'])
        self.assertTrue(ev['stable'])
        self.assertGreaterEqual(ev['hold_seconds'], 1.)
        self.assertEqual(len(ev['required_support_geoms']), 22)

    def test_center_deposits_continue_to_pass(self):
        for destination in ('F06', 'F03'):
            with self.subTest(destination=destination):
                result, ev, _ = endpoint(destination, 'center')
                self.assertTrue(result['phases']['I10-02']['complete'] if destination == 'F06'
                                else result['terminal'], ev)

    def test_rail_floor_wrong_tier_air_held_motion_and_short_hold_are_rejected(self):
        for destination in ('F06', 'F03'):
            cases = ['rail', 'floor', 'airborne', 'held', 'moving', 'spinning', 'outside_com', 'weak_load']
            if destination == 'F06': cases.append('lower_tier')
            for case in cases:
                with self.subTest(destination=destination, case=case):
                    result, ev, contacts = endpoint(destination, case)
                    self.assertFalse(result['phases']['I10-02']['complete'] if destination == 'F06'
                                     else result['terminal'], ev)
                    if case in ('rail', 'floor', 'lower_tier'):
                        self.assertFalse(ev['destination_support'], ev)
                        self.assertTrue(any(c['normal_force_n'] > .05 for c in contacts), contacts)
                    if case == 'held': self.assertFalse(ev['released'], ev)
                    if case in ('moving', 'spinning'): self.assertFalse(ev['stable'], ev)
                    if case == 'outside_com':
                        self.assertFalse(ev['com_inside_actual_surface'], ev)
                        self.assertTrue(ev['destination_support'], ev)
                    if case == 'weak_load':
                        self.assertFalse(ev['destination_support'], ev)
                        self.assertGreater(ev['destination_support_force_n'], .05)
                        self.assertLess(ev['destination_support_force_n'], ev['required_destination_support_force_n'])
            result, ev, _ = endpoint(destination, duration=.5)
            self.assertFalse(result['phases']['I10-02']['complete'] if destination == 'F06'
                             else result['terminal'], ev)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(I10ReceivingSurfaceTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(dict(passed=result.wasSuccessful(), tests=result.testsRun,
            source=str(SOURCE), cases=EVIDENCE), ensure_ascii=False, indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
