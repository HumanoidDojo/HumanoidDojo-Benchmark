"""Synthetic I10 predicates only; these are not robot execution success tests."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from humanoidbench.execution.evaluator import Evaluator
from humanoidbench.execution.geometry import Geometry


class I10PalletPredicateTests(unittest.TestCase):
    def setUp(self):
        xml = '''<mujoco><option timestep=".002"/><worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body name="S21_1_15" pos="0 0 .13"><freejoint/>
            <geom name="factory_c357" type="box" size=".2 .15 .13" mass="2"/>
            <geom name="other_lower_geom" type="box" pos=".8 0 0"
                  size=".2 .15 .13" mass=".1"/>
          </body>
          <body name="PALLET_upper_S21_1_15" pos="2 0 .6"><freejoint/>
            <inertial pos=".06 0 0" mass="1" diaginertia=".02 .02 .02"/>
            <geom name="carton" type="box" size=".2 .15 .13"/>
          </body>
        </worldbody></mujoco>'''
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        task = dict(id='I10', objects=['PALLET_upper_S21_1_15', 'S21_1_15', 'F03'],
                    goals=dict(placement={'S21_1_15': dict(
                        local_min=[-.068, -.068, .26], local_max=[.092, .092, .60],
                        support_geoms=['factory_c357'])}))
        self.e = SimpleNamespace(model=self.m, data=self.d, task=task, catalog={})
        self.g = Geometry(self.e)
        self.ev = Evaluator(self.e, self.g)
        self.ev.register(['PALLET_upper_S21_1_15', 'S21_1_15'])
        self.stage = dict(kind='place', object='PALLET_upper_S21_1_15',
                          destination='S21_1_15', mode='surface')

    def qpos(self, name):
        body = self.m.body(name).id
        return self.m.jnt_qposadr[self.m.body_jntadr[body]]

    def put_on_slot(self, x=.012):
        q = self.qpos('PALLET_upper_S21_1_15')
        top = self.g.geom_bounds(self.m.geom('factory_c357').id)[1][2]
        self.d.qpos[q:q+3] = [x-.06, .012, top+.13-.0005]
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)

    def settle(self):
        for _ in range(250):
            mujoco.mj_step(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)

    def test_com_slot_accepts_overhanging_carton_with_real_designated_support(self):
        self.put_on_slot()
        self.settle()
        ok, evidence = self.ev.check(self.stage, {})
        self.assertTrue(ok, evidence)
        self.assertTrue(self.ev.check(dict(self.stage, kind='cargo'), {})[0])
        self.assertGreater(evidence['support_upward_force_n'],
                           evidence['required_support_force_n'])
        self.assertTrue(evidence['slot_xy_ok'])
        # The carton is larger than the authored COM tolerance window.
        lo, hi = self.g.bounds(self.stage['object'])
        self.assertGreater(hi[0]-lo[0], .16)

    def test_bbox_center_cannot_substitute_for_mass_center(self):
        self.put_on_slot(x=.11)
        ok, evidence = self.ev.position_ok(self.stage['object'], 'S21_1_15', 'surface')
        self.assertGreater(evidence['box_com_slot_local_m'][0], .092)
        self.assertLess(self.g.center(self.stage['object'])[0], .092)
        self.assertFalse(ok)

    def test_slot_stays_at_original_xy_when_lower_carton_moves(self):
        q = self.qpos('S21_1_15')
        self.d.qpos[q] += 1.
        mujoco.mj_forward(self.m, self.d)
        self.put_on_slot(x=1.012)
        ok, evidence = self.ev.position_ok(self.stage['object'], 'S21_1_15', 'surface')
        self.assertFalse(ok)
        self.assertFalse(evidence['slot_xy_ok'])

    def test_slot_stays_at_original_height_when_lower_carton_is_lifted(self):
        q = self.qpos('S21_1_15')
        self.d.qpos[q+2] += .10
        mujoco.mj_forward(self.m, self.d)
        self.put_on_slot()
        ok, evidence = self.ev.position_ok(self.stage['object'], 'S21_1_15', 'surface')
        self.assertFalse(ok)
        self.assertFalse(evidence['slot_height_ok'])

    def test_other_geom_on_same_lower_body_cannot_supply_designated_support(self):
        self.m.geom_pos[self.m.geom('factory_c357').id, 0] = .8
        self.m.geom_pos[self.m.geom('other_lower_geom').id, 0] = 0.
        self.m.geom_sameframe[self.m.geom('factory_c357').id] = 0
        mujoco.mj_forward(self.m, self.d)
        self.put_on_slot()
        self.settle()
        ok, evidence = self.ev.check(self.stage, {})
        self.assertTrue(evidence['location_ok'], evidence)
        self.assertIn('S21_1_15', evidence['other_contact_bodies'])
        self.assertFalse(evidence['destination_support'])
        self.assertFalse(ok)

    def test_force_below_ten_percent_weight_cannot_pass(self):
        self.put_on_slot()
        self.settle()
        real_contact_force = mujoco.mj_contactForce
        def weak_contact_force(m, d, index, out):
            real_contact_force(m, d, index, out)
            out[:] *= .01
        with patch('mujoco.mj_contactForce', side_effect=weak_contact_force):
            ok, evidence = self.ev.check(self.stage, {})
        self.assertTrue(evidence['location_ok'])
        self.assertGreater(evidence['support_upward_force_n'], 0.)
        self.assertLess(evidence['support_upward_force_n'], evidence['required_support_force_n'])
        self.assertFalse(evidence['destination_support'])
        self.assertFalse(ok)

    def test_hovering_near_slot_without_contact_cannot_pass(self):
        self.put_on_slot()
        self.d.qpos[self.qpos(self.stage['object'])+2] += .035
        mujoco.mj_forward(self.m, self.d)
        ok, evidence = self.ev.check(self.stage, {})
        self.assertTrue(evidence['location_ok'])
        self.assertFalse(evidence['destination_support'])
        self.assertFalse(ok)

    def test_release_and_existing_speed_gates_still_apply(self):
        self.put_on_slot()
        self.settle()
        with patch.object(self.ev, 'contacts', return_value=({'left'}, {'S21_1_15'}, set())):
            ok, evidence = self.ev.check(self.stage, {})
        self.assertFalse(evidence['released'])
        self.assertFalse(ok)
        with patch.object(self.ev, 'speed', return_value=(.081, 0.)):
            self.assertFalse(self.ev.check(self.stage, {})[0])
        with patch.object(self.ev, 'speed', return_value=(0., .251)):
            self.assertFalse(self.ev.check(self.stage, {})[0])


if __name__ == '__main__':
    unittest.main()
