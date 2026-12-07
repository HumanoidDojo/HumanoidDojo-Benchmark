"""Check pre-force visibility filtering and honest masks on native contacts."""
from __future__ import annotations

import copy
import json
import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from check_g1_tactile_filter import fixture
from g1_tactile import PREFIX, SimTactile, tactile_frame


class VisibilityMask:
    def __init__(self, predicate):
        self.predicate = predicate
        self.calls = []

    def mask(self, data, points):
        self.calls.append(np.array(points, copy=True))
        return self.predicate(points)


class TactileVisibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.data, cls.cell, cls.hit, cls.normal = fixture()

    def snapshot(self):
        return {name: np.array(getattr(self.data, name), copy=True)
                for name in ('qpos', 'qvel', 'qacc', 'ctrl', 'efc_force')}

    def assertUnchanged(self, before):
        for name, expected in before.items():
            np.testing.assert_array_equal(expected, getattr(self.data, name))

    def count_forces(self, sampler):
        calls = []

        def force(model, data, index, wrench):
            calls.append(int(index))
            mujoco.mj_contactForce(model, data, index, wrench)

        proxy = SimpleNamespace(mj_contactForce=force, mjtDisableBit=mujoco.mjtDisableBit)
        sampler.mj = sampler.taxels.mj = proxy
        return calls

    def test_visible_contacts_match_legacy_packet(self):
        legacy = SimTactile(self.model, self.data).sample()
        visible = VisibilityMask(lambda points: np.ones(len(points), dtype=bool))
        sampler = SimTactile(self.model, self.data, contact_visibility=visible)
        before = self.snapshot()
        packet = sampler.sample()
        for key in ('force_world_N', 'normal_force_N', 'contact_count',
                    'taxel_normal_force_N', 'taxel_valid'):
            np.testing.assert_array_equal(packet[key], legacy[key])
        self.assertEqual(packet['link_valid'], [1] * 16)
        self.assertNotIn('link_valid', legacy)
        self.assertEqual(len(visible.calls), 2)
        self.assertUnchanged(before)

    def test_hidden_contacts_do_not_query_force_and_are_unknown(self):
        invisible = VisibilityMask(lambda points: np.zeros(len(points), dtype=bool))
        sampler = SimTactile(self.model, self.data, contact_visibility=invisible)
        calls = self.count_forces(sampler)
        before = self.snapshot()
        packet = sampler.sample()
        self.assertEqual(calls, [])
        self.assertEqual(len(invisible.calls), 2)
        selected = np.flatnonzero((self.data.contact.efc_address >= 0)
                                  & (sampler.slot_by_geom[self.data.contact.geom] >= 0).any(axis=1))
        slots = np.unique(sampler.slot_by_geom[self.data.contact.geom[selected]])
        affected = slots[slots >= 0]
        self.assertGreater(len(affected), 0)
        np.testing.assert_array_equal(np.asarray(packet['link_valid'])[affected], 0)
        unaffected = np.setdiff1d(np.arange(16), affected)
        np.testing.assert_array_equal(np.asarray(packet['link_valid'])[unaffected], 1)
        self.assertFalse(np.any(packet['normal_force_N']))
        self.assertFalse(np.any(packet['taxel_normal_force_N']))
        self.assertEqual(packet['taxel_valid'][self.cell['index']], 0)
        self.assertUnchanged(before)
        frame = tactile_frame([packet], packet['source_unix_s'], 'mujoco_contact')
        np.testing.assert_array_equal(frame[PREFIX+'sim_link_valid'], packet['link_valid'])
        self.assertEqual(frame[PREFIX+'sim_taxel_valid'][self.cell['index']], 0)

    def test_mixed_rigid_flex_visibility_queries_only_visible_indices(self):
        # The fixture has genuine rigid and flex contacts on the same hand.
        sampler = SimTactile(self.model, self.data)
        selected = np.flatnonzero((self.data.contact.efc_address >= 0)
                                  & (sampler.slot_by_geom[self.data.contact.geom] >= 0).any(axis=1))
        self.assertGreater(len(selected), 1)
        points = self.data.contact.pos[selected].copy()
        axis = int(np.argmax(np.ptp(points, axis=0)))
        threshold = float((points[:, axis].min() + points[:, axis].max()) / 2)
        visibility = VisibilityMask(lambda p: p[:, axis] <= threshold)
        sampler = SimTactile(self.model, self.data, contact_visibility=visibility)
        calls = self.count_forces(sampler)
        packet = sampler.sample()
        allowed = set(selected[points[:, axis] <= threshold].tolist())
        hidden = set(selected.tolist()) - allowed
        self.assertTrue(allowed and hidden)
        self.assertTrue(calls)
        self.assertTrue(set(calls).issubset(allowed))
        self.assertTrue(set(calls).isdisjoint(hidden))
        affected = sampler.slot_by_geom[self.data.contact.geom[list(hidden)]].ravel()
        affected = affected[affected >= 0]
        np.testing.assert_array_equal(np.asarray(packet['link_valid'])[affected], 0)

    def test_encoder_defaults_legacy_masks_and_zeroes_unknown_payload(self):
        packet = SimTactile(self.model, self.data).sample()
        legacy = tactile_frame([packet], packet['source_unix_s'], 'mujoco_contact')
        np.testing.assert_array_equal(legacy[PREFIX+'sim_link_valid'], np.ones(16))
        masked = copy.deepcopy(packet)
        masked['link_valid'] = [0] * 16
        frame = tactile_frame([masked], masked['source_unix_s'], 'mujoco_contact')
        for key in ('sim_force_world_N', 'sim_normal_force_N', 'sim_contact_count', 'sim_link_valid'):
            self.assertFalse(frame[PREFIX+key].any(), key)
        for invalid in ([1] * 15, [2] * 16, [float('nan')] * 16):
            malformed = {**packet, 'link_valid': invalid}
            with self.assertRaisesRegex(ValueError, 'link-valid'):
                tactile_frame([malformed], malformed['source_unix_s'], 'mujoco_contact')

    def test_malformed_visibility_shape_is_rejected(self):
        malformed = VisibilityMask(lambda points: np.ones((len(points), 1), dtype=bool))
        sampler = SimTactile(self.model, self.data, contact_visibility=malformed)
        with self.assertRaisesRegex(ValueError, 'one mask value'):
            sampler.sample()
        with self.assertRaisesRegex(ValueError, 'one mask value'):
            sampler.taxels.sample()


if __name__ == '__main__':
    unittest.main(verbosity=2)
