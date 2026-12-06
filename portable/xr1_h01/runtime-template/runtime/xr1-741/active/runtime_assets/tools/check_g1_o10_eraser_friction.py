"""CPU regressions for O10's shell grip, preserving the board-facing felt.

Real authored eraser/board collision geometry is used in isolated contacts.
These controlled contacts verify material mixing; they do not execute O10.
Run with the HumanoidBench/teleop Python environment. Optionally set
O10_FRICTION_REFERENCE to a pre-change render archive for source hash checks.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), '/home/wbc/projects/humanoidbench']
from humanoidbench.env import ROOT, SceneEnv
from humanoidbench.tasks import catalog
from g1_humanoidbench_tasks import apply_model_overrides, configure, spec

SHELL, FELT = 'office_c197', 'office_c198'
SOURCE = ROOT/'scenes/office/scene.xml'
SONIC = Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')
OLD_FRICTION = [1.1, .015, .002]
NEW_FRICTION = [2.2, .03, .004]


def without_shell_override(task):
    task = copy.deepcopy(task)
    task.get('collision_geom_overrides', {}).pop(SHELL, None)
    return task


def fixture(*, updated, face):
    """Place authentic collision shapes at one controlled initial contact."""
    source = ET.parse(SOURCE).getroot()
    root = ET.fromstring('<mujoco><option gravity="0 0 0"/><asset/><worldbody/></mujoco>')
    root.insert(0, copy.deepcopy(source.find('default')))
    eraser = copy.deepcopy(source.find('.//body[@name="O14"]'))
    eraser.set('pos', '0 0 0')
    eraser.set('quat', '1 0 0 0')
    for item in list(eraser):
        if item.tag == 'geom' and item.get('group') != '2':
            eraser.remove(item)
    root.find('worldbody').append(eraser)
    if face == 'board':
        # The authored panel's front is y=-.043. The felt bottom penetrates
        # it by 1 mm; the shell starts 5.5 mm behind the felt bottom.
        eraser.set('pos', '0 -.042 .5')
        eraser.set('quat', '.7071067811865476 .7071067811865476 0 0')
        board = ET.SubElement(root.find('worldbody'), 'body', name='O05')
        panel = source.find('.//geom[@name="office_c175"]')
        board.append(copy.deepcopy(panel))
        counterpart = 'office_c175'
    else:
        points = {'side': '0 -.0315 .025', 'top': '0 0 .0445',
                  'felt': '0 0 -.004'}
        probe = ET.SubElement(root.find('worldbody'), 'body', name='finger',
                              mocap='true', pos=points[face])
        # Same material and contact priority as a SONIC-initialized G1 hand.
        ET.SubElement(probe, 'geom', name='finger_geom', type='sphere',
                      size='.005', priority='2', friction='.8 .015 .002',
                      solref='.004 1')
        counterpart = 'finger_geom'
    # This isolated model has no room background, so retain only the surface
    # override. FullModelTests covers the unabridged runtime task separately.
    task = {'collision_geom_overrides': copy.deepcopy(
        spec('office', 'O10')['collision_geom_overrides'])}
    apply_model_overrides(root, task if updated else without_shell_override(task))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    probe_id = model.geom(counterpart).id
    contacts = [c for c in data.contact if probe_id in c.geom]
    return model, data, contacts


class EraserContactTests(unittest.TestCase):
    def test_shell_side_and_top_have_more_grip_with_same_solver(self):
        for face in ('side', 'top'):
            with self.subTest(face=face):
                old_m, old_d, old = fixture(updated=False, face=face)
                new_m, new_d, new = fixture(updated=True, face=face)
                self.assertTrue(old)
                self.assertEqual(len(old), len(new))
                for before, after in zip(old, new):
                    self.assertIn(new_m.geom(SHELL).id, after.geom)
                    self.assertNotIn(new_m.geom(FELT).id, after.geom)
                    np.testing.assert_allclose(before.friction, [.8, .8, .015, .002, .002])
                    np.testing.assert_allclose(after.friction, [2.2, 2.2, .03, .004, .004])
                    np.testing.assert_array_equal(after.solref, before.solref)
                    np.testing.assert_array_equal(after.solimp, before.solimp)
                    np.testing.assert_array_equal(after.pos, before.pos)
                    np.testing.assert_array_equal(after.frame, before.frame)
                    self.assertEqual(after.dim, before.dim)
                    self.assertEqual(after.dist, before.dist)
                np.testing.assert_allclose(new[0].solref, [.004, 1.])

    def test_felt_hand_and_real_board_contacts_are_unchanged(self):
        for face in ('felt', 'board'):
            with self.subTest(face=face):
                old_m, old_d, old = fixture(updated=False, face=face)
                new_m, new_d, new = fixture(updated=True, face=face)
                self.assertTrue(old)
                self.assertEqual(len(old), len(new))
                for before, after in zip(old, new):
                    self.assertIn(new_m.geom(FELT).id, after.geom)
                    self.assertNotIn(new_m.geom(SHELL).id, after.geom)
                    for field in ('friction', 'solref', 'solimp', 'pos', 'frame'):
                        np.testing.assert_array_equal(getattr(after, field), getattr(before, field))
                    self.assertEqual(after.dim, before.dim)
                    self.assertEqual(after.dist, before.dist)
                expected = OLD_FRICTION if face == 'board' else [.8, .015, .002]
                np.testing.assert_allclose(new[0].friction,
                    [expected[0], expected[0], expected[1], expected[2], expected[2]])

    def test_authored_surfaces_and_inertia_are_not_rewritten(self):
        root = ET.parse(SOURCE).getroot()
        for geom_name in (SHELL, FELT):
            geom = root.find(f'.//geom[@name="{geom_name}"]')
            np.testing.assert_allclose(np.fromstring(geom.get('friction'), sep=' '), OLD_FRICTION)
            self.assertNotIn('priority', geom.attrib)
            self.assertNotIn('solmix', geom.attrib)
        before = copy.deepcopy(root)
        task = spec('office', 'O10')
        apply_model_overrides(before, without_shell_override(task))
        apply_model_overrides(root, task)
        changed = []
        for old, new in zip(before.iter(), root.iter()):
            if old.attrib != new.attrib:
                changed.append(new.get('name'))
                self.assertEqual(new.get('name'), SHELL)
                self.assertEqual(set(new.attrib)-set(old.attrib), {'priority', 'solmix'})
                for key in set(old.attrib)-{'friction'}:
                    self.assertEqual(new.get(key), old.get(key))
        self.assertEqual(changed, [SHELL])
        self.assertEqual(len(list(before.iter())), len(list(root.iter())))

    def test_other_tasks_do_not_receive_the_shell_override(self):
        checked = 0
        for row in catalog():
            for scene in row['scenes']:
                if (scene, row['id']) == ('office', 'O10'):
                    continue
                with self.subTest(scene=scene, task=row['id']):
                    task = spec(scene, row['id'])
                    self.assertNotIn(SHELL, task.get('collision_geom_overrides', {}))
                    checked += 1
        self.assertGreaterEqual(checked, 43)
        self.assertEqual(spec('office', 'O03').get('collision_geom_overrides', {}), {})

    def test_optional_archived_source_hashes(self):
        archive = os.environ.get('O10_FRICTION_REFERENCE')
        if not archive:
            self.skipTest('Set O10_FRICTION_REFERENCE to verify a pre-change archive')
        archive = Path(archive)
        mapping = json.loads((archive/'path_map.json').read_text())
        self.assertEqual(mapping['kind'], 'g1-render-path-map')
        paths = [SOURCE, ROOT/'scenes/office/scene_g1.xml',
                 ROOT/'scenes/office/task40_authoring.json', ROOT/'source/office.blend']
        checked = 0
        for path in paths:
            if not path.exists():
                continue
            saved = archive/'payload/rootfs'/path.relative_to('/')
            self.assertTrue(saved.is_file(), f'Missing archived source {path}')
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(),
                             hashlib.sha256(saved.read_bytes()).digest(), str(path))
            checked += 1
        self.assertGreaterEqual(checked, 3)


class FullModelTests(unittest.TestCase):
    def test_actual_runtime_materials_model_invariants_reset_and_cache(self):
        from g1_humanoidbench_camera_mounts import attach_camera_mounts
        from g1_humanoidbench_bridge import SonicAdapter
        with SceneEnv('office', robot=True, task='O10') as env:
            configure(env)
            self.assertEqual(env.task['local_override_status']['status'], 'applied')
            updated_task = copy.deepcopy(env.task)
            attach_camera_mounts(env)
            SonicAdapter(env, SONIC).initialize()
            updated = env.model
            shell = updated.geom(SHELL).id
            felt = updated.geom(FELT).id
            np.testing.assert_allclose(updated.geom_friction[shell], NEW_FRICTION)
            self.assertEqual(updated.geom_priority[shell], 2)
            self.assertEqual(updated.geom_solmix[shell], 0)
            np.testing.assert_allclose(updated.geom_friction[felt], OLD_FRICTION)
            self.assertEqual(updated.geom_priority[felt], 0)
            self.assertEqual(updated.geom_solmix[felt], 1)
            hand_ids = [g for g in range(updated.ngeom)
                        if '_hand_' in updated.body(int(updated.geom_bodyid[g])).name
                        and updated.geom_contype[g]]
            self.assertTrue(hand_ids)
            np.testing.assert_array_equal(updated.geom_priority[hand_ids], 2)
            np.testing.assert_allclose(updated.geom_friction[hand_ids],
                                       np.tile([.8, .015, .002], (len(hand_ids), 1)))
            attach_camera_mounts(env)
            self.assertIs(env.model, updated, 'An unchanged task must reuse the model')
            env.task = without_shell_override(env.task)
            attach_camera_mounts(env)
            self.assertIsNot(env.model, updated, 'Changing material override must rebuild')
            SonicAdapter(env, SONIC).initialize()
            baseline = env.model
            self.assertEqual(baseline.ngeom, updated.ngeom)
            self.assertEqual(baseline.nbody, updated.nbody)
            # Complete geometry, visual assets, inertia and all pre-existing
            # contact solver parameters remain identical after compilation.
            for field in ('geom_type', 'geom_bodyid', 'geom_pos', 'geom_quat',
                          'geom_size', 'geom_rbound', 'geom_aabb', 'geom_rgba',
                          'geom_matid', 'geom_dataid', 'geom_group',
                          'geom_contype', 'geom_conaffinity', 'geom_condim',
                          'geom_solref', 'geom_solimp', 'geom_margin', 'geom_gap',
                          'body_mass', 'body_inertia', 'body_ipos', 'body_iquat',
                          'body_pos', 'body_quat', 'mesh_vert', 'mesh_face',
                          'jnt_range', 'dof_damping', 'dof_armature',
                          'dof_frictionloss', 'actuator_gainprm'):
                with self.subTest(field=field):
                    np.testing.assert_array_equal(getattr(updated, field), getattr(baseline, field))
            others = np.arange(updated.ngeom) != shell
            for field in ('geom_friction', 'geom_priority', 'geom_solmix'):
                np.testing.assert_array_equal(getattr(updated, field)[others],
                                              getattr(baseline, field)[others])
            np.testing.assert_allclose(baseline.geom_friction[shell], OLD_FRICTION)
            self.assertEqual(baseline.geom_priority[shell], 0)
            self.assertEqual(baseline.geom_solmix[shell], 1)
            env.task = updated_task
            attach_camera_mounts(env)
            restored = env.model
            env.reset()
            np.testing.assert_allclose(env.model.geom_friction[shell], NEW_FRICTION)
            self.assertEqual(env.model.geom_priority[shell], 2)
            self.assertEqual(env.model.geom_solmix[shell], 0)
            attach_camera_mounts(env)
            self.assertIs(env.model, restored)


class OverrideValidationTests(unittest.TestCase):
    def test_invalid_material_values_and_targets_are_rejected(self):
        bad_fields = [
            {'friction': [-1., 0., 0.]}, {'friction': [1., 0.]},
            {'friction': [1., np.nan, 0.]}, {'friction': [np.inf, 0., 0.]},
            {'priority': -1}, {'priority': 1.5}, {'priority': True},
            {'priority': '2'}, {'priority': np.inf},
            {'solmix': -1.}, {'solmix': np.nan}, {'solmix': np.inf},
            {'solmix': True}, {'solmix': '0'}, {'unrecognized': 1}, {},
        ]
        for fields in bad_fields:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                apply_model_overrides(ET.parse(SOURCE).getroot(),
                    {'collision_geom_overrides': {SHELL: fields}})
        for name in ('missing_collision', 'office_visual_42'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                apply_model_overrides(ET.parse(SOURCE).getroot(),
                    {'collision_geom_overrides': {name: {'friction': NEW_FRICTION}}})
        for changes in ({'name': 'g1_test_geom'}, {'contype': '0'}, {'type': 'sphere'}):
            root = ET.parse(SOURCE).getroot()
            geom = root.find(f'.//geom[@name="{SHELL}"]')
            geom.attrib.update(changes)
            name = geom.get('name')
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                apply_model_overrides(root,
                    {'collision_geom_overrides': {name: {'friction': NEW_FRICTION}}})

    def test_zero_friction_and_priority_are_valid(self):
        root = ET.parse(SOURCE).getroot()
        apply_model_overrides(root, {'collision_geom_overrides': {
            SHELL: {'friction': [0., 0., 0.], 'priority': 0, 'solmix': 0.}}})
        geom = root.find(f'.//geom[@name="{SHELL}"]')
        np.testing.assert_array_equal(np.fromstring(geom.get('friction'), sep=' '), [0., 0., 0.])
        self.assertEqual(geom.get('priority'), '0')
        self.assertEqual(float(geom.get('solmix')), 0.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
