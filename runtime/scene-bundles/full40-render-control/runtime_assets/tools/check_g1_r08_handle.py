"""CPU-only geometry/physics/USD regression of R06's 15 cm handle extension."""
import copy
import json
from pathlib import Path
import sys
import types
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), '/home/wbc/projects/humanoidbench']
from humanoidbench.env import ROOT
from humanoidbench.tasks import spec
import g1_humanoidbench_r08_handle as extension

SOURCE = ROOT/'scenes/retail/scene_g1.xml'


def fixture_root():
    source = ET.parse(SOURCE).getroot()
    result = ET.Element('mujoco')
    compiler = ET.SubElement(result, 'compiler', angle='degree')
    if source.find('default') is not None:
        result.append(copy.deepcopy(source.find('default')))
    assets = ET.SubElement(result, 'asset')
    world = ET.SubElement(result, 'worldbody')
    basket = copy.deepcopy(source.find('.//body[@name="R07"]'))
    world.append(basket)
    # Compile the actual authored basket and its exact visual materials, without
    # loading the unrelated robot and room for a local mechanism regression.
    required = {value for geom in basket.findall('.//geom')
                for key, value in geom.attrib.items() if key in ('mesh', 'material')}
    for node in source.find('asset'):
        if node.get('name') in required:
            required.add(node.get('texture'))
    for node in source.find('asset'):
        if node.get('name') not in required:
            continue
        clone = copy.deepcopy(node)
        if clone.get('file'):
            directory = source.find('compiler').get('meshdir' if clone.tag == 'mesh' else 'texturedir', '')
            clone.set('file', str((SOURCE.parent/directory/clone.get('file')).resolve()))
        assets.append(clone)
    ET.SubElement(world, 'geom', name='floor', type='plane', size='10 10 .1')
    return result


def compile_model(root):
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def mesh_points(model, data, geom_name):
    gid = model.geom(geom_name).id
    mid = int(model.geom_dataid[gid])
    start, size = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    points = model.mesh_vert[start:start+size]
    return points @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]


class R06HandleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = spec('retail', 'R06')
        if cls.task['objects'] != ['R07', 'R01']:
            raise AssertionError('R06 must remain basket R07 to checkout R01')
        extension.configure_task('retail', cls.task)
        cls.original = fixture_root()
        cls.names = extension.source_geometry(cls.original)
        cls.basket_collisions = [g.get('name') for g in cls.original.find('.//body[@name="R07"]').findall('geom') if g.get('group') == '2']
        cls.changed = copy.deepcopy(cls.original)
        extension.apply_mujoco(cls.changed, cls.task)
        cls.old_model, cls.model = map(compile_model, (cls.original, cls.changed))
        cls.old_data, cls.data = mujoco.MjData(cls.old_model), mujoco.MjData(cls.model)
        mujoco.mj_forward(cls.old_model, cls.old_data)
        mujoco.mj_forward(cls.model, cls.data)

    def test_task_scope_and_source_safety(self):
        for scene, task_id in (('retail', 'R03'), ('retail', 'R07'), ('retail', 'R08'), ('retail', 'R09'), ('office', 'O09')):
            task = spec(scene, task_id)
            before = copy.deepcopy(task)
            extension.configure_task(scene, task)
            self.assertEqual(task, before)
            root = copy.deepcopy(self.original)
            xml = ET.tostring(root)
            extension.apply_mujoco(root, task)
            self.assertEqual(ET.tostring(root), xml)
        before = ET.tostring(self.changed)
        extension.apply_mujoco(self.changed, self.task)
        self.assertEqual(ET.tostring(self.changed), before)

    def test_world_grip_height_increases_exactly_15cm(self):
        for name in ('R07_grasp', 'R07_folding_handle_grasp'):
            old = self.old_data.site_xpos[self.old_model.site(name).id]
            new = self.data.site_xpos[self.model.site(name).id]
            np.testing.assert_allclose(new-old, [0., 0., .15], atol=1e-7)
        self.assertAlmostEqual(self.data.site_xpos[self.model.site('R07_folding_handle_grasp').id, 2], .42, places=5)

    def test_basket_bottom_hinge_and_dimensions_unchanged(self):
        self.assertEqual((self.model.nbody, self.model.nq, self.model.nv),
                         (self.old_model.nbody, self.old_model.nq, self.old_model.nv))
        for field in ('body_pos', 'body_quat', 'jnt_pos', 'jnt_axis', 'jnt_range'):
            np.testing.assert_array_equal(getattr(self.model, field), getattr(self.old_model, field))
        basket = self.model.body('R07').id
        for field in ('body_mass', 'body_ipos', 'body_inertia', 'body_iquat'):
            np.testing.assert_array_equal(getattr(self.model, field)[basket], getattr(self.old_model, field)[basket])
        for name in self.basket_collisions:
            old, new = self.old_model.geom(name).id, self.model.geom(name).id
            np.testing.assert_array_equal(self.old_model.geom_pos[old], self.model.geom_pos[new])
            np.testing.assert_array_equal(self.old_model.geom_size[old], self.model.geom_size[new])
        for name in self.names['arms']:
            gid = self.model.geom(name).id
            self.assertAlmostEqual(self.model.geom_pos[gid, 2]-self.model.geom_size[gid, 1], 0., places=6)
            self.assertAlmostEqual(self.model.geom_pos[gid, 2]+self.model.geom_size[gid, 1], .27, places=6)

    def test_collision_visual_alignment_and_unchanged_radii(self):
        old = mesh_points(self.old_model, self.old_data, self.names['visual'])
        new = mesh_points(self.model, self.data, self.names['visual'])
        np.testing.assert_allclose(new.min(0)[:2], old.min(0)[:2], atol=1e-6)
        np.testing.assert_allclose(new.max(0)[:2], old.max(0)[:2], atol=1e-6)
        self.assertAlmostEqual(float(new.min(0)[2]-old.min(0)[2]), 0., places=6)
        self.assertAlmostEqual(float(new.max(0)[2]-old.max(0)[2]), .15, places=6)
        for name in (*self.names['arms'], self.names['bar']):
            old_id, new_id = self.old_model.geom(name).id, self.model.geom(name).id
            self.assertEqual(self.model.geom_size[new_id, 0], self.old_model.geom_size[old_id, 0])
        bar = self.model.geom(self.names['bar']).id
        self.assertAlmostEqual(float(new.max(0)[2]), float(self.data.geom_xpos[bar, 2]+self.model.geom_size[bar, 0]), places=6)

    def test_updated_inertia_is_physical_and_small_mass_change(self):
        values = extension.inertia_parameters()
        bid = self.model.body(extension.HANDLE).id
        for field, expected in values.items():
            np.testing.assert_allclose(getattr(self.model, field)[bid], expected, rtol=1e-10, atol=1e-12)
        self.assertGreater(values['body_mass'], .06)
        self.assertLess(values['body_mass'], .08)
        inertia = values['body_inertia']
        self.assertTrue(np.all(inertia > 0))
        self.assertTrue(np.all(2*inertia < sum(inertia)))
        self.assertTrue(np.isfinite(self.data.qacc).all())

    def test_production_configure_and_camera_recompile(self):
        from humanoidbench.env import SceneEnv
        from g1_humanoidbench_tasks import configure
        from g1_humanoidbench_camera_mounts import attach_camera_mounts
        env = SceneEnv('retail', robot=True, task='R06')
        try:
            configure(env)
            self.assertEqual(env.task[extension.TASK_FIELD], {extension.HANDLE: extension.PROFILE})
            attach_camera_mounts(env)
            bid = env.model.body(extension.HANDLE).id
            for field, expected in extension.inertia_parameters().items():
                np.testing.assert_allclose(getattr(env.model, field)[bid], expected, rtol=1e-9, atol=1e-12)
            self.assertAlmostEqual(env.data.site_xpos[env.model.site('R07_folding_handle_grasp').id, 2], .42, places=5)
            model = env.model
            attach_camera_mounts(env)
            self.assertIs(env.model, model)
            # Removing/re-adding this profile must rebuild from immutable source,
            # rather than treating the cached camera profile as already current.
            env.task.pop(extension.TASK_FIELD)
            attach_camera_mounts(env)
            self.assertIsNot(env.model, model)
            for field, expected in extension.inertia_parameters(False).items():
                np.testing.assert_allclose(getattr(env.model, field)[bid], expected, rtol=1e-9, atol=1e-12)
            self.assertAlmostEqual(env.data.site_xpos[env.model.site('R07_folding_handle_grasp').id, 2], .27, places=5)
            extension.configure_task('retail', env.task)
            attach_camera_mounts(env)
            self.assertAlmostEqual(env.data.site_xpos[env.model.site('R07_folding_handle_grasp').id, 2], .42, places=5)
        finally:
            env.close()


    def test_usd_original_mesh_parts_align_with_mujoco(self):
        from pxr import Gf, Usd, UsdGeom
        stage = Usd.Stage.Open(str(ROOT/'isaac_assets/retail/dual_render.usdc'))
        engine = types.SimpleNamespace(env=types.SimpleNamespace(task=self.task), stage=stage)
        parent = '/World/Bodies/'+extension.HANDLE
        before = {}
        for name in extension.USD_PARTS:
            prim = stage.GetPrimAtPath(parent+'/'+name)
            before[name] = np.array(UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Get())
        extension.apply_usd(engine)
        cache = UsdGeom.XformCache()
        bounds = []
        for index, name in enumerate(extension.USD_PARTS):
            prim = stage.GetPrimAtPath(parent+'/'+name)
            matrix = UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Get()
            translation = np.array(matrix.ExtractTranslation())
            expected_z = .135 if index < 2 else .27
            self.assertAlmostEqual(translation[2], expected_z, places=6)
            mesh = next(p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh))
            points = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
            matrix = cache.GetLocalToWorldTransform(mesh)
            world = np.array([matrix.Transform(Gf.Vec3d(*map(float, point))) for point in points])
            bounds.append((world.min(0), world.max(0)))
        points = mesh_points(self.model, self.data, self.names['visual'])
        np.testing.assert_allclose(np.min([b[0] for b in bounds], axis=0), points.min(0), atol=2e-6)
        np.testing.assert_allclose(np.max([b[1] for b in bounds], axis=0), points.max(0), atol=2e-6)
        snapshot = stage.GetSessionLayer().ExportToString()
        extension.apply_usd(engine)
        self.assertEqual(stage.GetSessionLayer().ExportToString(), snapshot)


if __name__ == '__main__':
    unittest.main(verbosity=2)
