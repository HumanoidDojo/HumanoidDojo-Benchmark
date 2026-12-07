"""Geometric and mutation checks for the live three-camera contact filter."""
import unittest

import mujoco
import numpy as np

from g1_contact_visibility import ContactVisibility
from g1_humanoidbench_cameras import camera_fovy, camera_rigs, world_camera


def fixture(missing=None):
    bodies = []
    for name, (body, _, _) in camera_rigs().items():
        if name == missing:
            continue
        bodies.append(f'<body name="{body}"><freejoint/>'
                      '<geom type="sphere" size=".01" mass="1"/></body>')
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><option gravity="0 0 0"/><worldbody>'
        + ''.join(bodies) + '</worldbody></mujoco>')
    data = mujoco.MjData(model)
    for index in range(model.njnt):
        adr = model.jnt_qposadr[index]
        data.qpos[adr:adr + 3] = [index * 10000., 0., 0.]
    mujoco.mj_forward(model, data)
    return model, data


def local_point(model, data, name, xyz):
    eye, forward, up = world_camera(model, data, camera_rigs()[name])
    right = np.cross(forward, up)
    return eye + xyz[0] * right + xyz[1] * up + xyz[2] * forward


class ContactVisibilityTests(unittest.TestCase):
    def test_each_camera_contributes_to_union(self):
        model, data = fixture()
        visibility = ContactVisibility(model)
        points = [local_point(model, data, name, [0, 0, 1])
                  for name in visibility.camera_names]
        np.testing.assert_array_equal(visibility.mask(data, points), [True] * 3)
        # The far-separated origins make every positive camera point unique.
        for index, point in enumerate(points):
            votes = []
            for name in visibility.camera_names:
                eye, forward, _ = world_camera(model, data, camera_rigs()[name])
                votes.append(visibility.near <= (point - eye) @ forward <= visibility.far)
            self.assertTrue(votes[index])

    def test_edges_clipping_and_behind(self):
        model, data = fixture()
        visibility = ContactVisibility(model)
        for name in visibility.camera_names:
            ty = np.tan(np.radians(camera_fovy(name)) / 2)
            tx = ty * 640 / 480
            coords = [[0, 0, 1], [tx, 0, 1], [-tx, 0, 1],
                      [0, ty, 1], [0, -ty, 1], [tx * 1.000001, 0, 1],
                      [0, ty * 1.000001, 1], [0, 0, .01],
                      [0, 0, .009999], [0, 0, 1000],
                      [0, 0, 1000.0001], [0, 0, -1]]
            points = [local_point(model, data, name, p) for p in coords]
            np.testing.assert_array_equal(visibility.mask(data, points),
                [True, True, True, True, True, False, False,
                 True, False, True, False, False], err_msg=name)

    def test_moving_and_rotating_cameras_use_current_pose(self):
        model, data = fixture()
        visibility = ContactVisibility(model)
        before = np.array([local_point(model, data, name, [0, 0, 2])
                           for name in visibility.camera_names])
        for index in range(model.njnt):
            adr = model.jnt_qposadr[index]
            data.qpos[adr:adr + 3] += [0, 20., 10.]
            data.qpos[adr + 3:adr + 7] = [.5, .5, .5, .5]
        mujoco.mj_forward(model, data)
        after = np.array([local_point(model, data, name, [0, 0, 2])
                          for name in visibility.camera_names])
        np.testing.assert_array_equal(visibility.mask(data, after), [True] * 3)
        np.testing.assert_array_equal(visibility.mask(data, before), [False] * 3)

    def test_projection_matches_render_camera_rigs(self):
        model, data = fixture()
        visibility = ContactVisibility(model)
        rng = np.random.default_rng(701)
        for index in range(model.njnt):
            adr = model.jnt_qposadr[index]
            data.qpos[adr:adr + 3] = rng.uniform(-2., 2., 3)
            quat = rng.normal(size=4)
            data.qpos[adr + 3:adr + 7] = quat / np.linalg.norm(quat)
        mujoco.mj_forward(model, data)
        points = rng.uniform(-10., 10., (4000, 3))
        expected = np.zeros(len(points), dtype=bool)
        for name in visibility.camera_names:
            eye, forward, up = world_camera(model, data, camera_rigs()[name])
            offsets = points - eye
            depth = offsets @ forward
            tangent = np.tan(np.radians(camera_fovy(name)) / 2)
            expected |= ((depth >= .01) & (depth <= 1000.)
                         & (np.abs(offsets @ up) <= depth * tangent)
                         & (np.abs(offsets @ np.cross(forward, up))
                            <= depth * tangent * 640 / 480))
        np.testing.assert_array_equal(visibility.mask(data, points), expected)

    def test_no_model_data_or_input_mutation(self):
        model, data = fixture()
        visibility = ContactVisibility(model)
        points = np.array([local_point(model, data, name, [0, 0, 1])
                           for name in visibility.camera_names])
        arrays = [points, model.body_pos, model.body_quat,
                  model.geom_contype, model.geom_conaffinity,
                  data.qpos, data.qvel, data.xpos, data.xmat, data.ctrl]
        original = [value.copy() for value in arrays]
        points.setflags(write=False)
        visibility.mask(data, points)
        for value, expected in zip(arrays, original):
            np.testing.assert_array_equal(value, expected)

    def test_empty_nonfinite_and_shape(self):
        model, data = fixture()
        visibility = ContactVisibility(model)
        self.assertEqual(visibility.mask(data, []).shape, (0,))
        self.assertEqual(visibility.mask(data, np.empty((0, 3))).dtype, bool)
        np.testing.assert_array_equal(visibility.mask(data,
            [[np.nan, 0, 0], [np.inf, 0, 0], [0, 0, -np.inf]]), [False] * 3)
        with self.assertRaisesRegex(ValueError, r'\(N, 3\)'):
            visibility.mask(data, [1, 2, 3])

    def test_missing_camera_fails_closed(self):
        for name in ContactVisibility.camera_names:
            model, _ = fixture(missing=name)
            with self.assertRaisesRegex(ValueError, name):
                ContactVisibility(model)


if __name__ == '__main__':
    unittest.main(verbosity=2)
