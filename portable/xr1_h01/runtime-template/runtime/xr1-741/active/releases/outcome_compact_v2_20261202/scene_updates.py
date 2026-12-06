"""Publish one client's exact MuJoCo pose and visibility in a USD session layer."""
import numpy as np
from pxr import Gf, Sdf


def body_transform(position, quaternion):
    rotation = Gf.Quatd(float(quaternion[0]), Gf.Vec3d(*map(float, quaternion[1:])))
    return Gf.Matrix4d().SetRotate(rotation).SetTranslateOnly(Gf.Vec3d(*map(float, position)))


class SceneUpdates:
    def __init__(self, stage, bindings, camera, camera_op, model):
        layer = stage.GetSessionLayer()
        self.bodies = np.array([row[0] for row in bindings], dtype=np.intp)
        self.geom_bodies = model.geom_bodyid.copy()
        self.has_geoms = np.array([len(row[4]) > 0 for row in bindings], dtype=bool)
        self.attributes = []
        # Create the session opinions before entering any Sdf.ChangeBlock.
        for _, op, offset, visibility, geoms in bindings:
            op.Set(Gf.Matrix4d(1.0))
            transform_spec = layer.GetAttributeAtPath(op.GetAttr().GetPath())
            visibility_spec = None
            if len(geoms):
                visibility.Set('inherited')
                visibility_spec = layer.GetAttributeAtPath(visibility.GetPath())
            self.attributes.append((offset, transform_spec, visibility_spec))
        camera_op.Set(Gf.Matrix4d(1.0))
        vertical = camera.GetVerticalApertureAttr()
        horizontal = camera.GetHorizontalApertureAttr()
        vertical.Set(18.0)
        horizontal.Set(24.0)
        self.camera_specs = tuple(layer.GetAttributeAtPath(a.GetPath()) for a in (camera_op.GetAttr(), vertical, horizontal))
        self.previous = None

    def publish(self, model, data, camera_id):
        positions = data.xpos[self.bodies]
        quaternions = data.xquat[self.bodies]
        visible = np.bincount(self.geom_bodies[~(model.geom_rgba[:, 3] <= 0)], minlength=model.nbody)[self.bodies] > 0
        fovy = float(model.cam_fovy[camera_id])
        if self.previous is None:
            moved = range(len(self.bodies))
            changed_visibility = np.flatnonzero(self.has_geoms)
            change_lens = True
        else:
            prev_pos, prev_quat, prev_visible, prev_fovy = self.previous
            moved = np.flatnonzero(np.any(positions != prev_pos, axis=1) | np.any(quaternions != prev_quat, axis=1))
            changed_visibility = np.flatnonzero(self.has_geoms & (visible != prev_visible))
            change_lens = fovy != prev_fovy
        transforms = [(self.attributes[i][1], self.attributes[i][0] * body_transform(positions[i], quaternions[i])) for i in moved]
        visibility = [(self.attributes[i][2], 'inherited' if visible[i] else 'invisible') for i in changed_visibility]
        rotation = data.cam_xmat[camera_id].reshape(3, 3)
        view = Gf.Matrix4d(1.0).SetRotate(Gf.Matrix3d(*rotation.T.ravel().tolist()))
        view.SetTranslateOnly(Gf.Vec3d(*data.cam_xpos[camera_id]))
        aperture = float(36 * np.tan(np.deg2rad(fovy) / 2))
        with Sdf.ChangeBlock():
            for attr, value in transforms:
                attr.default = value
            for attr, value in visibility:
                attr.default = value
            self.camera_specs[0].default = view
            if change_lens:
                self.camera_specs[1].default = aperture
                self.camera_specs[2].default = aperture * 4 / 3
        self.previous = (positions, quaternions, visible, fovy)
        return len(transforms), len(visibility)
