"""Render-only USD shapes for the physical scanner's visible aiming ray.

The shared MuJoCo query determines the endpoint and alignment colour.  This
module only mirrors that result; it adds no collision or physics schemas.
"""

import numpy as np


class ScannerRayUsd:
    """Mirror ``ScannerRayVisual.state()`` into the stage's session layer.

    Geometry is created lazily, so disabled tasks and historical recordings
    without the visualization flag leave the USD stage untouched.
    """

    def __init__(self, stage, visual, path='/World/TaskVisualizations/ScannerRay'):
        self.stage, self.visual, self.path = stage, visual, path
        self.root = self.beam = self.spot = self.shader = None
        self.beam_transform = self.spot_transform = None

    def _create(self):
        from pxr import Sdf, UsdGeom, UsdShade

        self.root = UsdGeom.Xform.Define(self.stage, self.path)
        # MuJoCo reports world coordinates, independent of a stage parent pose.
        self.root.SetResetXformStack(True)
        self.root.GetPrim().SetCustomDataByKey(
            'description', 'Scanner aim visualization; green denotes barcode alignment, not task completion')
        self.beam = UsdGeom.Cylinder.Define(self.stage, self.path+'/Beam')
        self.beam.CreateAxisAttr(UsdGeom.Tokens.z)
        self.beam_transform = self.beam.AddTransformOp()
        self.spot = UsdGeom.Sphere.Define(self.stage, self.path+'/Hit')
        self.spot_transform = self.spot.AddTranslateOp()

        material = UsdShade.Material.Define(self.stage, self.path+'/Material')
        self.shader = UsdShade.Shader.Define(self.stage, self.path+'/Material/Surface')
        self.shader.CreateIdAttr('UsdPreviewSurface')
        self.shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f)
        self.shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f)
        self.shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(1.)
        self.shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.)
        self.shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
        material.CreateSurfaceOutput().ConnectToSource(self.shader.ConnectableAPI(), 'surface')
        for shape in (self.beam, self.spot):
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)

    def update(self):
        """Update after the state mirror sync, without touching source layers."""
        from pxr import Gf, Usd

        state = self.visual.state()
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            if state is None:
                if self.root is not None:
                    self.root.MakeInvisible()
                return None
            origin = np.asarray(state['origin'], dtype=float)
            end = np.asarray(state['end'], dtype=float)
            delta = end-origin
            length = float(np.linalg.norm(delta))
            if not np.isfinite(length) or length <= 1e-9:
                if self.root is not None:
                    self.root.MakeInvisible()
                return None
            if self.root is None:
                self._create()
            direction = delta/length
            rotation = Gf.Rotation(Gf.Vec3d(0., 0., 1.), Gf.Vec3d(*map(float, direction)))
            matrix = Gf.Matrix4d().SetRotate(rotation)
            matrix.SetTranslateOnly(Gf.Vec3d(*map(float, (origin+end)/2)))
            self.beam_transform.Set(matrix)
            self.beam.CreateHeightAttr().Set(length)
            self.beam.CreateRadiusAttr().Set(float(state['beam_radius']))
            self.spot_transform.Set(Gf.Vec3d(*map(float, end)))
            self.spot.CreateRadiusAttr().Set(float(state['spot_radius']))
            color = Gf.Vec3f(*map(float, state['rgba'][:3]))
            self.shader.GetInput('diffuseColor').Set(color)
            self.shader.GetInput('emissiveColor').Set(color)
            self.shader.GetInput('opacity').Set(float(state['rgba'][3]))
            self.root.MakeVisible()
            if state['hit']:
                self.spot.MakeVisible()
            else:
                self.spot.MakeInvisible()
            return state
