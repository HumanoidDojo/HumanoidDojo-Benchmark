"""Exact extracted training opacity override; changes only USD session layer."""
def apply_sugar_opacity_fix(stage):
    """Keep the white sugar crystals opaque in RTX Real-Time.

    Blender's crystal opacity values (0.85..0.95) darken the dense, overlapping
    surface grains in Isaac 5.1 RaytracedLighting. Same-frame A/B renders isolate
    opacity as the cause. Preserve their albedo, roughness, geometry and normals;
    the recorded MuJoCo white_sugar material is also fully opaque.
    Author only session-layer overrides, leaving the imported USD intact.
    """
    from pxr import UsdShade

    mesh = '/World/sugar_bowl_set/sugar_cube_01/sugar_visual_01/sugar_cube_15mm_visual'
    original = {'sugar_crystal_white_001': .90, 'sugar_crystal_soft_001': .95,
                'sugar_crystal_glint_001': .85}
    report, guards = [], []
    for name, expected in original.items():
        subset = stage.GetPrimAtPath(mesh+'/'+name)
        material, _ = UsdShade.MaterialBindingAPI(subset).ComputeBoundMaterial()
        assert material and str(material.GetPath()) == '/World/_materials/'+name, name
        shader = UsdShade.Shader(stage.GetPrimAtPath(str(material.GetPath())+'/Principled_BSDF'))
        assert shader.GetIdAttr().Get() == 'UsdPreviewSurface', name
        opacity = shader.GetInput('opacity').GetAttr()
        before = float(opacity.Get())
        assert min(abs(before-expected), abs(before-1.0)) < 1e-6, (name, before)
        opacity.Set(1.0)
        guards.append(opacity)
        report.append(dict(material=str(material.GetPath()), original_opacity=before,
                           opacity=1.0, diffuse_color=list(shader.GetInput('diffuseColor').Get()),
                           roughness=float(shader.GetInput('roughness').Get())))
    return dict(fix='opaque_sugar_crystals_v1', materials=report,
                geometry_modified=False, lighting_modified=False), guards
