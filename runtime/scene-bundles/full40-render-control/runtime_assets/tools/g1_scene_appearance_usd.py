"""Reversible, render-only USD appearances in a dedicated anonymous layer.

The layer belongs only to this module. Removing it restores the prior composed
appearance without clearing unrelated session edits (cart tiers, floor hiding,
body synchronization, cameras, and layout). Source layers are never saved.
"""
from __future__ import annotations

import copy
import math


_LAYERS = {}


def _summary(config):
    return {key: copy.deepcopy(config[key]) for key in
            ('profile', 'label', 'scene', 'time_of_day', 'config_sha256', 'asset_signature', 'materials')}


def _numbers(value, count, description):
    values = [float(x) for x in value]
    if len(values) != count or not all(math.isfinite(x) for x in values):
        raise ValueError(f'Invalid {description}: {value}')
    return values


def _roughness_affine(factor):
    """Scale down, or move towards one without flattening texture detail."""
    factor = float(factor)
    if not math.isfinite(factor) or not 0 < factor <= 2:
        raise ValueError(f'Invalid roughness factor: {factor}')
    return (factor, 0.) if factor <= 1 else (2-factor, factor-1)


def _connected_texture(shader_input):
    from pxr import UsdShade
    connected = shader_input.GetConnectedSource()
    if not connected:
        return None
    texture = UsdShade.Shader(connected[0].GetPrim())
    if not texture or texture.GetIdAttr().Get() != 'UsdUVTexture':
        raise ValueError(f'Expected a direct UsdUVTexture at {shader_input.GetAttr().GetPath()}')
    return texture, str(connected[1])


def _texture_edit(edits, texture, channels, multiplier, offset):
    """Compose an affine operation on selected sampled output channels."""
    path = str(texture.GetPath())
    if path not in edits:
        scale_input, bias_input = texture.GetInput('scale'), texture.GetInput('bias')
        if ((scale_input and scale_input.HasConnectedSource())
                or (bias_input and bias_input.HasConnectedSource())):
            raise ValueError(f'Cannot replace connected texture scale/bias: {path}')
        scale = scale_input.Get() if scale_input else None
        bias = bias_input.Get() if bias_input else None
        edits[path] = {'texture': texture,
                       'scale': _numbers(scale if scale is not None else (1, 1, 1, 1), 4, 'texture scale'),
                       'bias': _numbers(bias if bias is not None else (0, 0, 0, 0), 4, 'texture bias'),
                       'channels': set()}
    edit = edits[path]
    if edit['channels'].intersection(channels):
        raise ValueError(f'Shared texture output needs independent appearance operations: {path}')
    for channel, mul, add in zip(channels, multiplier, offset):
        edit['scale'][channel] *= mul
        edit['bias'][channel] = edit['bias'][channel]*mul+add
    edit['channels'].update(channels)


def _material_plan(stage, name, correction, texture_edits):
    from pxr import UsdShade
    material = UsdShade.Material.Get(stage, '/World/_materials/'+name)
    if not material:
        raise ValueError(f'Missing original USD scene material: {name}')
    surfaces = [UsdShade.Shader(prim) for prim in material.GetPrim().GetChildren()
                if prim.IsA(UsdShade.Shader)
                and UsdShade.Shader(prim).GetIdAttr().Get() == 'UsdPreviewSurface']
    if len(surfaces) != 1:
        raise ValueError(f'Expected one UsdPreviewSurface for {material.GetPath()}')
    shader = surfaces[0]
    gain = _numbers(correction['albedo_gain'], 3, 'albedo gain')
    if any(not 0 < value <= 1 for value in gain):
        raise ValueError(f'Albedo gains must be in (0, 1]: {name}')
    mul, add = _roughness_affine(correction['roughness_scale'])
    edits = []
    normal = shader.GetInput('normal')
    normal_source = normal.GetConnectedSource() if normal else None
    normal_path = str(normal_source[0].GetPath()) if normal_source else None
    diffuse = shader.GetInput('diffuseColor')
    if not diffuse:
        raise ValueError(f'Missing diffuseColor input: {shader.GetPath()}')
    color_texture = _connected_texture(diffuse)
    if color_texture:
        texture, output = color_texture
        if output != 'rgb' or str(texture.GetPath()) == normal_path:
            raise ValueError(f'Cannot recolor a shared/non-RGB texture: {texture.GetPath()}')
        _texture_edit(texture_edits, texture, (0, 1, 2), gain, (0., 0., 0.))
    else:
        original = diffuse.Get()
        if original is None:
            raise ValueError(f'Missing diffuseColor value: {shader.GetPath()}')
        color = _numbers(original, 3, 'diffuseColor')
        edits.append((diffuse, [value*scale for value, scale in zip(color, gain)]))
    roughness = shader.GetInput('roughness')
    if not roughness:
        raise ValueError(f'Missing roughness input: {shader.GetPath()}')
    rough_texture = _connected_texture(roughness)
    if rough_texture:
        texture, output = rough_texture
        if output not in ('r', 'g', 'b', 'a') or str(texture.GetPath()) == normal_path:
            raise ValueError(f'Cannot alter a shared/non-scalar roughness texture: {texture.GetPath()}')
        _texture_edit(texture_edits, texture, ('rgba'.index(output),), (mul,), (add,))
    else:
        value = roughness.Get()
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f'Missing/invalid roughness value: {shader.GetPath()}')
        edits.append((roughness, min(1., max(0., float(value)*mul+add))))
    return edits, {'material': name, 'shader': str(shader.GetPath()),
                   'albedo_texture': str(color_texture[0].GetPath()) if color_texture else None,
                   'roughness_texture': str(rough_texture[0].GetPath()) if rough_texture else None}


def _light_role(prim):
    from pxr import UsdLux
    if prim.IsA(UsdLux.DomeLight):
        return 'environment'
    if prim.IsA(UsdLux.DistantLight):
        return 'sun'
    name = prim.GetName().lower()
    if any(part in name for part in ('window', 'open_facade', 'large_soft_daylight')):
        return 'daylight'
    if any(part in name for part in ('ceiling', 'bench_task')):
        return 'ceiling'
    return None


def apply_usd(stage, scene, profile='original'):
    """Apply one fixed appearance; original is a strict no-op on a fresh stage."""
    from g1_scene_appearance import profile_config
    config = profile_config(scene, profile)
    profile = config['profile']
    summary = _summary(config)
    session = stage.GetSessionLayer()
    key = session.identifier
    previous_record = _LAYERS.get(key)
    previous = previous_record['layer'] if previous_record else None
    paths = list(session.subLayerPaths)
    if profile == 'original':
        if previous and previous.identifier in paths:
            session.subLayerPaths = [path for path in paths if path != previous.identifier]
        _LAYERS.pop(key, None)
        summary.update(materials_changed=0, lights_changed=0, restored_original=previous is not None)
        return summary
    signature = (scene, profile, config['config_sha256'], config['asset_signature'])
    if (previous_record and previous_record['signature'] == signature
            and previous.identifier in paths):
        return copy.deepcopy(previous_record['summary'])

    from pxr import Gf, Sdf, Usd, UsdLux, UsdShade
    layer = Sdf.Layer.CreateAnonymous('g1_scene_appearance.usda')
    baseline_paths = [path for path in paths if previous is None or path != previous.identifier]
    # A session layer is stronger than this sublayer. Existing session opinions
    # are deliberately preserved, including any caller-authored appearance.
    session.subLayerPaths = [layer.identifier]+baseline_paths
    try:
        texture_edits, scalar_edits, material_rows = {}, [], []
        for name, correction in config['materials'].items():
            if 'texture_file' in correction:
                continue
            edits, row = _material_plan(stage, name, correction, texture_edits)
            scalar_edits.extend(edits)
            material_rows.append(row)
        light_rows, light_edits, skipped_lights = [], [], []
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdLux.LightAPI):
                continue
            role = _light_role(prim)
            if role is None:
                skipped_lights.append(str(prim.GetPath()))
                continue
            correction = config['lights'][role]
            color = _numbers(correction['color'], 3, 'light color')
            scale = float(correction['intensity_scale'])
            if any(value < 0 for value in color) or not math.isfinite(scale) or scale < 0:
                raise ValueError(f'Invalid appearance light parameters: {prim.GetPath()}')
            light = UsdLux.LightAPI(prim)
            original = light.GetIntensityAttr().Get()
            if original is None or not math.isfinite(float(original)):
                raise ValueError(f'Missing original light intensity: {prim.GetPath()}')
            light_edits.append((light, color, float(original)*scale))
            light_rows.append({'path': str(prim.GetPath()), 'role': role,
                               'intensity': float(original)*scale, 'color': color})
        with Usd.EditContext(stage, layer):
            from g1_scene_appearance_uv_usd import apply_surface_overrides
            material_rows += apply_surface_overrides(stage, {
                name:correction for name,correction in config['materials'].items() if 'texture_file' in correction})
            for shader_input, value in scalar_edits:
                shader_input.Set(Gf.Vec3f(*value) if isinstance(value, list) else value)
            for edit in texture_edits.values():
                edit['texture'].CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*edit['scale']))
                edit['texture'].CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*edit['bias']))
            for light, color, intensity in light_edits:
                light.CreateColorAttr(Gf.Vec3f(*color))
                light.CreateIntensityAttr(intensity)
    except BaseException:
        session.subLayerPaths = paths
        raise
    summary.update(materials_changed=len(material_rows), lights_changed=len(light_rows),
                   usd_materials=material_rows, usd_lights=light_rows,
                   skipped_lights=skipped_lights, layer_identifier=layer.identifier,
                   roughness_rule='factor<=1: r*factor; factor>1: r+(factor-1)*(1-r)')
    _LAYERS[key] = {'layer': layer, 'signature': signature, 'summary': copy.deepcopy(summary)}
    return summary
