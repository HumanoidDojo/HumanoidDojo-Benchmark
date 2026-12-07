"""Fixed scene appearances; shared semantics for MuJoCo and render-only USD.

Source assets remain read-only. Variants replace runtime albedo, UVs and surface
roughness plus existing illumination. Compile the chosen profile in
attach_camera_mounts before applying it or creating adapters/renderers.
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

CONFIG_PATH = Path(__file__).parent / 'configs/g1_scene_appearance_profiles.json'
PROFILE_NAMES = ('original', 'midday', 'evening')
PROFILE_ALIASES = {'cool_daylight': 'midday', 'warm_indoor': 'evening'}
MATERIAL_FIELDS = ('mat_rgba', 'mat_shininess', 'mat_specular', 'mat_roughness')
LIGHT_FIELDS = ('light_diffuse', 'light_ambient', 'light_specular')
HEADLIGHT_FIELDS = ('diffuse', 'ambient', 'specular')


def add_appearance_argument(parser, *, random_per_reset=False):
    choices = PROFILE_NAMES + tuple(PROFILE_ALIASES) + (('random',) if random_per_reset else ())
    parser.add_argument('--appearance-profile', choices=choices, default='original',
                        help='Scene materials/lighting; random selects original/midday/evening equally at each reset'
                        if random_per_reset else 'Fixed scene materials/lighting; original preserves the current appearance')


def profile_config(scene, profile='original'):
    profile = PROFILE_ALIASES.get(profile, profile)
    raw = CONFIG_PATH.read_bytes()
    config = json.loads(raw)
    if profile not in PROFILE_NAMES or profile not in config['profiles']:
        raise ValueError(f'Unknown scene appearance: {profile}')
    if scene not in config['scene_materials']:
        if profile != 'original':
            raise ValueError(f'No scene appearance definitions for {scene}')
        material_roles = {}
    else:
        material_roles = config['scene_materials'][scene]
    row = copy.deepcopy(config['profiles'][profile])
    row.update(row.pop('scene_overrides', {}).get(scene, {}))
    row.update(profile=profile, scene=scene,
               config_sha256=hashlib.sha256(raw).hexdigest())
    row['materials'] = {name: copy.deepcopy(row['surfaces'][role])
                        for name, role in material_roles.items()} if profile != 'original' else {}
    for correction in row['materials'].values():
        for key in ('texture_file', 'label_texture_file'):
            if key in correction:
                path = (CONFIG_PATH.parent.parent / correction[key]).resolve()
                correction[key] = str(path)
                correction[key+'_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    row['asset_signature'] = hashlib.sha256(json.dumps(row['materials'], sort_keys=True).encode()).hexdigest()
    return row


def _summary(config):
    return {key: copy.deepcopy(config[key]) for key in
            ('profile', 'label', 'scene', 'time_of_day', 'config_sha256', 'asset_signature', 'materials')}


def corrected_roughness(value, factor):
    """Increase toward one or decrease toward zero, retaining texture detail."""
    if not np.isfinite(factor) or not 0 < factor <= 2:
        raise ValueError('Appearance roughness factor must be in (0, 2]')
    value = np.asarray(value)
    return value * factor if factor <= 1 else value + (factor - 1) * (1 - value)


def apply_mujoco(env, profile='original'):
    config = profile_config(env.scene, profile)
    profile = config['profile']
    compiled = getattr(env, 'model_appearance_profile', 'original')
    if compiled != profile:
        raise ValueError(f'Compile appearance {profile} with attach_camera_mounts before applying it (compiled: {compiled})')
    summary = _summary(config)
    m = env.model
    previous = getattr(env, '_scene_appearance_baseline', None)
    if previous is not None and previous['model'] is not m:
        # Model recompilation invalidates cached arrays/IDs, even for the same scene.
        previous = None
        env._scene_appearance_baseline = None
    if previous is None and profile == 'original':
        env.scene_appearance = summary
        return summary
    if previous is None:
        previous = {'model': m,
                    'arrays': {name: getattr(m, name).copy() for name in MATERIAL_FIELDS + LIGHT_FIELDS},
                    'headlight': {name: getattr(m.vis.headlight, name).copy() for name in HEADLIGHT_FIELDS}}
        env._scene_appearance_baseline = previous
    # Always derive from the original arrays, never from a previously tinted profile.
    for name, value in previous['arrays'].items():
        getattr(m, name)[:] = value
    for name, value in previous['headlight'].items():
        getattr(m.vis.headlight, name)[:] = value
    if profile == 'original':
        env.scene_appearance = summary
        return summary
    # Resolve everything before mutating, so a renamed source material fails clearly.
    materials = []
    for name, correction in config['materials'].items():
        full_name = env.scene + '_' + name.replace(' ', '_')
        mid = m.material(full_name).id
        gain = np.asarray(correction.get('albedo_gain', [1, 1, 1]), dtype=float)
        if gain.shape != (3,) or not np.isfinite(gain).all() or (gain <= 0).any() or (gain > 1).any():
            raise ValueError(f'Invalid appearance albedo gain for {full_name}')
        materials.append((mid, gain, correction))
    for mid, gain, correction in materials:
        m.mat_rgba[mid, :3] = 1 if 'texture_file' in correction else previous['arrays']['mat_rgba'][mid, :3] * gain
        # Source exports use Phong shininess=1-roughness. Keep that visual
        # approximation and also populate the renderer's PBR roughness field.
        roughness = float(np.clip(correction.get('roughness', corrected_roughness(
            1 - previous['arrays']['mat_shininess'][mid], correction.get('roughness_scale', 1))), .04, .98))
        m.mat_shininess[mid] = 1 - roughness
        m.mat_roughness[mid] = roughness
        # NumPy 1 and 2 promote float32 scalar * Python float differently.
        # Calculate in Python float, then cast once into MuJoCo's float32 array
        # so capture and Isaac reconstruct byte-identical material fingerprints.
        m.mat_specular[mid] = float(previous['arrays']['mat_specular'][mid]) * (1 - .35 * roughness)
    lighting = config['mujoco_lighting']
    gain = np.asarray(lighting['color'], dtype=float) * lighting['intensity_scale']
    for name in LIGHT_FIELDS:
        actual_gain = np.asarray(lighting['color']) * lighting.get('ambient_scale', lighting['intensity_scale']) if name == 'light_ambient' else gain
        getattr(m, name)[:] = previous['arrays'][name] * actual_gain
    for name in HEADLIGHT_FIELDS:
        scale = lighting.get('ambient_scale', lighting['intensity_scale']) if name == 'ambient' else lighting.get('headlight_scale', lighting['intensity_scale'])
        getattr(m.vis.headlight, name)[:] = previous['headlight'][name] * np.asarray(lighting['color']) * scale
    summary['mujoco_lighting'] = copy.deepcopy(lighting)
    summary['lights'] = copy.deepcopy(config['lights'])
    env.scene_appearance = summary
    return summary
