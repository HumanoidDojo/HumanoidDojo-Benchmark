"""Episode-boundary appearance selection and immutable render descriptions."""
import copy
import random

PROFILES = ('original', 'midday', 'evening')


class ResetAppearance:
    def __init__(self, requested, seed=None):
        self.requested = requested
        self.random = requested == 'random'
        self.rng = random.Random(None if seed is None else f'appearance:{seed}')
        self.current = self.rng.choice(PROFILES) if self.random else requested
        self.first = True
        self.reset_index = -1

    def select(self):
        if not self.first and self.random:
            self.current = self.rng.choice(PROFILES)
        self.first = False
        self.reset_index += 1
        return self.current

    def compile_variants(self, env):
        if not self.random:
            return
        from g1_humanoidbench_camera_mounts import attach_camera_mounts
        from g1_scene_appearance import apply_mujoco
        from g1_scene_recording import model_dimensions, model_fingerprint
        variants = {}
        for profile in PROFILES:
            attach_camera_mounts(env, appearance_profile=profile)
            appearance = apply_mujoco(env, profile)
            variants[profile] = dict(model_dimensions=model_dimensions(env.model),
                model_fingerprint=model_fingerprint(env.model), whiteboard_count=len(env.whiteboard.erased),
                scene_appearance=copy.deepcopy(appearance))
        # State transport IDs and degrees of freedom must be interchangeable;
        # textures and UV meshes may have different compile-time dimensions.
        common = ('nq', 'nv', 'nu', 'nbody', 'njnt', 'ngeom', 'nflex', 'nflexvert', 'nflexelem')
        first = variants[PROFILES[0]]
        for variant in variants.values():
            if (any(variant['model_dimensions'][key] != first['model_dimensions'][key] for key in common)
                    or variant['whiteboard_count'] != first['whiteboard_count']):
                raise ValueError('Appearance profiles changed scene state topology')
        attach_camera_mounts(env, appearance_profile=self.current)
        apply_mujoco(env, self.current)
        env.appearance_variants = variants
        env.appearance_policy = 'random_per_reset'


def snapshot_profile(manifest, snapshot):
    """Resolve an episode's appearance without ever guessing a missing choice."""
    from g1_scene_appearance import PROFILE_ALIASES
    fixed = manifest.get('scene_appearance', {}).get('profile', manifest.get('appearance_profile', 'original'))
    fixed = PROFILE_ALIASES.get(fixed, fixed)
    profile = snapshot.get('appearance_profile', fixed)
    if manifest.get('appearance_policy') == 'random_per_reset':
        if 'appearance_profile' not in snapshot or profile not in manifest.get('appearance_variants', {}):
            raise ValueError('Random appearance snapshot lacks a declared profile')
    elif profile != fixed:
        raise ValueError('Snapshot appearance differs from fixed recording profile')
    return profile
