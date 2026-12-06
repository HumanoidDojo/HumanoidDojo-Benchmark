"""Appearance replay identity checks using sealed Parquet/state fixtures."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from appearance_randomization import ResetAppearance, PROFILES
from g1_deferred_episode import _sha, build_episode_plan, validate_saved_episode


def dump(path, value):
    from check_g1_deferred_episode import dump as write_fixture
    write_fixture(path, value)


class ResetAppearanceTests(unittest.TestCase):
    def test_material_reconstruction_matches_legacy_float32_rounding(self):
        from g1_scene_appearance import apply_mujoco, MATERIAL_FIELDS, LIGHT_FIELDS, HEADLIGHT_FIELDS
        model = SimpleNamespace(**{k: np.ones((1, 3) if k in LIGHT_FIELDS else (1,), dtype=np.float32)
                                   for k in MATERIAL_FIELDS + LIGHT_FIELDS})
        model.mat_rgba = np.ones((1, 4), dtype=np.float32)
        model.mat_specular[:] = .18
        model.material = lambda name: SimpleNamespace(id=0)
        model.vis = SimpleNamespace(headlight=SimpleNamespace(**{
            k: np.ones(3, dtype=np.float32) for k in HEADLIGHT_FIELDS}))
        env = SimpleNamespace(model=model, scene='FIXTURE', model_appearance_profile='midday')
        config = dict(profile='midday', label='test', scene='FIXTURE', time_of_day='12:00',
            config_sha256='fixture', asset_signature='fixture', materials={'paint': {'roughness': .91}},
            lights={}, mujoco_lighting=dict(color=[1, 1, 1], intensity_scale=1))
        with patch('g1_scene_appearance.profile_config', return_value=config):
            apply_mujoco(env, 'midday')
        # Observed NumPy 1 reconstruction of the real H01 paint material.
        self.assertEqual(model.mat_specular[0].tobytes(), np.float32(0.1226700022816658).tobytes())

    def test_reproducible_selection_and_fixed_profiles(self):
        a, b = ResetAppearance('random', 47), ResetAppearance('random', 47)
        selected = [a.select() for _ in range(200)]
        self.assertEqual(selected, [b.select() for _ in range(200)])
        self.assertEqual(set(selected), set(PROFILES))
        for profile in PROFILES:
            fixed = ResetAppearance(profile, 47)
            self.assertEqual([fixed.select() for _ in range(10)], [profile] * 10)

    def fixture(self, folder, profiles):
        from check_g1_deferred_episode import create_fixture
        raw, stage = create_fixture(folder)
        source = raw / 'meta/scene_recording/source.json'
        manifest = json.loads(source.read_text())
        manifest.update(appearance_profile='original', appearance_policy='random_per_reset',
            appearance_variants={profile: {'model_dimensions': manifest['model_dimensions'],
                'whiteboard_count': 0} for profile in PROFILES})
        dump(source, manifest)
        sha = _sha(source)
        link = raw / 'meta/scene_recording/source_link.json'
        value = json.loads(link.read_text()); value['manifest_sha256'] = sha; dump(link, value)
        sidecar = raw / 'scene_state/episode_000000.jsonl'
        rows = [json.loads(line) for line in sidecar.read_text().splitlines()]
        for row, profile in zip(rows, profiles):
            row['snapshot']['manifest_sha256'] = sha
            if profile is not None:
                row['snapshot']['appearance_profile'] = profile
        sidecar.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        meta = raw / 'meta/deferred_render.json'
        value = json.loads(meta.read_text()); value['manifest_sha256'] = sha
        value['episodes']['0']['sidecar_sha256'] = _sha(sidecar); dump(meta, value)
        return raw, stage

    def test_plan_uses_saved_choice_for_each_of_three_profiles(self):
        for profile in PROFILES:
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as directory:
                raw, stage = self.fixture(Path(directory), [profile] * 2)
                self.assertEqual(validate_saved_episode(raw, 0)['appearance_profile'], profile)
                self.assertEqual(build_episode_plan(raw, 0, stage)['appearance_profile'], profile)

    def test_missing_unknown_and_mid_episode_changes_are_rejected(self):
        for profiles in [[None, None], ['unknown', 'unknown'], ['midday', 'evening']]:
            with self.subTest(profiles=profiles), tempfile.TemporaryDirectory() as directory:
                raw, _ = self.fixture(Path(directory), profiles)
                with self.assertRaisesRegex(ValueError, 'appearance|Appearance'):
                    validate_saved_episode(raw, 0)

    def test_seal_cannot_claim_another_style(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, _ = self.fixture(Path(directory), ['midday'] * 2)
            meta = raw / 'meta/deferred_render.json'; value = json.loads(meta.read_text())
            value['episodes']['0']['appearance_profile'] = 'evening'; dump(meta, value)
            with self.assertRaisesRegex(ValueError, 'Sealed appearance'):
                validate_saved_episode(raw, 0)


if __name__ == '__main__':
    unittest.main()
