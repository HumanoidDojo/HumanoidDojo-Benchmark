"""Installation and custom-config contracts without local machine fixtures."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from configuration import configure, init_adapter
from evaluate import model_config


class PortableSetupTests(unittest.TestCase):
    def fixture(self, root):
        reference, bundle = root/'reference', root/'delivery/bundle'
        for path in [reference/'runtime/xr1-741/deployment/config.json',
                     reference/'runtime/xr1-741/active/releases/outcome_compact_v2_20261202/collect_trial.py',
                     reference/'runtime/xr1-741/active/releases/outcome_compact_v2_20261202/figure_renderer_optimized.py',
                     *[bundle/p for p in ('assets-manifest.json', 'task-numbering.json',
                         'resources/scene-files.json', 'scene-archive.json', 'resources/full40.tar.zst')]]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{}')
        python = root/'env/bin/python'
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        return dict(reference_runtime=reference, scene_bundle=bundle.parent,
                    workspace=root/'output', isaac_python=python)

    def test_configure_accepts_delivery_and_preserves_venv_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = self.fixture(root)
            result = configure(root/'local.json', **inputs)
            self.assertEqual(result['scene_bundle'], str(root/'delivery/bundle'))
            self.assertEqual(result['isaac_python'], str(root/'env/bin/python'))
            self.assertEqual(json.loads((root/'local.json').read_text())['schema'],
                             'humanoiddojo-eval-local-v1')

    def test_incomplete_install_is_rejected_before_configuration_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = self.fixture(root)
            (root/'delivery/bundle/resources/full40.tar.zst').unlink()
            with self.assertRaisesRegex(ValueError, 'Install the XR1 runtime'):
                configure(root/'local.json', **inputs)
            self.assertFalse((root/'local.json').exists())

    def test_workspace_must_not_overwrite_source_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = self.fixture(root)
            inputs['workspace'] = inputs['reference_runtime']/'output'
            with self.assertRaisesRegex(ValueError, 'disjoint'):
                configure(root/'local.json', **inputs)

    def test_generated_preset_uses_open_display_name_and_real_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'adapter'
            init_adapter(output, 'UnregisteredCustomPolicy', 'XR1')
            model = model_config(argparse.Namespace(model_config=output/'model.json',
                                                    policy_image=None, resource=[]))
            self.assertEqual(model['name'], 'UnregisteredCustomPolicy')
            self.assertEqual(model['factory'], 'xr1:create_policy')
            self.assertEqual(model['checkpoint_format'], 'XR1')
            with self.assertRaisesRegex(ValueError, 'already exists'):
                init_adapter(output, 'Replacement', 'XR1')

    def test_new_architecture_template_resolves_adapter_relative_to_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'adapter'
            init_adapter(output, 'NewArchitecture')
            model = model_config(argparse.Namespace(model_config=output/'model.json',
                                                    policy_image=None, resource=[]))
            self.assertEqual(model['adapter_dir'], str(output))
            self.assertNotIn('checkpoint_format', model)
            self.assertIn('NotImplementedError', (output/'new_model.py').read_text())

    def test_build_recipes_cover_every_registered_image_in_dependency_order(self):
        spec = importlib.util.spec_from_file_location('evaluation_build', HERE/'runtime/build.py')
        build = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build)
        models = json.loads((HERE/'models.json').read_text())
        commands = build.commands('all')
        tags = [command[command.index('-t')+1] for command in commands]
        self.assertTrue({m['image'] for m in models.values()}.issubset(set(tags)))
        self.assertLess(tags.index(models['GR00T']['image']), tags.index(models['Psi0']['image']))
        for command in commands:
            self.assertTrue(Path(command[command.index('-f')+1]).is_file())


if __name__ == '__main__':
    unittest.main()
