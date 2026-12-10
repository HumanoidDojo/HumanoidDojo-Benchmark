"""Run inside the FastWAM image: native processor plus a tiny synthetic model.

This checks adapter loading/preprocessing/decoding; it is not a trained FastWAM
inference or a task-success test. No foundation or trained model is downloaded.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE/'adapters'), '/model-source/src', '/model-source']
import numpy as np
import torch
import hydra.utils
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam_adapter import FastWAMPolicy, PROMPT_TEMPLATE, load_cached_context


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mot = torch.nn.Linear(2, 2)
        self.proprio_encoder = torch.nn.Linear(43, 4)
        self.action_expert = types.SimpleNamespace(action_dim=78)
        self.proprio_dim = 43
        self.device = torch.device('cpu')
        self.torch_dtype = torch.float32
        self.last = None

    def infer_action(self, **kwargs):
        self.last = kwargs
        return {'action': torch.zeros(1, 32, 78)}


class RuntimeChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.checkpoint = self.root/'checkpoint'; self.checkpoint.mkdir()
        self.wan = self.root/'wan'; self.wan.mkdir(); (self.wan/'Wan2.2_VAE.pth').write_bytes(b'fixture only')
        self.cache = self.root/'text'; self.cache.mkdir()
        register_default_resolvers()
        with initialize_config_dir(version_base='1.3', config_dir='/model-source/configs'):
            cfg = compose(config_name='train', overrides=['task=custom_1cam_1e-4', 'output_dir=/tmp/fixture'])
        cfg.model.tokenizer_max_len = 8
        cfg.model.video_dit_config.text_dim = 4
        OmegaConf.save(cfg, self.checkpoint/'config.yaml')
        stats = {'state': {'default': {'global_min': [-1.]*43, 'global_max': [1.]*43}}, 'action': {}}
        for key, width in [('motion_token', 64), ('left_hand_joints', 7), ('right_hand_joints', 7)]:
            stats['action'][key] = {'global_min': list(np.arange(width, dtype=float)),
                                    'global_max': list(np.arange(width, dtype=float)+2)}
        (self.checkpoint/'dataset_stats.json').write_text(json.dumps(stats))
        self.model = TinyModel()
        with torch.no_grad():
            self.model.mot.weight.fill_(.75)
        torch.save({'mot': self.model.mot.state_dict(), 'proprio_encoder': self.model.proprio_encoder.state_dict()},
                   self.checkpoint/'step_000001.pt')
        self.prompt = PROMPT_TEMPLATE.format(task='fixture task')
        self.context = torch.ones(8, 4)*9
        torch.save({'context': self.context, 'mask': torch.tensor([1, 1, 1, 0, 0, 0, 0, 0])}, self.cache_file())

    def tearDown(self):
        self.temp.cleanup()

    def cache_file(self):
        key = hashlib.sha256(self.prompt.encode()).hexdigest()
        return self.cache/f'{key}.t5_len8.wan22ti2v5b.pt'

    def construct(self):
        spec = json.loads((HERE/'models.json').read_text())['FastWAM']
        real_instantiate = hydra.utils.instantiate
        def instantiate(cfg, **kwargs):
            if cfg._target_ == 'fastwam.runtime.create_fastwam':
                self.assertFalse(cfg.load_text_encoder)
                self.assertTrue(cfg.skip_dit_load_from_pretrain)
                self.assertFalse(cfg.redirect_common_files)
                self.assertIsNone(cfg.action_dit_pretrained_path)
                self.assertEqual(cfg.model_id, str(self.wan))
                return TinyModel()
            return real_instantiate(cfg, **kwargs)
        with patch('hydra.utils.instantiate', side_effect=instantiate), \
             patch('fastwam_adapter.resource', side_effect=lambda cfg, key: {'wan': self.wan, 'text_cache': self.cache}[key]):
            return FastWAMPolicy(dict(checkpoint=str(self.checkpoint), parameters=spec['parameters'], model=spec))

    def test_native_processor_strict_loader_and_complete_prediction_path(self):
        policy = self.construct()
        self.assertTrue(torch.equal(policy.model.mot.weight, self.model.mot.weight))
        policy.reset({'instruction': 'fixture task'})
        state = np.linspace(-.5, .5, 43, dtype=np.float32)
        result = policy.predict(dict(rgb=np.zeros((480, 640, 3), np.uint8), state=state, seed=123))
        self.assertEqual(result.shape, (160, 78))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(result[0, :64], np.arange(64)+1)
        np.testing.assert_array_equal(result[0, 64:71], [1, 2, 3, 4, 5, 6, 7])
        np.testing.assert_array_equal(result[0, 71:], [1, 2, 3, 4, 5, 6, 7])
        raw = policy.model.last
        self.assertEqual(tuple(raw['input_image'].shape), (1, 3, 224, 224))
        self.assertTrue((raw['input_image'] == -1).all())
        np.testing.assert_allclose(raw['proprio'].numpy()[0], state)
        self.assertEqual(raw['seed'], 123)
        self.assertEqual(raw['num_inference_steps'], 10)
        self.assertTrue((raw['context'][:, 3:] == 0).all())
        self.assertTrue(raw['context_mask'].all())
        policy.close(); self.assertIsNone(policy.model)

    def test_strict_loader_rejects_missing_mot_tensors(self):
        torch.save({'mot': {}, 'proprio_encoder': self.model.proprio_encoder.state_dict()},
                   self.checkpoint/'step_000001.pt')
        with self.assertRaisesRegex(RuntimeError, 'Missing key'):
            self.construct()

    def test_absent_proprio_weights_are_not_randomly_initialized(self):
        torch.save({'mot': self.model.mot.state_dict()}, self.checkpoint/'step_000001.pt')
        with self.assertRaisesRegex(ValueError, 'proprio_encoder'):
            self.construct()

    def test_cached_context_must_match_current_task_and_have_prefix_mask(self):
        with self.assertRaisesRegex(ValueError, 'exact task prompt'):
            load_cached_context(self.cache, 'other task', 8, 4)
        torch.save({'context': self.context, 'mask': torch.tensor([1, 0, 1, 0, 0, 0, 0, 0])}, self.cache_file())
        with self.assertRaisesRegex(ValueError, 'nonempty prefix'):
            load_cached_context(self.cache, self.prompt, 8, 4)

    def test_cached_padding_is_zeroed_in_native_serving_format(self):
        context, mask = load_cached_context(self.cache, self.prompt, 8, 4)
        self.assertEqual(tuple(context.shape), (1, 8, 4))
        self.assertTrue((context[:, :3] == 9).all())
        self.assertTrue((context[:, 3:] == 0).all())
        self.assertTrue(mask.all())
        self.assertTrue((self.context == 9).all())


if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise RuntimeError('Run this check with --gpus device=0 to check CUDA availability too')
    unittest.main(verbosity=2)
