"""GR00T N1.7 SONIC RGB/state wrapper using native processor decoding."""
from pathlib import Path
import sys
from unittest.mock import patch
from common import EpisodePolicy, resource, seed_torch
from paths import path

# The serialized dataset order: arms precede index-first hands, then gravity.
STATE_GROUPS = [('left_leg', 0, 6), ('right_leg', 6, 12), ('waist', 12, 15),
                ('left_arm', 15, 22), ('right_arm', 22, 29),
                ('left_hand', 29, 36), ('right_hand', 36, 43), ('projected_gravity', 43, 46)]


def make_observation(rgb, state, prompt, language_key='annotation.human.task_description'):
    return {'video': {'ego_view': rgb[None, None]},
            'state': {name: state[None, None, start:end].astype('float32') for name, start, end in STATE_GROUPS},
            'language': {language_key: [[prompt]]}}


def pack_actions(actions):
    import numpy as np
    keys = ('motion_token', 'left_hand_joints', 'right_hand_joints')
    pieces = [np.asarray(actions[key], dtype=np.float32) for key in keys]
    if any(p.ndim != 3 or p.shape[0] != 1 or p.shape[-1] != width for p, width in zip(pieces, (64, 7, 7))):
        raise ValueError('Unexpected native GR00T SONIC action layout')
    return np.concatenate(pieces, axis=-1)[0]


def create_policy(config):
    return GrootPolicy(config)


class GrootPolicy(EpisodePolicy):
    def __init__(self, config):
        sys.path.insert(0, str(path(config, 'source', '/model-source')))
        import torch
        from transformers import AutoConfig, AutoModel, AutoProcessor, Qwen3VLForConditionalGeneration
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processing
        cosmos = str(resource(config, 'cosmos'))
        original_processor = AutoProcessor.from_pretrained
        original_model = AutoModel.from_pretrained
        original_build_processor = processing.build_processor
        def build_local_processor(model_name, transformers_loading_kwargs):
            return original_build_processor(cosmos, {**transformers_loading_kwargs, 'local_files_only': True})
        def strict_model(cls, name, **kwargs):
            model, info = original_model(name, **{**kwargs, 'output_loading_info': True, 'local_files_only': True})
            if any(info.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
                raise ValueError('GR00T checkpoint tensors differ: '+str(info))
            return model
        def architecture_only(cls, name, **kwargs):
            return cls._from_config(AutoConfig.from_pretrained(cosmos, local_files_only=True),
                                    attn_implementation=kwargs.get('attn_implementation', 'sdpa'))
        def local_processor(cls, name, **kwargs):
            local = Path(str(name))
            if not local.is_relative_to(Path(config['checkpoint'])):
                name = cosmos
            return original_processor(name, **{**kwargs, 'local_files_only': True})
        with patch.object(Qwen3VLForConditionalGeneration, 'from_pretrained', classmethod(architecture_only)), \
             patch.object(AutoProcessor, 'from_pretrained', classmethod(local_processor)), \
             patch.object(AutoModel, 'from_pretrained', classmethod(strict_model)), \
             patch.object(processing, 'build_processor', build_local_processor):
            self.model = Gr00tPolicy(embodiment_tag='UNITREE_G1_SONIC', model_path=config['checkpoint'],
                                    device='cuda:0', strict=True)
        modalities = self.model.get_modality_config()
        expected = {name for name, _, _ in STATE_GROUPS}
        if set(modalities['state'].modality_keys) != expected or len(modalities['state'].delta_indices) != 1:
            raise ValueError('GR00T checkpoint state modalities differ from the SONIC contract')
        if modalities['video'].modality_keys != ['ego_view'] or len(modalities['video'].delta_indices) != 1:
            raise ValueError('GR00T requires one current ego-view image')
        if modalities['action'].modality_keys != ['motion_token', 'left_hand_joints', 'right_hand_joints']:
            raise ValueError('GR00T checkpoint action modalities differ')
        if len(modalities['action'].delta_indices) != config['model']['action_horizon']:
            raise ValueError('GR00T checkpoint action horizon differs')
        if self.model.model.action_head.num_inference_timesteps != config['parameters'].get('inference_steps', 4):
            raise ValueError('GR00T checkpoint denoising steps differ')

    def predict(self, observation):
        import torch
        seed_torch(observation['seed'])
        with torch.inference_mode():
            actions, _ = self.model.get_action(make_observation(observation['rgb'], observation['state'],
                                     self.instruction, self.model.language_key))
        return pack_actions(actions)
