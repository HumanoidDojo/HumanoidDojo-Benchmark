"""Xiaomi XR1 SONIC80 loader; native quantile state and per-step action stats."""
import json
import importlib.util
from pathlib import Path
import shutil
import sys
from common import EpisodePolicy, resource, seed_torch, replace_once
from paths import path, scratch


def create_policy(config):
    return XiaomiPolicy(config)


class XiaomiPolicy(EpisodePolicy):
    def __init__(self, config):
        source = scratch(config, 'xiaomi-source')
        shutil.copytree(path(config, 'source', '/model-source'), source)
        qwen = str(resource(config, 'qwen'))
        for rel in ('mibot/models/VLA/XR1.py', 'mibot/data/collate/custom_collate.py'):
            replace_once(source/rel, '"Qwen/Qwen3-VL-4B-Instruct"', repr(qwen))
        # SDPA is the native alternative for single, unpacked inference requests.
        replace_once(source/'mibot/models/VLA/XR1.py', 'attn_implementation="flash_attention_2"', 'attn_implementation="sdpa"')
        sys.path.insert(0, str(source))
        import numpy as np
        import torch
        from mibot.models import MIMODEL
        # Import the serving collator directly; importing mibot.data also loads
        # unrelated video dataset/training modules and their decoders.
        module_spec = importlib.util.spec_from_file_location('xiaomi_eval_collate', source/'mibot/data/collate/custom_collate.py')
        collate_module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(collate_module)
        from mibot.utils.sonic import validate_stats_sonic
        from mibot.utils.io import validate_quantiles
        checkpoint = Path(config['checkpoint'])
        model_config = json.loads((checkpoint/'model-config.json').read_text())
        parameters = model_config['params']['model']
        if (parameters.get('action_dim'), parameters.get('state_dim'), parameters.get('action_length')) != (80, 60, 30):
            raise ValueError('XiaomiXR1 requires the fine-tuned SONIC80/60/30 architecture')
        model_config['params']['pretrained'] = str(checkpoint/'model_states.pt')
        self.runner = MIMODEL.build(model_config)
        self.runner.model = MIMODEL.build(parameters)
        weights = torch.load(checkpoint/'model_states.pt', map_location='cpu', mmap=True, weights_only=True)
        self.runner.load_state_dict(weights['module'], strict=True, assign=True)
        del weights
        self.runner = self.runner.cuda().eval().requires_grad_(False)
        self.model = self.runner.model
        self.processor = collate_module.CustomCollate().processor
        data = json.loads((checkpoint/'normalization.json').read_text())
        data = data.get('train_datasets', data)
        self.mean, self.std = validate_stats_sonic(data['mean'], data['std'], 30)
        self.q01, self.q99 = validate_quantiles(data['q01'], data['q99'])
        if not all(np.isfinite(x).all() for x in (self.mean, self.std, self.q01, self.q99)) or (self.std < 0).any():
            raise ValueError('Invalid XiaomiXR1 normalization')

    def predict(self, observation):
        import torch
        from PIL import Image
        from mibot.utils.sonic import compose_state_sonic, build_action_mask_sonic
        from mibot.utils.io import normalize_quantile, resize_image
        seed_torch(observation['seed'])
        state = normalize_quantile(compose_state_sonic(observation['state']), self.q01, self.q99)
        messages = [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'The following observations are captured from multiple views.\n# Ego View\n'},
            {'type': 'image', 'image': resize_image(Image.fromarray(observation['rgb']), factor=32, max_pixels=160000)},
            {'type': 'text', 'text': '\nGenerate robot actions for the task:\n'+self.instruction+' /no_cot'}]},
            {'role': 'assistant', 'content': [{'type': 'text', 'text': '<cot></cot>'}]}]
        inputs = dict(self.processor.apply_chat_template(messages, tokenize=True, return_dict=True,
                                                        return_tensors='pt', do_resize=False))
        inputs.update(state=torch.from_numpy(state).unsqueeze(0), action=torch.zeros(1, 30, 80),
                      action_mask=torch.from_numpy(build_action_mask_sonic(30)).unsqueeze(0), prefix_length=0)
        inputs = {k: v.cuda() if torch.is_tensor(v) else v for k, v in inputs.items()}
        with torch.inference_mode():
            actions = self.model.generate(inputs).detach().float().cpu().numpy()[0]
        return (actions*(self.std+1e-6)+self.mean)[:, :78]

    def close(self):
        self.runner = self.model = None
