"""Observe real optimizer updates without replacing their implementation."""
import functools
import json
import os
from pathlib import Path


def install():
    import torch
    classes = [torch.optim.AdamW, torch.optim.Adam]
    try:
        from deepspeed.ops.adam import FusedAdam, DeepSpeedCPUAdam
        classes += [FusedAdam, DeepSpeedCPUAdam]
    except ImportError:
        pass
    output = Path('/output') / ('optimizer-audit-rank-' + os.environ.get('RANK', '0') + '.json')
    events = []
    for cls in classes:
        original = cls.step
        if getattr(original, '_dojo_audited', False):
            continue

        def wrap(step, label):
            @functools.wraps(step)
            def measured(self, *args, **kwargs):
                selected, before = None, None
                for group in self.param_groups:
                    for parameter in group['params']:
                        if parameter.grad is not None and parameter.numel():
                            sample = parameter.grad.detach().reshape(-1)[:4096]
                            if not torch.isfinite(sample).all():
                                raise FloatingPointError('Nonfinite sampled optimizer gradient')
                            if torch.count_nonzero(sample):
                                selected = parameter
                                before = parameter.detach().reshape(-1)[:4096].float().cpu().clone()
                                break
                    if selected is not None:
                        break
                result = step(self, *args, **kwargs)
                delta = None
                if selected is not None:
                    delta = float((selected.detach().reshape(-1)[:4096].float().cpu() - before).abs().max())
                events.append({'optimizer': label, 'sampled_parameter_max_delta': delta})
                output.write_text(json.dumps({'events': events, 'any_parameter_changed':
                    any((r['sampled_parameter_max_delta'] or 0) > 0 for r in events)}, indent=2) + '\n')
                return result
            measured._dojo_audited = True
            return measured
        cls.step = wrap(original, cls.__name__)
