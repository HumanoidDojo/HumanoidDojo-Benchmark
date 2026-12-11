"""Wuji20 absolute joint targets: SONIC64, left20, right20; 72D proprioception."""
import numpy as np
import torch
from psi.config.transform_psi0_sonic import SonicActionStateTransform

class Wuji20ActionStateTransform(SonicActionStateTransform):
    def __call__(self, data, **kwargs):
        raw = np.asarray(data['actions'], dtype=np.float32)
        assert raw.shape[-1] == 104 and data['states'].shape[-1] == 72
        assert np.isfinite(raw).all() and np.isfinite(data['states']).all()
        low, high = np.asarray(self.action_min), np.asarray(self.action_max)
        span = high - low
        live = span > 1e-8
        normalized = (raw - low) / np.where(live, span, 1.0) * 2 - 1
        data['raw_actions'] = raw
        data['actions'] = np.where(live, np.clip(normalized, -1, 1), 0).astype(np.float32)
        if self.normalize_state:
            low, high = np.asarray(self.state_min), np.asarray(self.state_max)
            span = high - low
            live = span > 1e-8
            norm = (data['states'] - low) / np.where(live, span, 1.0) * 2 - 1
            data['states'] = np.where(live, np.clip(norm, -1, 1), 0).astype(np.float32)
        return data

    def denormalize_L1_action_err(self, error, dataset_name=None):
        span = np.asarray(self.action_max) - np.asarray(self.action_min)
        if torch.is_tensor(error):
            span = torch.as_tensor(span, dtype=error.dtype, device=error.device)
        result = error * span * 0.5
        if dataset_name is None:
            return result
        avg = result.mean(0)
        return {dataset_name[0]: {'action.latent_sonic': avg[:64],
                                 'action.left_wuji20': avg[64:84],
                                 'action.right_wuji20': avg[84:104]}}
