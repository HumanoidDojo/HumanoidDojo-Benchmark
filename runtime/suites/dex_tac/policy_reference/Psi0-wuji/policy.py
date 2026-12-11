"""Trained Wuji104 policy with official test-time RTC for non-RTC checkpoints."""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from rtc_timing import INITIAL_DELAY, DELAY_BUFFER_SIZE, RTC_PROFILE
import numpy as np
from common import CODE, HERE, TASKS, atomic_npz, write_json, validate_observation


class DexPolicy:
    def __init__(self, model_dir, task, device='cuda:0'):
        sys.path.insert(0, str(CODE))
        import torch
        from psi.config.model_psi0 import Psi0ModelConfig
        from psi.config.wuji20 import Wuji20ActionStateTransform
        from psi.config.transform import Psi0ModelTransform
        from psi.models.psi0 import Psi0Model
        from torchvision.transforms import v2
        self.torch = torch
        self.device = device
        self.model_dir = Path(model_dir)
        self.prompt = TASKS[task]['prompt']
        cfg = json.loads((self.model_dir / 'run_config.json').read_text())
        mc = Psi0ModelConfig.model_validate(dict(cfg['model'], model_name_or_path=str(HERE/'processor')))
        self.tactile = mc.use_tactile
        if self.tactile:
            from psi.config.tactile import TactileContract
            self.contract=TactileContract(self.model_dir/'tactile_contract.json')
        if (mc.action_dim, mc.odim, mc.action_chunk_size, mc.n_cams) != (104, 72, 64, 1):
            raise ValueError('Checkpoint is not single-view Wuji104/state72/horizon64')
        if mc.rtc or mc.eval_diffusion_steps != 8:
            raise ValueError('Expected the trained non-RTC model with 8 flow steps')
        fc = dict(cfg['data']['transform']['field'])
        fc['stat_path'] = str(self.model_dir / 'stats.json')
        self.field = Wuji20ActionStateTransform.model_validate(fc)
        for key in ('action_min', 'action_max', 'state_min', 'state_max'):
            np.testing.assert_array_equal(getattr(self.field, key), cfg['data']['transform']['field'][key])
        mt = Psi0ModelTransform.model_validate(cfg['data']['transform']['model'])
        self.image_transform = v2.Compose([mt.resize(), mt.center_crop()])
        torch.manual_seed(cfg['seed'])
        self.model = Psi0Model.from_pretrained(self.model_dir, 40000, SimpleNamespace(model=mc), device)
        self.model.to(device).eval().requires_grad_(False)
        cache = torch.load(self.model_dir / 'clip.pt', map_location='cpu', weights_only=True)
        self.pooled = cache[self.prompt.lower()].reshape(1, 768).to(device)
        self.steps = mc.eval_diffusion_steps

    def infer(self, rgb, state, tactile=None, previous=None, inference_delay=INITIAL_DELAY, previous_shift=0):
        from PIL import Image
        state = validate_observation(rgb, state)
        # Use the training Wuji transform, including its 1e-8 constant-dimension rule.
        # The generic SONIC normalize_state_func has a different threshold.
        batch = self.field({'states': state.copy(), 'actions': np.zeros((1, 104), np.float32)}, no_aug=True)
        states = self.torch.from_numpy(batch['states'][None, None]).to(self.device)
        image = self.image_transform(Image.fromarray(rgb))
        extra={}
        if self.tactile:
            if tactile is None:raise ValueError('Real synchronized TacMap required')
            tac,present=self.contract.normalize(tactile,np.ones(2,dtype=bool))
            extra=dict(tactile=self.torch.from_numpy(tac[None]).to(self.device), tactile_present=self.torch.from_numpy(present[None]).to(self.device))
        if previous is not None:
            previous = np.asarray(previous, dtype=np.float32)
            if previous.shape != (64, 104) or not np.isfinite(previous).all():
                raise ValueError('RTC previous chunk must be finite [64,104]')
            prev = self.field({'states': state.copy(), 'actions': previous.copy()}, no_aug=True)['actions']
            if not 0 <= previous_shift < 64:
                raise ValueError('RTC previous chunk exhausted')
            prev = np.concatenate((prev[previous_shift:], np.zeros((previous_shift, 104), np.float32)))
            extra.update(prev_actions=self.torch.from_numpy(prev[None]).to(self.device),
                         inference_delay=int(inference_delay), execution_horizon=int(previous_shift), guidance_alpha=0.9)
        # The official test-time guidance computes a VJP with respect to noisy
        # actions. inference_mode would prohibit that; weights stay frozen.
        with self.torch.no_grad():
            predict = self.model.predict_action if previous is None else self.model.predict_action_with_rtc_flow
            normalized = predict(
                observations=[[image]], states=states, instructions=[self.prompt.lower()],
                num_inference_steps=self.steps, traj2ds=None, pooled_projections=self.pooled, **extra)
        action = np.asarray(self.field.denormalize(normalized.float().cpu().numpy()[0]), dtype=np.float32)
        if action.shape != (64, 104) or not np.isfinite(action).all():
            raise ValueError('Invalid Psi0 action chunk')
        return action


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--run', type=Path)
    p.add_argument('--input', type=Path, help='Offline NPZ containing rgb and state')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if bool(a.run) == bool(a.input):
        p.error('Choose --run or --input')
    if a.input and not a.output:
        p.error('--input requires --output')
    policy = DexPolicy(a.model_dir, a.task, a.device)
    if a.input:
        with np.load(a.input, allow_pickle=False) as z:
            rgb, state = z['rgb'].copy(), z['state'].copy()
            tactile=z['tactile'].copy() if 'tactile' in z else None
        timings = []
        for _ in range(3):
            t = time.monotonic(); action = policy.infer(rgb, state, tactile); timings.append(time.monotonic()-t)
        atomic_npz(a.output, action=action, inference_seconds=np.array(timings))
        print(json.dumps(dict(shape=list(action.shape), finite=True, inference_seconds=timings)), flush=True)
        return
    write_json(a.run/'policy_ready.json', dict(model=str(a.model_dir), step=40000, action_dim=104,
        state_dim=72, horizon=64, policy_hz=30, flow_steps=8, rtc=True,
        rtc_mode='test_time', execution_horizon='actual_executed_actions', initial_delay=INITIAL_DELAY,
        delay_buffer_size=DELAY_BUFFER_SIZE, rtc_profile=RTC_PROFILE, prompt=policy.prompt))
    last = None
    stamp = None
    seeded_epoch = None
    while not (a.run/'stop').exists():
        path = a.run/'observation.npz'
        if not path.exists():
            time.sleep(.01); continue
        current_stamp = path.stat().st_mtime_ns
        if current_stamp == stamp:
            time.sleep(.002); continue
        with np.load(path, allow_pickle=False) as z:
            ident, epoch, frame = int(z['request_id']), str(z['epoch']), int(z['frame'])
            seed = int(z['seed']) if 'seed' in z else None
            rgb, state = z['rgb'].copy(), z['state'].copy()
            tactile=z['tactile'].copy() if 'tactile' in z else None
            previous=z['previous'].copy() if 'previous' in z else None
            delay=int(z['inference_delay']) if 'inference_delay' in z else INITIAL_DELAY
            shift=int(z['previous_shift']) if 'previous_shift' in z else 0
            z_camera_s=float(z['camera_s']) if 'camera_s' in z else 0.
        key = (epoch, ident)
        stamp = current_stamp
        if key == last:
            time.sleep(.005); continue
        if ident < 0:
            warm = policy.infer(rgb, state, tactile)
            policy.infer(rgb, state, tactile, previous=warm, previous_shift=15)
            print('Warmed normal and test-time RTC paths before control start.', flush=True)
            last = key
            continue
        started = time.monotonic()
        if epoch != seeded_epoch:
            if seed is None:raise ValueError('Live trial requires an explicit seed')
            from trial_plan import seed_generators
            seed_generators(seed,policy.torch)
            seeded_epoch = epoch
            print(json.dumps(dict(event='trial_seed',epoch=epoch,seed=seed)),flush=True)
        action = policy.infer(rgb, state, tactile, previous=previous, inference_delay=delay, previous_shift=shift)
        elapsed = time.monotonic()-started
        atomic_npz(a.run/'prediction.npz', request_id=ident, epoch=epoch, frame=frame,
                   action=action, inference_s=elapsed, camera_s=float(z_camera_s))
        print(json.dumps(dict(epoch=epoch, request_id=ident, frame=frame, inference_s=elapsed,
            rtc=previous is not None, previous_shift=shift, execution_horizon=shift if previous is not None else None, inference_delay=delay,rtc_profile=RTC_PROFILE)), flush=True)
        last = key


if __name__ == '__main__':
    try:main()
    except KeyboardInterrupt:print('Dex policy stopped.',flush=True)
