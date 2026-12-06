"""XR-1 inference using the checkpoint's own configuration and normalization."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import socket
import struct
import sys
import time
from unittest.mock import patch

sys.path.insert(0, '/xr/source')
import numpy as np
import torch
import draccus
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import PaliGemmaConfig, PaliGemmaForConditionalGeneration
from lerobot.common.policies.xr1.configuration_xr1_stage2 import Xr1Stage2Config
from lerobot.common.policies.xr1.modeling_xr1_stage2 import Xr1Stage2Policy

CHECKPOINT = Path('/checkpoint/pretrained_model')
FEATURES = json.loads(Path('/checkpoint/data_features.json').read_text())


def build(load_weights=True):
    sys.path[:0] = ['/xr', '/xr/source', str(Path(__file__).parent)]
    os.chdir('/xr/source')
    import office_xr_builder as builder
    builder.ROOT=Path('/xr'); builder.TOKENIZER=Path('/xr/pretrained/paligemma-3b-pt-224')
    policy, report=builder.build_policy(CHECKPOINT, load_weights=load_weights)
    policy.requires_grad_(False).eval()
    report.update(horizon=30, state_dimensions=46, action_dimensions=78,
                  formal_builder=True, padded_batch_size=8)
    return policy, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-env', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, report = build(load_weights=not args.check_env)
    if args.check_env:
        print(json.dumps(report)); return
    model.to('cuda')
    norm = FEATURES['normalization']
    means = {k: np.asarray(v['mean'], dtype=np.float32) for k, v in norm.items()}
    stds = {k: np.asarray(v['std'], dtype=np.float32) for k, v in norm.items()}
    assert all(np.isfinite(v).all() for v in [*means.values(), *stds.values()])
    assert all((v > 0).all() for v in stds.values())
    generator = torch.Generator(device='cuda')
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind('/exchange/policy.sock'); server.listen(1)
    report.update(status='ready', gpu=torch.cuda.get_device_name(0), dtype=str(next(model.parameters()).dtype))
    Path('/exchange/policy-ready.json').write_text(json.dumps(report, indent=2) + '\n')
    print('XR-1 policy ready', flush=True)
    connection, _ = server.accept()
    stream = connection.makefile('rb')
    size = stream.read(2); assert len(size) == 2
    prompt = stream.read(struct.unpack('<H', size)[0]).decode('utf-8')
    calls = 0
    with Path('/exchange/policy-timings.jsonl').open('w') as timings, torch.inference_mode():
        while header := stream.read(8):
            assert len(header) == 8
            seed, = struct.unpack('<Q', header)
            body = stream.read(46*4 + 480*640*3)
            assert len(body) == 46*4 + 480*640*3
            state = np.frombuffer(body[:46*4], dtype='<f4').copy()
            rgb = np.frombuffer(body[46*4:], dtype=np.uint8).reshape(480,640,3).copy()
            assert np.isfinite(state).all()
            generator.manual_seed(seed)
            observation = {'task': [prompt]*8,
                           'observation.state': torch.from_numpy(((state-means['state'])/stds['state'])[None]).repeat(8,1).to('cuda'),
                           'observation.images.image_0': torch.from_numpy(rgb.transpose(2,0,1)[None]).repeat(8,1,1,1).to('cuda').float()/255}
            noise = torch.cat([torch.randn(1,30,78, device='cuda', generator=generator.manual_seed(seed)) for _ in range(8)])
            torch.cuda.synchronize(); start = time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr):
                model.reset(action_horizon=30, ensemble=False)
                queue = model.select_action(observation, action_horizon=30, noise=noise)
                normalized = torch.stack(list(queue)).transpose(0,1).float().cpu().numpy()[0]
            values = np.asarray(normalized*stds['action']+means['action'], dtype='<f4')
            assert values.shape == (30,78) and np.isfinite(values).all()
            torch.cuda.synchronize()
            connection.sendall(values.tobytes()); calls += 1
            timings.write(json.dumps({'call': calls, 'seed': seed, 'seconds': time.perf_counter()-start})+'\n'); timings.flush()
    report.update(calls=calls, peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    Path('/exchange/policy-complete.json').write_text(json.dumps(report, indent=2)+'\n')
    stream.close(); connection.close(); server.close()
    print(f'XR-1 finished after {calls} calls', flush=True)


if __name__ == '__main__':
    main()
