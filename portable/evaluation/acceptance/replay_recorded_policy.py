"""Replay every losslessly retained policy input, once, in original order.

This tool talks to an already isolated native worker. It does not reconstruct
observations from a video, reset between requests, or change policy math.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from core import read, write, sha
from policy_api import PolicyClient


def audit_inputs(simulation, expected_calls=None):
    import numpy as np
    from PIL import Image
    simulation = Path(simulation)
    trajectory = simulation/'trajectory'
    with np.load(trajectory/'policy-requests.npz', allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    count = len(arrays['seed'])
    if expected_calls is not None and count != expected_calls:
        raise ValueError('Recorded policy call count differs')
    if arrays['state'].dtype != np.float32 or arrays['state'].shape[0] != count or not np.isfinite(arrays['state']).all():
        raise ValueError('Recorded state stream is invalid')
    if arrays['seed'].dtype != np.int64 or arrays['seed'].shape != (count,):
        raise ValueError('Recorded seed stream is invalid')
    if arrays['actions'].dtype != np.float32 or arrays['actions'].ndim != 3 or arrays['actions'].shape[0] != count or arrays['actions'].shape[2] != 78 or not np.isfinite(arrays['actions']).all():
        raise ValueError('Recorded action stream is invalid')
    scored = np.arange(count, dtype=np.int64)*100
    if not np.array_equal(arrays['scored_step'], scored) or not np.array_equal(arrays['global_step'], scored+1000):
        raise ValueError('Policy order does not retain original 5 Hz cadence after 2 second stance')
    names = sorted(p.name for p in (simulation/'observations').glob('*.png'))
    if names != [f'{i:06d}.png' for i in range(count)]:
        raise ValueError('Lossless input PNG sequence has a gap or extra frame')
    rows = []
    for index in range(count):
        file = simulation/'observations'/f'{index:06d}.png'
        with Image.open(file) as image:
            # Do not convert colors or resize: mode and dimensions are evidence.
            if image.mode != 'RGB' or image.size != (640, 480) or image.format != 'PNG':
                raise ValueError('Recorded RGB format differs at '+str(index))
            rgb = np.asarray(image)
        if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
            raise ValueError('Recorded RGB array differs at '+str(index))
        rows.append(dict(sequence=index, png_sha256=sha(file),
            rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
            state_sha256=hashlib.sha256(arrays['state'][index].tobytes()).hexdigest(),
            seed=int(arrays['seed'][index]), scored_step=int(arrays['scored_step'][index])))
    with np.load(trajectory/'first-policy-input-output.npz', allow_pickle=False) as first:
        with Image.open(simulation/'observations/000000.png') as image:
            rgb0 = np.asarray(image)
        first_checks = dict(rgb=np.array_equal(rgb0, first['rgb']),
            state=np.array_equal(arrays['state'][0], first['state']),
            seed=np.array_equal(arrays['seed'][0], first['seed']),
            actions=np.array_equal(arrays['actions'][0], first['actions']))
    if not all(first_checks.values()):
        raise ValueError('First independently retained NPZ packet differs from stream')
    manifest = read(simulation/'episode_manifest.json')
    expected_seeds = np.random.default_rng(manifest['seed']).integers(0, 2**63, size=count, dtype=np.int64)
    if not np.array_equal(arrays['seed'], expected_seeds):
        raise ValueError('Recorded seeds differ from the original ordered episode RNG stream')
    report = dict(schema='humanoiddojo-lossless-policy-input-sequence-v1', status='passed',
        calls=count, state_shape=list(arrays['state'].shape), action_shape=list(arrays['actions'].shape),
        rgb_shape=[480, 640, 3], rgb_dtype='uint8', state_dtype='float32', seed_dtype='int64',
        rgb_codec='PNG; decoded directly in RGB mode; no conversion, resize, or video reconstruction',
        policy_hz=5, physics_hz=500, first_scored_global_step=1000,
        first_packet_matches=first_checks, episode_seed_stream_exact=True,
        instruction=manifest['policy_prompt'],
        requests_npz_sha256=sha(trajectory/'policy-requests.npz'),
        first_packet_npz_sha256=sha(trajectory/'first-policy-input-output.npz'),
        packet_wire_bytes_retained=False,
        scope='Exact semantic RGB/state/seed arrays captured at each native inference; original serialized wire bytes were not captured',
        rows=rows)
    encoded = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    report['ordered_input_sequence_sha256'] = hashlib.sha256(encoded).hexdigest()
    return report, arrays


def replay(simulation, socket, output, expected_calls=None):
    import numpy as np
    from PIL import Image
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    audit, arrays = audit_inputs(simulation, expected_calls)
    write(output/'input-audit.json', audit)
    values = np.empty_like(arrays['actions'])
    client = PolicyClient(str(socket), audit['instruction'],
                          dict(action_horizon=arrays['actions'].shape[1]), 600)
    started = time.monotonic()
    try:
        for index in range(audit['calls']):
            with Image.open(Path(simulation)/'observations'/f'{index:06d}.png') as image:
                rgb = np.asarray(image)
            values[index] = client(rgb, arrays['state'][index], int(arrays['seed'][index]))
            if index % 25 == 0 or index+1 == audit['calls']:
                write(output/'progress.json', dict(completed=index+1, total=audit['calls'],
                    seconds=time.monotonic()-started))
    finally:
        client.close()
    np.save(output/'actions.npy', values)
    from acceptance.compare_closed_loop import array_difference
    comparison = array_difference(arrays['actions'], values)
    per_call = [array_difference(arrays['actions'][i], values[i]) for i in range(len(values))]
    report = dict(schema='humanoiddojo-ordered-policy-replay-v1', status='completed',
        reset_count=1, requests=audit['calls'], ordered_input_sequence_sha256=audit['ordered_input_sequence_sha256'],
        output_shape=list(values.shape), finite=bool(np.isfinite(values).all()),
        recorded_action_comparison=comparison,
        exact_calls=sum(row['bytes_equal'] for row in per_call),
        per_call_comparison=per_call, actions_sha256=sha(output/'actions.npy'),
        seconds=time.monotonic()-started,
        scope='One reset then complete ordered native inference sequence, with retained original input arrays. No simulator, renderer or new task verdict.')
    write(output/'replay.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--simulation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--socket', type=Path)
    p.add_argument('--expected-calls', type=int)
    args = p.parse_args()
    if args.socket:
        report = replay(args.simulation, args.socket, args.output, args.expected_calls)
        print(json.dumps({k:report[k] for k in ('status','requests','exact_calls','seconds')}))
    else:
        audit, _ = audit_inputs(args.simulation, args.expected_calls)
        write(args.output, audit)
        print(json.dumps({k:audit[k] for k in ('status','calls','ordered_input_sequence_sha256')}))


if __name__ == '__main__':
    main()
