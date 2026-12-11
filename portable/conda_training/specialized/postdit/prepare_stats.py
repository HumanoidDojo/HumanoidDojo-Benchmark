"""Compute the original per-field population statistics on existing Wuji episodes."""
import argparse
import json
from pathlib import Path


def statistics(datasets, output):
    import numpy as np
    import pyarrow.parquet as pq
    buffers = {'observation.state': [], 'action': []}
    for dataset in datasets:
        root = Path(dataset)
        info = json.loads((root / 'meta/info.json').read_text())
        episodes = [json.loads(line) for line in (root / 'meta/episodes.jsonl').read_text().splitlines() if line.strip()]
        if len(episodes) != info['total_episodes']:
            raise ValueError('Episode metadata count mismatch')
        for episode in episodes:
            index = episode['episode_index']
            path = root / info['data_path'].format(episode_index=index, episode_chunk=index // info['chunks_size'])
            table = pq.read_table(path)
            if len(table) != episode['length']:
                raise ValueError('Recorded episode length mismatch')
            for key, width in [('observation.state', 72), ('action', 104)]:
                array = np.asarray(table[key].to_pylist(), dtype=np.float64)
                if array.shape != (len(table), width) or not np.isfinite(array).all():
                    raise ValueError('Invalid existing Wuji vectors: ' + key)
                buffers[key].append(array)
    result = {}
    for key, values in buffers.items():
        values = np.concatenate(values)
        # XR1's native reader uses population std and clamps constant dimensions.
        result[key] = {name: value.tolist() for name, value in {
            'min': values.min(0), 'max': values.max(0), 'mean': values.mean(0),
            'std': np.maximum(values.std(0), 1e-6),
            'q01': np.quantile(values, 0.01, axis=0), 'q99': np.quantile(values, 0.99, axis=0),
            'count': np.array([len(values)])}.items()}
    Path(output).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    statistics(args.datasets, args.output)
