"""Save one actual recorded Main observation for explicit inference comparison."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episode', type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Output already exists')
    import av
    import numpy as np
    import pyarrow.parquet as pq
    info = json.loads((args.dataset/'meta/info.json').read_text())
    modality = json.loads((args.dataset/'meta/modality.json').read_text())
    fields = dict(episode_index=args.episode,
                  episode_chunk=args.episode//int(info.get('chunks_size', 1000)))
    table = args.dataset/info['data_path'].format(**fields)
    batch = next(pq.ParquetFile(table).iter_batches(batch_size=1)).to_pylist()[0]
    names = info['features']['observation.state']['names']
    joints = np.asarray(batch['observation.state'], dtype=np.float32)
    if len(names) not in (43, 46) or len(joints) != len(names):
        raise ValueError('Expected named Main joint state43 or packed state46')
    gravity_spec = modality['state']['projected_gravity']
    gravity_key = gravity_spec['original_key']
    gravity = np.asarray(batch[gravity_key], dtype=np.float32)[gravity_spec['start']:gravity_spec['end']]
    if gravity.shape != (3,):
        raise ValueError('Expected three saved projected-gravity values')
    video_spec = modality['video']['ego_view']
    video_key = video_spec.get('original_key', 'observation.images.ego_view')
    video = args.dataset/info['video_path'].format(**fields, video_key=video_key)
    with av.open(str(video)) as decoder:
        rgb = next(decoder.decode(video=0)).to_ndarray(format='rgb24')
    if rgb.shape != (480,640,3):
        raise ValueError('Recorded frame must already be 640x480 RGB; this tool does not rescale it')
    tasks = [json.loads(line) for line in (args.dataset/'meta/tasks.jsonl').read_text().splitlines() if line.strip()]
    instruction = next(row['task'] for row in tasks if row['task_index'] == batch['task_index'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, rgb=rgb, joints=joints[:43], joint_names=np.asarray(names[:43]),
                        gravity=gravity, instruction=np.asarray(instruction))
    print(json.dumps(dict(output=str(args.output), parquet=str(table), video=str(video),
                          episode=args.episode, frame_index=batch.get('frame_index'),
                          state_dim=len(joints), rgb_shape=list(rgb.shape), instruction=instruction)))


if __name__ == '__main__':
    main()
