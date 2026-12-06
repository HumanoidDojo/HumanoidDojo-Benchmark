"""Read-only Dataset.v4 Main 30 Hz -> independent Psi0 LeRobot view."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
CAM = 'observation.images.ego_view'
OUT_CAM = 'observation.images.egocentric'
SCALARS = ('timestamp', 'frame_index', 'episode_index', 'index', 'task_index')


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def lines(path, values):
    Path(path).write_text(''.join(json.dumps(v, ensure_ascii=False, allow_nan=False) + '\n' for v in values))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(2**20), b''):
            h.update(data)
    return h.hexdigest()


def inside(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Dataset path must stay inside its explicitly mounted root')
    p = root / relative
    if not p.is_file() or not p.resolve().is_relative_to(root):
        raise ValueError(f'Missing or external source file: {relative}')
    if any(x.is_symlink() for x in [p, *p.parents] if x != root):
        raise ValueError(f'Source file must not depend on symlinks: {relative}')
    return p


def summary(a):
    import numpy as np
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if not len(a) or not np.isfinite(a).all():
        raise ValueError('Empty or non-finite vectors')
    return dict(min=a.min(0).tolist(), max=a.max(0).tolist(), mean=a.mean(0).tolist(),
                std=a.std(0).tolist(), q01=np.quantile(a, .01, axis=0).tolist(),
                q99=np.quantile(a, .99, axis=0).tolist(), count=[len(a)])


def permutations(info, contract):
    result = {}
    for key, target, extra, width in [
        ('observation.state', contract['state_names'], contract['ignored_state_names'], 46),
        ('action', contract['action_names'], [], 78),
    ]:
        feature = info['features'][key]
        names = feature['names']
        if feature['shape'] != [width] or len(names) != width or len(set(names)) != width:
            raise ValueError(f'Invalid feature dimensions or duplicate names: {key}')
        if set(names) != set(target + extra):
            raise ValueError(f'Unknown joint semantics: {key}')
        result[key] = [names.index(name) for name in target]
    return result


def check_video(path, length, feature):
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != 30:
            raise ValueError('Expected an existing 30 Hz video; automatic resampling is disabled')
        count = 0
        for frame in container.decode(stream):
            if frame.pts is None or abs(float(frame.pts * frame.time_base) - count / 30) > 2e-5:
                raise ValueError('Video presentation timeline is not aligned to the rows')
            if [frame.height, frame.width, 3] != feature['shape']:
                raise ValueError('Video resolution differs from metadata')
            count += 1
        if count != length:
            raise ValueError('Video and parquet have different lengths')


def convert(source, output, task_id, numbering_version, episode_ids=None):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    source = Path(source).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Output must be a new directory outside the source dataset')
    if any(p.name.startswith('Dataset.v') and output.is_relative_to(p) for p in source.parents):
        raise ValueError('Output must stay outside the entire original Dataset.v* tree')
    contract = read(HERE / 'contract.json')
    registry = read(HERE.parents[1] / 'benchmark/public/tasks.json')
    tasks_catalog = registry['tasks'] if isinstance(registry, dict) else registry
    if numbering_version != contract['numbering_version'] or task_id not in {t['task_id'] for t in tasks_catalog}:
        raise ValueError('Explicit current public task ID and numbering version required')
    signatures = {}

    def record(relative):
        p = inside(source, relative)
        signatures[str(p.relative_to(source))] = dict(bytes=p.stat().st_size, sha256=sha(p))
        return p

    info = read(record('meta/info.json'))
    episodes = rows(record('meta/episodes.jsonl'))
    task_rows = rows(record('meta/tasks.jsonl'))
    if info['fps'] != 30 or info['codebase_version'] != 'v2.1':
        raise ValueError('Only the explicit Dataset.v4 Main 30hz LeRobot v2.1 view is supported')
    if len(episodes) != info['total_episodes'] or sum(e['length'] for e in episodes) != info['total_frames']:
        raise ValueError('Source metadata counts disagree')
    ids = [e['episode_index'] for e in episodes]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate source episode IDs')
    selected = ids if episode_ids is None else episode_ids
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(ids):
        raise ValueError('Episode selection must be nonempty, unique and present in source metadata')
    # This converter creates a training view only; it must never include source held-out episodes.
    train_range = info.get('splits', {}).get('train', '')
    try:
        lo, hi = [int(x) for x in train_range.split(':')]
    except (ValueError, AttributeError):
        raise ValueError('Explicit source train split range required') from None
    if not all(lo <= i < hi for i in selected):
        raise ValueError('Selection includes a source held-out episode')
    perm = permutations(info, contract)
    known_tasks = {t['task_index']: t['task'] for t in task_rows}
    if len(known_tasks) != len(task_rows) or len(known_tasks) != 1 or info.get('total_tasks') != 1:
        raise ValueError('Invalid task metadata')
    registered = next(t for t in tasks_catalog if t['task_id'] == task_id)
    if set(known_tasks.values()) != {registered['runtime_prompt']}:
        raise ValueError('Source task text does not match the explicit public task binding; no automatic relabeling')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.psi0-building-', dir=output.parent))
    try:
        meta = stage / 'meta'
        meta.mkdir()
        buffers = {'states': [], 'action': []}
        converted_episodes, episode_stats, provenance = [], [], []
        offset = 0
        for index, old in enumerate(selected):
            ep = episodes[ids.index(old)]
            n = ep['length']
            if not isinstance(n, int) or n <= 0:
                raise ValueError('Empty source episode')
            fmt = dict(episode_index=old, episode_chunk=old // info['chunks_size'], video_key=CAM)
            parquet = record(info['data_path'].format(**fmt))
            video = record(info['video_path'].format(**fmt))
            table = pq.read_table(parquet)
            if len(table) != n:
                raise ValueError('Parquet length differs from episode metadata')
            for key, expected in [('frame_index', np.arange(n)), ('episode_index', np.full(n, old))]:
                np.testing.assert_array_equal(table[key].to_numpy(), expected)
            np.testing.assert_allclose(table['timestamp'].to_numpy(), np.arange(n) / 30, rtol=0, atol=2e-5)
            task_indices = table['task_index'].to_numpy()
            if len(set(task_indices)) != 1 or not set(task_indices) <= set(known_tasks):
                raise ValueError('Episode task index is invalid')
            if ep['tasks'] != [known_tasks[int(task_indices[0])]]:
                raise ValueError('Episode task text differs from task metadata')
            check_video(video, n, info['features'][CAM])
            vectors = {}
            for key, outkey, width in [('observation.state', 'states', 46), ('action', 'action', 78)]:
                a = np.asarray(table[key].to_pylist(), dtype=np.float32)
                if a.shape != (n, width) or not np.isfinite(a).all():
                    raise ValueError(f'Invalid vectors: {key}')
                vectors[outkey] = a[:, perm[key]]
                buffers[outkey].append(vectors[outkey])
            scalars = {k: table[k].to_numpy() for k in SCALARS}
            scalars.update(episode_index=np.full(n, index, dtype=np.int64), index=np.arange(offset, offset+n, dtype=np.int64))
            columns = {k: pa.array(a) for k, a in scalars.items()}
            columns.update({k: pa.FixedSizeListArray.from_arrays(pa.array(a.ravel()), a.shape[1]) for k, a in vectors.items()})
            fmt_out = dict(episode_index=index, episode_chunk=index // 1000, video_key=OUT_CAM)
            dest = stage / ('data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'.format(**fmt_out))
            dest.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(columns), dest, compression='zstd')
            back = pq.read_table(dest)
            for k, a in {**scalars, **vectors}.items():
                np.testing.assert_array_equal(np.asarray(back[k].to_pylist()), a)
            dest_video = stage / ('videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'.format(**fmt_out))
            dest_video.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(video, dest_video)
            if sha(dest_video) != signatures[str(video.relative_to(source))]['sha256']:
                raise ValueError('Video copy checksum differs')
            converted_episodes.append(dict(episode_index=index, length=n, tasks=ep['tasks'], dataset_from_index=offset, dataset_to_index=offset+n))
            episode_stats.append(dict(episode_index=index, stats={k: summary(a) for k, a in {**scalars, **vectors}.items()}))
            provenance.append(dict(episode_index=index, source_episode_index=old, task_id=task_id,
                                   source_parquet=str(parquet.relative_to(source)), source_video=str(video.relative_to(source))))
            offset += n
        features = {k: copy.deepcopy(info['features'][k]) for k in SCALARS}
        features.update(states=dict(dtype='float32', shape=[43], names=contract['state_names']),
                        action=dict(dtype='float32', shape=[78], names=contract['action_names']))
        features[OUT_CAM] = copy.deepcopy(info['features'][CAM])
        new_info = dict(codebase_version='v2.1', robot_type='g1_sonic', fps=30, total_frames=offset,
                        total_episodes=len(selected), total_tasks=len(task_rows), total_videos=len(selected),
                        total_chunks=(len(selected)+999)//1000, chunks_size=1000, splits={'train':f'0:{len(selected)}'},
                        features=features, data_path='data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
                        video_path='videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4')
        stats = {k: summary(np.concatenate(v)) for k, v in buffers.items()}
        write(meta/'info.json', new_info)
        write(meta/'stats.json', stats)
        write(meta/'stats_psi0.json', stats)
        for name, values in [('tasks', task_rows), ('episodes', converted_episodes), ('episodes_stats', episode_stats), ('episode_provenance', provenance)]:
            lines(meta/f'{name}.jsonl', values)
        for rel, before in signatures.items():
            if sha(inside(source, rel)) != before['sha256']:
                raise ValueError(f'Source changed during conversion: {rel}')
        report = dict(status='passed', task_id=task_id, numbering_version=numbering_version,
                      contract=contract, episodes=len(selected), frames=offset, source_episode_ids=selected,
                      source_metadata_episodes=info['total_episodes'], source_splits=info['splits'],
                      source_files=signatures, source_unchanged=True, video_policy='independent_byte_identical_copy',
                      statistics_scope='selected_training_episodes_only', held_out_validation=False,
                      gravity_policy='excluded_from_Psi0_view_only; source untouched',
                      converter_sha256=sha(__file__), contract_sha256=sha(HERE/'contract.json'))
        report['view_files'] = {str(p.relative_to(stage)): sha(p) for p in stage.rglob('*') if p.is_file()}
        write(meta/'conversion.json', report)
        stage.rename(output)
        return report
    except BaseException:
        shutil.rmtree(stage)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--numbering-version', required=True)
    parser.add_argument('--episodes', type=int, nargs='+')
    args = parser.parse_args()
    result = convert(args.source, args.output, args.task_id, args.numbering_version, args.episodes)
    print(json.dumps({k: result[k] for k in ['status','task_id','episodes','frames','source_unchanged']}, ensure_ascii=False))
