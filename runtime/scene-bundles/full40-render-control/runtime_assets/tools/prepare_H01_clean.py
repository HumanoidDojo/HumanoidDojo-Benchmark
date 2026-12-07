"""Snapshot saved H01 episodes, filter explicit discards, and combine batches.

Immutable scene manifests differ across captures. Each renderable batch retains
its own manifest under provenance/batches; the root is a combined LeRobot set.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import tempfile
import time

import pyarrow as pa
import pyarrow.parquet as pq

from g1_filter_discarded import run, read_json, write_json, read_rows, write_rows, index_stats

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'datasets/H01_box_lift_server_clean'


def link_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if os.path.samefile(source, target):
            return
        target.unlink()
    os.link(source, target)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                   separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def prepare(sources=None):
    sources = ([HERE / 'datasets' / ('H01_box_lift_server' + (f'_{i:03d}' if i else ''))
                for i in range(12)] if sources is None else [Path(p).resolve() for p in sources])
    if not sources or len({p.name for p in sources}) != len(sources):
        raise ValueError('Choose at least one source, with distinct dataset directory names')
    for source in sources:
        if ROOT.resolve().is_relative_to(source.resolve()):
            raise ValueError('Clean output must be outside the original source datasets')
    if any(p.is_file() for p in ROOT.rglob('*')):
        raise ValueError('Clean destination must be empty; use --sync to update rendered videos.')
    (ROOT / 'provenance/batches').mkdir(parents=True, exist_ok=True)
    records = []
    for source in sources:
        original_info = read_json(source / 'meta/info.json')
        kept = original_info['total_episodes'] - len(original_info.get('discarded_episode_indices', []))
        if not kept:
            records.append(dict(source=str(source), total=original_info['total_episodes'], kept=0))
            continue
        print(f'Snapshot/filter {source.name}: {kept} retained', flush=True)
        # Snapshot only saved trajectories. The live collector is never stopped
        # or modified. A stable metadata boundary and all sealed evidence are
        # checked before the detached copy is admitted to the existing filter.
        temporary = Path(tempfile.mkdtemp(prefix='.H01-clean-snapshot-', dir=ROOT.parent))
        try:
            snapshot = temporary / source.name
            boundary = {name: (source / 'meta' / name).read_bytes()
                        for name in ['info.json', 'episodes.jsonl', 'episodes_stats.jsonl', 'deferred_render.json']}
            shutil.copytree(source, snapshot)
            if any((source / 'meta' / name).read_bytes() != raw for name, raw in boundary.items()):
                raise ValueError(f'{source.name}: saved metadata changed while taking snapshot; retry required')
            for name, raw in boundary.items():
                (snapshot / 'meta' / name).write_bytes(raw)
            meta = read_json(snapshot / 'meta/deferred_render.json')
            if len(meta['episodes']) != original_info['total_episodes'] or any(
                    not s.get('complete') for s in meta['episodes'].values()):
                raise ValueError(f'{source.name}: saved episode evidence is incomplete')
            link = read_json(snapshot / 'meta/scene_recording/source_link.json')
            write_json(snapshot / 'provenance/snapshot_original_source_link.json', link)
            write_json(snapshot / 'provenance/snapshot_original_deferred_render.json', meta)
            link['snapshot_original_collector'] = link.get('collector', {})
            link['collector'] = {}
            link['snapshot_provenance'] = {'source_dataset': str(source), 'created_unix_s': time.time(),
                'scope': 'immutable copy of fully saved sealed episodes; original capture may continue'}
            meta['sealed'] = True
            meta['snapshot_provenance'] = link['snapshot_provenance']
            write_json(snapshot / 'meta/scene_recording/source_link.json', link)
            write_json(snapshot / 'meta/deferred_render.json', meta)
            destination = ROOT / 'provenance/batches' / source.name
            result = run(snapshot, destination)
            shutil.copytree(snapshot / 'provenance', destination / 'provenance/snapshot_boundary')
            report = read_json(destination / 'meta/subset_provenance.json')
            report['original_dataset'] = str(source)
            report['temporary_snapshot_removed'] = True
            write_json(destination / 'meta/subset_provenance.json', report)
            records.append(dict(source=str(source), batch=str(destination.relative_to(ROOT)),
                total=original_info['total_episodes'], kept=result['total_episodes'],
                frames=result['total_frames'], old_to_local=result['episode_mapping']))
        finally:
            shutil.rmtree(temporary)
    write_json(ROOT / 'meta/clean_sources.json', dict(schema_version=1, created_unix_s=time.time(),
        selection_rule='exclude explicit discarded_episode_indices', sources=records))
    sync()


def sync():
    sources = read_json(ROOT / 'meta/clean_sources.json')['sources']
    batches = [(row, Path(row.get('batch_read_path', ROOT / row['batch'])))
               for row in sources if row.get('batch') and row.get('kept', 0)]
    first = batches[0][1]
    info = copy.deepcopy(read_json(first / 'meta/info.json'))
    base_features = {k: v for k, v in info['features'].items() if v.get('dtype') != 'video'}
    rows, stats, mapping, rendered = [], [], [], []
    offset = 0
    for record, batch in batches:
        batch_info = read_json(batch / 'meta/info.json')
        if batch_info['fps'] != info['fps'] or {
                k: v for k, v in batch_info['features'].items() if v.get('dtype') != 'video'} != base_features:
            raise ValueError('Batch feature schema or fps mismatch')
        batch_stats = {r['episode_index']: r for r in read_rows(batch / 'meta/episodes_stats.jsonl')}
        old_by_local = {v: int(k) for k, v in record['old_to_local'].items()}
        selected = set(record['selected_local_indices']) if 'selected_local_indices' in record else None
        for episode in read_rows(batch / 'meta/episodes.jsonl'):
            local, count, new = episode['episode_index'], episode['length'], len(rows)
            if selected is not None and local not in selected:
                continue
            path = batch / batch_info['data_path'].format(episode_chunk=local // batch_info['chunks_size'], episode_index=local)
            table = pq.read_table(path)
            for key, values in [('episode_index', [new] * count), ('index', range(offset, offset + count))]:
                field = table.schema.field(key)
                table = table.set_column(table.schema.get_field_index(key), field, pa.array(values, type=field.type))
            target = ROOT / info['data_path'].format(episode_chunk=new // info['chunks_size'], episode_index=new)
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, target.with_suffix('.tmp'))
            target.with_suffix('.tmp').replace(target)
            link_file(batch / 'scene_state' / f'episode_{local:06d}.jsonl', ROOT / 'scene_state' / f'episode_{new:06d}.jsonl')
            row = copy.deepcopy(episode); row['episode_index'] = new; rows.append(row)
            stat = copy.deepcopy(batch_stats[local]); stat['episode_index'] = new
            stat['stats']['episode_index'] = index_stats(new, count, constant=True)
            stat['stats']['index'] = index_stats(offset, count); stats.append(stat)
            source_record = dict(episode_index=new, source_dataset=record['source'],
                source_episode_index=old_by_local[local], batch=record['batch'], batch_episode_index=local,
                manifest_sha256=read_json(batch / 'meta/deferred_render.json')['manifest_sha256'])
            previous = record.get('previous_clean_episode_indices', {}).get(str(local))
            if previous is not None:
                source_record['previous_clean_episode_index'] = previous
            mapping.append(source_record)
            qsource = batch / 'meta/motion_quality/episodes' / f'{local:06d}'
            if qsource.exists():
                qdest = ROOT / 'meta/motion_quality/episodes' / f'{new:06d}'
                qdest.mkdir(parents=True, exist_ok=True)
                for file in qsource.iterdir():
                    if file.name != 'binding.json':
                        link_file(file, qdest / file.name)
                binding = read_json(qsource / 'binding.json')
                binding.update(episode_index=new, dataset='.', dataset_episode_path=f'meta/motion_quality/episodes/{new:06d}',
                               merged_from=source_record)
                binding.pop('binding_sha256', None); binding['binding_sha256'] = digest(binding)
                write_json(qdest / 'binding.json', binding)
            for directory in ['latency_annotations', 'meta/latency_annotations', 'meta/spatial_randomization']:
                f = batch / directory / f'episode_{local:06d}.json'
                if f.exists():
                    value = read_json(f); value.update(episode_index=new, merged_from=source_record)
                    if 'data_file' in value:
                        value['data_file'] = str(target.relative_to(ROOT))
                    for key in ['dataset_manifest_path', 'dataset_initial_state_path']:
                        if value.get(key):
                            destination = ROOT / value[key]
                            if destination.exists() and not os.path.samefile(batch / value[key], destination):
                                if (hashlib.sha256(destination.read_bytes()).hexdigest()
                                        != hashlib.sha256((batch / value[key]).read_bytes()).hexdigest()):
                                    raise ValueError('Conflicting immutable spatial case evidence')
                            link_file(batch / value[key], destination)
                    if value.get('video_files'):
                        value['video_files'] = {k: info['video_path'].format(episode_chunk=new//info['chunks_size'],
                            episode_index=new, video_key='observation.images.'+k) for k in value['video_files']}
                    write_json(ROOT / directory / f'episode_{new:06d}.json', value)
            marker = batch / 'meta/episode_render' / f'episode_{local:06d}.json'
            if marker.exists() and read_json(marker).get('status') == 'complete':
                publication = read_json(marker)
                video_records = {}
                for camera in ['ego_view', 'left_wrist', 'right_wrist']:
                    key = 'observation.images.' + camera
                    vsource = batch / batch_info['video_path'].format(episode_chunk=local//batch_info['chunks_size'],
                        episode_index=local, video_key=key)
                    vtarget = ROOT / info['video_path'].format(episode_chunk=new//info['chunks_size'],
                        episode_index=new, video_key=key)
                    link_file(vsource, vtarget)
                    video_records[camera] = {**publication['videos'][camera],
                                             'relative_path': str(vtarget.relative_to(ROOT))}
                write_json(ROOT / 'meta/render_publications' / f'episode_{new:06d}.json', dict(
                    schema_version=1, kind='merged_episode_publication', status='complete',
                    episode_index=new, frame_count=count, fps=info['fps'], source=source_record,
                    source_publication=str(Path(record['batch'])/'meta/episode_render'/f'episode_{local:06d}.json'),
                    parquet_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                    sidecar_sha256=publication['sidecar_sha256'], videos=video_records))
                rendered.append(new)
            offset += count
    info.update(total_episodes=len(rows), total_frames=offset, total_chunks=math.ceil(len(rows)/info['chunks_size']),
                total_videos=len(rendered)*3, splits={'train': f'0:{len(rows)}'}, discarded_episode_indices=[])
    # Video feature definitions become globally active after every trajectory
    # has verified video output; partial progress stays explicit in render_status.
    info['features'] = base_features
    if len(rendered) == len(rows):
        info['features'] = read_json(first / 'meta/info.json')['features']
    info['clean_provenance'] = 'meta/episode_sources.jsonl'
    info['script_config'].update(rgb_available=len(rendered)==len(rows))
    info['script_config']['offline_render'] = dict(
        status='complete' if len(rendered)==len(rows) else ('partial' if rendered else 'pending'),
        mode='multi_source_episode_in_place', rgb_available=len(rendered)==len(rows),
        rendered_episode_indices=rendered, capture_rgb_available=False,
        publication_directory='meta/render_publications')
    for name in ['tasks.jsonl', 'cameras.json', 'tactile.json', 'modality.json']:
        if (first / 'meta' / name).exists():
            shutil.copy2(first / 'meta' / name, ROOT / 'meta' / name)
    tactile = read_json(ROOT / 'meta/tactile.json')
    tactile.update(rgb_available=len(rendered)==len(rows), no_images=len(rendered)!=len(rows))
    write_json(ROOT / 'meta/tactile.json', tactile)
    modality = read_json(ROOT / 'meta/modality.json')
    if len(rendered) != len(rows):
        modality['video'] = {}
    write_json(ROOT / 'meta/modality.json', modality)
    write_rows(ROOT / 'meta/episodes.jsonl', rows)
    write_rows(ROOT / 'meta/episodes_stats.jsonl', stats)
    write_rows(ROOT / 'meta/episode_sources.jsonl', mapping)
    write_json(ROOT / 'meta/info.json', info)
    write_json(ROOT / 'meta/render_status.json', dict(status='complete' if len(rendered)==len(rows) else 'pending',
        total_episodes=len(rows), rendered_episodes=len(rendered), rendered_episode_indices=rendered,
        total_videos=len(rendered)*3, workers=1, updated_unix_s=time.time(),
        note='Per-source renderable datasets and immutable manifests are under provenance/batches.'))
    print(f'CLEAN: {len(rows)} episodes / {offset} frames; rendered {len(rendered)} / {len(rows)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sync', action='store_true')
    parser.add_argument('--source', type=Path, action='append',
                        help='Source dataset; repeat for selected batches (default: original twelve H01 batches)')
    parser.add_argument('--output-dir', type=Path, help='New clean dataset directory')
    args = parser.parse_args()
    if args.output_dir:
        ROOT = args.output_dir.resolve()
    if args.sync and args.source:
        parser.error('--sync reads the saved source mapping; do not also specify --source')
    sync() if args.sync else prepare(args.source)
