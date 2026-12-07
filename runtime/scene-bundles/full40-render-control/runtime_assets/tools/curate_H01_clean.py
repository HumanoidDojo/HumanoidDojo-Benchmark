"""Publish the explicitly reviewed 97-episode subset of the rendered H01 set."""
from pathlib import Path
from collections import defaultdict
import datetime
import hashlib
import json
import math
import os
import shutil
import tempfile
import time

import pyarrow.parquet as pq

import prepare_H01_clean as collection
from g1_filter_discarded import read_json, read_rows, write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'datasets/H01_box_lift_server_clean'
EXCLUDED = {3, 4, 9, 29, 52, 58, 64, 65, 66, 67, 68}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def verify(stage, old_mapping, selected, expected_frames):
    info = read_json(stage/'meta/info.json')
    rows = read_rows(stage/'meta/episodes.jsonl')
    mapping = read_rows(stage/'meta/episode_sources.jsonl')
    assert len(rows) == len(mapping) == 97
    assert info['total_episodes'] == 97 and info['total_videos'] == 291
    assert info['total_frames'] == expected_frames
    assert read_json(stage/'meta/render_status.json')['status'] == 'complete'
    assert len(list((stage/'data').rglob('*.parquet'))) == 97
    assert len(list((stage/'scene_state').glob('episode_*.jsonl'))) == 97
    assert len(list((stage/'videos').rglob('*.mp4'))) == 291
    offset = 0
    old_info = read_json(ROOT/'meta/info.json')
    for new, (old, row, link) in enumerate(zip(selected, rows, mapping)):
        assert row['episode_index'] == link['episode_index'] == new
        assert link['previous_clean_episode_index'] == old and old not in EXCLUDED
        assert (link['source_dataset'], link['source_episode_index']) == (
            old_mapping[old]['source_dataset'], old_mapping[old]['source_episode_index'])
        path = stage / info['data_path'].format(episode_chunk=new//info['chunks_size'], episode_index=new)
        original = ROOT / old_info['data_path'].format(episode_chunk=old//old_info['chunks_size'], episode_index=old)
        table, baseline = pq.read_table(path), pq.read_table(original)
        assert table.drop(['episode_index', 'index']).equals(baseline.drop(['episode_index', 'index']))
        assert table['episode_index'].to_pylist() == [new] * row['length']
        assert table['index'].to_pylist() == list(range(offset, offset+row['length']))
        offset += row['length']
        publication = read_json(stage/f'meta/render_publications/episode_{new:06d}.json')
        assert sha(path) == publication['parquet_sha256']
        assert sha(stage/f'scene_state/episode_{new:06d}.jsonl') == publication['sidecar_sha256']
        for video in publication['videos'].values():
            target = stage / video['relative_path']
            assert target.is_file() and sha(target) == video['sha256']
            assert video['frame_count'] == row['length']
        spatial = stage/f'meta/spatial_randomization/episode_{new:06d}.json'
        if spatial.exists():
            value = read_json(spatial)
            assert value['episode_index'] == new
            for kind in ['manifest', 'initial_state']:
                if value.get('dataset_'+kind+'_path'):
                    assert sha(stage/value['dataset_'+kind+'_path']) == value['dataset_'+kind+'_sha256']
    assert offset == expected_frames


def main():
    if (ROOT/'meta/review_filter.json').exists():
        raise ValueError('Review selection already applied; refusing to apply old indices twice')
    state = read_json(ROOT/'meta/render_job.json')
    assert state['status'] == 'complete' and state['total_episodes'] == 108
    if state.get('pid'):
        try:
            fields = Path(f'/proc/{state["pid"]}/stat').read_text().rsplit(')', 1)[1].split()
            assert fields[0] == 'Z', 'Original renderer must exit before publication'
        except FileNotFoundError:
            pass
    old_mapping = {r['episode_index']: r for r in read_rows(ROOT/'meta/episode_sources.jsonl')}
    old_rows = {r['episode_index']: r for r in read_rows(ROOT/'meta/episodes.jsonl')}
    completion = read_json(HERE/'task-completion-audit/report.json')
    topple = read_json(HERE/'beverage-contact-audit/topple_report.json')
    failed = set(completion['not_completed'])
    toppled = {r['episode_index'] for r in topple['results'] if r['first_confirmed_topple_video_s'] is not None}
    assert failed | toppled == EXCLUDED
    assert len(old_mapping) == 108
    selected = sorted(set(old_mapping)-EXCLUDED)
    expected_frames = sum(old_rows[i]['length'] for i in selected)
    timestamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    archive = HERE/'dataset-clean-validation/review-backups'/f'H01_box_lift_server_clean_before_review_{timestamp}'
    archive.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.H01-clean-reviewed-', dir=ROOT.parent))
    try:
        clean_sources = read_json(ROOT/'meta/clean_sources.json')
        local_by_batch = defaultdict(list)
        for old in selected:
            local_by_batch[old_mapping[old]['batch']].append(old_mapping[old]['batch_episode_index'])
        previous_by_batch = defaultdict(dict)
        for old in selected:
            record = old_mapping[old]
            previous_by_batch[record['batch']][str(record['batch_episode_index'])] = old
        for record in clean_sources['sources']:
            if not record.get('batch'):
                continue
            batch = record['batch']
            record['batch_read_path'] = str(ROOT/batch)
            record['batch'] = str(archive/batch)
            record['kept_before_review'] = record['kept']
            record['selected_local_indices'] = sorted(local_by_batch[batch])
            record['previous_clean_episode_indices'] = previous_by_batch[batch]
            record['kept'] = len(local_by_batch[batch])
            record['frames'] = sum(old_rows[old]['length'] for old in previous_by_batch[batch].values())
        clean_sources['selection_rule'] = 'exclude explicit capture discards and the 11 user-approved review exclusions'
        clean_sources['previous_dataset_archive'] = str(archive)
        write_json(stage/'meta/clean_sources.json', clean_sources)
        collection.ROOT = stage
        collection.sync()
        verify(stage, old_mapping, selected, expected_frames)
        for record in clean_sources['sources']:
            record.pop('batch_read_path', None)
        write_json(stage/'meta/clean_sources.json', clean_sources)
        review = dict(schema_version=1, created_unix_s=time.time(), old_total=108, new_total=97,
            total_frames=expected_frames, total_videos=291, archive=str(archive),
            excluded_previous_clean_episode_indices=sorted(EXCLUDED),
            previous_clean_to_new={str(old): new for new, old in enumerate(selected)},
            excluded=[dict(**old_mapping[old], reasons=(['task_not_completed'] if old in failed else [])
                           + (['beverage_toppled'] if old in toppled else [])) for old in sorted(EXCLUDED)])
        write_json(stage/'meta/review_filter.json', review)
        write_json(stage/'meta/render_job.json', dict(status='complete', total_episodes=97,
            total_videos=291, workers=1, operation='reviewed_subset_publication', updated_unix_s=time.time()))
        (stage/'meta/render_console.log').write_text('Reviewed subset complete: 97 episodes / 291 videos.\n'
            f'Prior 108-episode run and render logs archived at: {archive}\n')
        (stage/'provenance').mkdir()
        write_json(stage/'provenance/prior_dataset.json', dict(archive=str(archive),
            original_source_datasets_unchanged=True, review_filter='meta/review_filter.json'))
        # Publish only after all retained payloads and every video hash pass.
        ROOT.rename(archive)
        try:
            stage.rename(ROOT)
        except BaseException:
            archive.rename(ROOT)
            raise
        # Source batch associations now resolve through the archived input set.
        for record in clean_sources['sources']:
            if record.get('batch'):
                assert Path(record['batch']).is_dir()
        print(json.dumps(dict(status='complete', total_episodes=97, total_frames=expected_frames,
            total_videos=291, excluded=sorted(EXCLUDED), dataset=str(ROOT), archive=str(archive)),
            ensure_ascii=False, indent=2), flush=True)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == '__main__':
    main()
