"""Compare completed evaluation attempts with a selected demonstration dataset.

Writes a separate result directory; original attempts, videos and traces remain
the evidence. Only path/time components and their dependent totals are updated.
"""
import argparse
import copy
import json
from pathlib import Path
import time
import uuid

from g1_dataset_efficiency import rescore_snapshot
from g1_dataset_reference import build_dataset_reference_bank
from g1_humanoidbench_eval import summarize
from g1_motion_quality import load_config
from g1_motion_quality_io import atomic_json, file_sha256
from g1_scoring_panel import ScoringPanel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--quality-reference', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    source = args.source_run.resolve()
    raw = json.loads((source/'results.json').read_text())
    run = json.loads((source/'run.json').read_text())
    if not raw['summary'].get('run_complete'):
        parser.error('Source evaluation is still incomplete; preserve its frozen reference policy until it ends')
    output = (args.output_dir or source.with_name(source.name+'_dataset_rescore_'+
              time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Output directory must be new or empty')
    config = load_config(source/'motion_quality_config.json')
    references = build_dataset_reference_bank(args.quality_reference, config, progress=print)
    if not references:
        parser.error('Selected dataset has no successful sealed demonstration trajectories')
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output/'motion_quality_config.json', config)
    atomic_json(output/'quality_reference_bank.json', references)
    source_hashes = {name: file_sha256(source/name) for name in ('results.json', 'run.json')}
    updated_run = copy.deepcopy(run)
    updated_run.update(kind='dataset_efficiency_rescore', source_run=str(source),
        source_hashes=source_hashes, posthoc_comparison=True,
        quality_reference_bank=dict(source=str(args.quality_reference.resolve()),
            count=len(references), demonstration_count=sum(r['reference_count'] for r in references),
            comparison_policy='dataset_trajectories', snapshot_path=str(output/'quality_reference_bank.json'),
            sha256=file_sha256(output/'quality_reference_bank.json'), policy='frozen_for_offline_rescore'))
    updated_run.pop('scoring_panel_url', None)
    updated_run.pop('scoring_panel_diagnostics', None)
    rows = []
    skipped = []
    panel = ScoringPanel(output, enabled=False)
    try:
        for original in raw['results']:
            row = copy.deepcopy(original)
            scoring = row.get('scoring')
            if scoring and scoring.get('motion_quality', {}).get('phase_quality'):
                trace = scoring.get('quality_trace') or {}
                if not trace.get('complete') or not trace.get('sha256'):
                    skipped.append(dict(episode_index=row['episode_index'], reason='source quality evidence not sealed'))
                else:
                    if file_sha256(trace['path']) != trace['sha256']:
                        raise ValueError('Source quality trace hash mismatch: '+trace['path'])
                    row['scoring'] = rescore_snapshot(scoring, references, config)
                    row['efficiency_rescore'] = dict(
                        source_run=str(source), source_status=scoring['status'],
                        source_official_score=scoring.get('official_score'), source_trace_sha256=trace['sha256'],
                        comparison_policy='dataset_trajectories')
            else:
                skipped.append(dict(episode_index=row['episode_index'], reason='source has no phase quality evidence'))
            if row.get('scoring'):
                panel.publish(row['scoring'])
            folder = output/'attempts'/f'{row["scene"]}_{row["task_id"]}_{row["episode_index"]:04d}'
            atomic_json(folder/'result.json', row)
            rows.append(row)
            print(row['episode_index'], row['status'], row.get('scoring', {}).get('official_score'), flush=True)
        report = dict(summary=summarize(rows, initialize_only=False, planned_attempts=run['planned_attempts']),
                      results=rows, rescore=dict(source_run=str(source), source_hashes=source_hashes,
                                               comparison_policy='dataset_trajectories', skipped=skipped))
        atomic_json(output/'results.json', report)
    finally:
        panel.close()
        updated_run['scoring_panel_diagnostics'] = panel.diagnostics
        atomic_json(output/'run.json', updated_run)
    if not panel.diagnostics['ok'] or not panel.diagnostics['flushed']:
        raise RuntimeError('Rescore scoring records did not flush')
    for name, digest in source_hashes.items():
        if file_sha256(source/name) != digest:
            raise RuntimeError('Source run changed while rescoring')
    print('已保存示范轨迹比较结果:', output, flush=True)


if __name__ == '__main__':
    main()
