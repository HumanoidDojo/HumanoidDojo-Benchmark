"""Summarize measured full episodes without turning task failure into success."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def primary_success(status):
    if status == 'SUCCESS':
        return True
    if status == 'FAILURE':
        return False
    return None  # REVIEW/invalid outcomes are not silently counted as failures.


def array_difference(a, b):
    import numpy as np
    if a.shape != b.shape or a.dtype != b.dtype:
        return dict(same_shape_and_dtype=False, before_shape=list(a.shape), after_shape=list(b.shape))
    delta = a.astype(np.float64)-b.astype(np.float64)
    return dict(shape=list(a.shape), dtype=str(a.dtype), same_shape_and_dtype=True,
                bytes_equal=a.tobytes()==b.tobytes(),
                max_absolute_difference=float(np.max(np.abs(delta))) if delta.size else 0,
                rms_difference=float(np.sqrt(np.mean(delta*delta))) if delta.size else 0)


def summarize(root):
    result = read(root/'result.json')
    if result['status'] != 'completed':
        raise ValueError('Episode did not complete: '+str(root))
    collection = read(root/'simulation/collection.json')
    manifest = read(root/'simulation/episode_manifest.json')
    stage = read(root/'simulation/stage-score.json')
    renderer = read(root/'renderer/stats.json')
    snapshot = stage.get('runtime_snapshot', {})
    replay = root/'replayed-main-score/scores.jsonl'
    replay_row = json.loads(replay.read_text().splitlines()[0]) if replay.is_file() else None
    return dict(model=result['model'], policy_source_version=result['source_version'],
                execution_status=result['status'], task_verdict=result['benchmark_status'],
                original_outcome=result['benchmark_outcome'], policy_calls=collection['policy_calls'],
                scored_physics_steps=collection['scored_step'], scored_simulated_seconds=collection['scored_step']*.002,
                max_control_steps=result['max_control_steps'], wall_seconds=result['wall_seconds'],
                workers_stopped=result['local_workers_stopped'],
                checkpoint_sha256=result['checkpoint_sha256'], initial_state_sha256=manifest['initial_sha256'],
                physics_model_sha256=manifest['model_sha256'], case_seed=manifest['seed'],
                source_config_sha256=result['source_config_sha256'],
                renderer_worker_sha256=result['renderer_worker_sha256'],
                simulation_worker_sha256=result['simulation_worker_sha256'],
                policy_environment_sha256=result['policy_environment']['sha256'],
                simulation_environment_sha256=result['simulation_environment']['sha256'],
                isaac_environment_sha256=result['isaac_environment']['sha256'],
                renderer_frames=renderer['frames'], renderer_status=renderer['status'],
                primary_ruleset=result.get('scoring_protocol', manifest['ruleset']),
                online_ruleset=manifest['ruleset'],
                stage_score=dict(status=stage['status'], protocol=stage['protocol'],
                    score=snapshot.get('official_score'), success=snapshot.get('success'),
                    phase_completion=[{'id':p['id'],'complete':p.get('complete'),'score':p.get('score')} for p in snapshot.get('phases',[])],
                    cli_runtime_snapshot_exact=(snapshot==replay_row['runtime_evidence']['snapshot']) if replay_row else None),
                scope='Policy source version only; same frozen native Main physics/renderer, actual checkpoint and SSH byte transport',
                formal_baseline=False)


def compare(before, after):
    import numpy as np
    first = {}
    with np.load(before/'simulation/trajectory/first-policy-input-output.npz', allow_pickle=False) as a, np.load(after/'simulation/trajectory/first-policy-input-output.npz', allow_pickle=False) as b:
        for name in ('rgb','state','seed','actions'):
            first[name] = array_difference(a[name], b[name])
    summaries = dict(before=summarize(before), after=summarize(after))
    equal_keys = ['checkpoint_sha256','initial_state_sha256','physics_model_sha256','case_seed',
                  'source_config_sha256','renderer_worker_sha256','simulation_worker_sha256',
                  'policy_environment_sha256','simulation_environment_sha256','isaac_environment_sha256',
                  'max_control_steps','primary_ruleset']
    controls = {key:summaries['before'][key]==summaries['after'][key] for key in equal_keys}
    recorded = {}
    for filename in ('states.npz', 'policy-requests.npz'):
        with np.load(before/'simulation/trajectory'/filename, allow_pickle=False) as a, np.load(after/'simulation/trajectory'/filename, allow_pickle=False) as b:
            recorded[filename] = {name:array_difference(a[name], b[name]) for name in a.files}
    return dict(schema='humanoiddojo-main-closed-loop-source-comparison-v1', episodes=summaries,
                controlled_fields_equal=controls, first_policy_packet_comparison=first,
                recorded_trajectory_and_requests=recorded,
                source_migration_execution_completed=all(x['execution_status']=='completed' and x['workers_stopped'] for x in summaries.values()),
                task_success_before=primary_success(summaries['before']['task_verdict']),
                task_success_after=primary_success(summaries['after']['task_verdict']),
                full_trajectory_bitwise_equivalence='not_claimed; independent native PathTracing inputs differ',
                fixed_recorded_input_forward_comparison='Separate acceptance evidence; do not infer it from these different RGB inputs',
                benchmark_wide_acceptance=False, formal_baseline=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.before, args.after)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:report[k] for k in ('source_migration_execution_completed','controlled_fields_equal','task_success_before','task_success_after')},indent=2))


if __name__ == '__main__':
    main()
