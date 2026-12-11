"""Diagnose generated inputs without changing original FastWAM preparation.

Exit zero means the diagnostic report was generated, not that its facts match.
The JSON booleans distinguish active normalization fields and inactive statistics.
"""
import argparse
import json
from pathlib import Path

from compare_training import compare_array, compare_parameter_dicts, sha, write


def arrays(value, path=''):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            result.update(arrays(item, path + '/' + key))
        return result
    return {path: value}


def run(args):
    import numpy as np
    import torch
    import yaml
    torch.set_num_threads(4)
    caches = [sorted((root / 'text-cache').glob('*.pt')) for root in [args.before, args.after]]
    if len(caches[0]) != 1 or len(caches[1]) != 1 or caches[0][0].name != caches[1][0].name:
        raise ValueError('Select the same single task embedding in both original cases')
    cache_rows = compare_parameter_dicts(*(torch.load(paths[0], map_location='cpu', weights_only=False) for paths in caches))
    stats_paths = [root / 'dataset_stats.json' for root in [args.before, args.after]]
    a, b = [arrays(json.loads(path.read_text())) for path in stats_paths]
    if set(a) != set(b):
        raise ValueError('Statistics field names differ')
    stats_rows = [dict(name=name, **compare_array(np.asarray(a[name]), np.asarray(b[name]))) for name in sorted(a)]
    processors = [yaml.safe_load((root / 'effective-config.yaml').read_text())['data']['train']['processor']
                  for root in [args.before, args.after]]
    modes = [{key: processor[key] for key in ['norm_default_mode', 'norm_exception_mode', 'use_stepwise_action_norm']}
             for processor in processors]
    minmax = all(mode == {'norm_default_mode': 'min/max', 'norm_exception_mode': None,
                         'use_stepwise_action_norm': False} for mode in modes)
    active = [row for row in stats_rows if row['name'].endswith(('/global_min', '/global_max'))]
    report = {
        'scope': 'Generated native FastWAM inputs; no cache/statistics replacement or altered preparation',
        'diagnostic_only': True, 'exit_status_semantics': 'report_generated_only; inspect explicit JSON comparison fields',
        'harness_sha256': sha(Path(__file__)),
        'before_run': str(args.before), 'after_run': str(args.after),
        'cache_files': [{'path': str(paths[0]), 'sha256': sha(paths[0])} for paths in caches],
        'statistics_files': [{'path': str(path), 'sha256': sha(path)} for path in stats_paths],
        'cache_tensors': cache_rows,
        'cache_tensors_exact_equal': all(row['exact_equal'] for row in cache_rows),
        'statistics_fields': stats_rows,
        'dataset_stats_exact_equal': all(row['exact_equal'] for row in stats_rows),
        'statistics_max_abs_difference': max(row['max_abs_difference'] or 0 for row in stats_rows),
        'normalization_modes': modes,
        'active_global_minmax_fields_exact_equal': all(row['exact_equal'] for row in active) if minmax and active else None,
        'all_values_finite_checked': all(row['finite_checked'] and row['finite_values'] for row in cache_rows + stats_rows),
        'native_statistics_source': str(args.statistics_source),
        'native_statistics_source_sha256': sha(args.statistics_source),
        'source_inspection_inference': ('Original normalization appends episode means/variances in ThreadPoolExecutor '
            'as_completed order, then uses float32 stack/mean reductions. Completion order can vary reduction rounding. '
            'The accepted configuration uses global min/max: mean/std differences do not affect those normalization '
            'coefficients when active min/max fields match. No cause of parameter differences is established here.'),
    }
    write(args.report, report)
    print(json.dumps({key: report[key] for key in ['cache_tensors_exact_equal', 'dataset_stats_exact_equal',
                                                 'statistics_max_abs_difference', 'all_values_finite_checked']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--statistics-source', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    run(parser.parse_args())
