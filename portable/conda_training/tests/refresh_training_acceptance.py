"""Recheck native metadata gates while preserving completed tensor comparisons.

No model checkpoint is loaded and no GPU work is performed. The previous report
is archived by SHA256 before adding stricter metadata/identity acceptance gates.
"""
import argparse
import json
from pathlib import Path

from compare_training import evaluate_acceptance, independent_run_artifacts, sha, write


def run(path):
    raw = path.read_bytes()
    prior_sha = sha(path)
    report = json.loads(raw)
    outputs, sources = {}, {}
    for edition, run in report['runs'].items():
        output = Path(run['output'])
        outputs[edition] = output
        native = json.loads((output / 'launch.json').read_text())
        for key, filename in [('effective_config', 'train-config'), ('environment', 'environment'),
                              ('worker_bindings', 'worker-bindings'), ('training', 'training'), ('exit', 'exit')]:
            current = json.loads((output / (filename + '.json')).read_text())
            if key in run and run[key] != current:
                raise ValueError('Saved native metadata changed: ' + str(output / (filename + '.json')))
            run[key] = current
        sources[edition] = Path(run['worker_bindings']['bindings']['repo']).resolve()
        run['launch_gpus'] = native['gpus']
        run['data_binding'] = {'declared': native['data'], 'resolved': str(Path(native['data']).resolve()),
                              'episodes': native['episodes'], 'fps': native['fps'],
                              'inventory_sha256': sha(sources[edition] / 'datasets/v1.0/files.json')}
        command = report['commands'][edition]
        command[command.index('--gpus') + 1] = ','.join(map(str, native['gpus']))
        run['command_source'] = 'reconstructed_from_native_launch_and_project_config'
    report['same_resolved_data'] = report['runs']['before']['data_binding']['resolved'] == report['runs']['after']['data_binding']['resolved']
    report['independence_conditions'] = independent_run_artifacts(outputs['before'], outputs['after'])
    report['independence_conditions']['different_source_checkouts'] = sources['before'] != sources['after']
    evaluate_acceptance(report)
    report['acceptance_metadata_refresh'] = {'previous_report_sha256': prior_sha, 'script_sha256': sha(Path(__file__)),
        'comparison_helper_sha256': sha(Path(__file__).with_name('compare_training.py')),
        'scope': 'Native metadata/independence gates only; original tensor and loss evidence retained; no GPU training rerun'}
    history = path.parent / 'report_history'
    history.mkdir(exist_ok=True)
    (history / (path.stem + '-' + prior_sha + '.json')).write_bytes(raw)
    write(path, report)
    print(json.dumps({'model': report['model'], 'comparison_passed': report['comparison_passed'],
                      'acceptance_conditions': report['acceptance_conditions']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path, nargs='+')
    for report in parser.parse_args().report:
        run(report)
