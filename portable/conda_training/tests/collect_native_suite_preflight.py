"""Collect existing native-v4 CPU evidence without importing models or using GPUs."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root):
    history = []
    latest = {}
    for version in (1, 2):
        file = root / f'suite_cpu_preflights_v{version}.json'
        for item in json.loads(file.read_text()):
            history.append(dict(item, batch_report_sha256=digest(file)))
            latest[(item['model'], item['suite'], item['variant'])] = item
    cases = []
    for key, item in sorted(latest.items()):
        output = Path(item['output'])
        preflight_file, plan_file = output / 'preflight.json', output / 'launch-plan.json'
        preflight, plan = [json.loads(path.read_text()) for path in (preflight_file, plan_file)]
        # Never copy an inherited process environment: it can contain credentials.
        spec = plan['specification']
        cases.append(dict(model=key[0], suite=key[1], requested_variant=key[2],
            group=spec['group'], output=str(output), returncode=item['returncode'],
            passed=preflight['passed'], python=preflight['python'], conda_prefix=preflight['prefix'],
            episodes=preflight['episodes'], frames=preflight['frames'], fps=spec['fps'],
            state_dim=spec['state'], action_dim=spec['action'], horizon=spec['horizon'],
            tactile=spec['tactile'], critical_imports=preflight['critical_imports'],
            module_origins=preflight['modules'], foreign_venv_modules=preflight['foreign_venv_modules'],
            samples=preflight['samples'], model_constructed=preflight['model_constructed'],
            training_started=preflight['training_started'],
            removed_foreign_environment_paths=plan['removed_foreign_environment_paths'],
            explicit_recovered_python_dependencies=plan.get('explicit_recovered_python_dependencies', []),
            source_manifest_sha256=plan['source_manifest_sha256'],
            preflight_sha256=digest(preflight_file), launch_plan_sha256=digest(plan_file)))
    snapshots = {}
    for snapshot in ('native_v4_cpu_latest', 'native_v4_cpu_retry'):
        directory = root / 'toolkit' / snapshot
        snapshots[snapshot] = {name: digest(directory / name)
                               for name in ('run.py', 'materialize.py', 'provenance.json')}
    passed = (len(cases) == 16 and all(row['returncode'] == 0 and row['passed']
              and not row['foreign_venv_modules'] and not row['model_constructed']
              and not row['training_started'] for row in cases))
    return dict(schema='humanoiddojo-native-v4-cpu-preflight-v1', passed=passed,
        passed_cases=sum(row['returncode'] == 0 and row['passed'] for row in cases), total_cases=len(cases),
        source_root=str(root), source_snapshots_sha256=snapshots, cases=cases, history=history,
        dependency_repairs=[
            'pi05: explicitly add identical recovered openpi-client/src; old editable pointer is not a Conda dependency.',
            'XiaomiXR1 Real: explicitly include original Dex vendored torchdata; original default wrapper currently cannot import it.'
        ], scope=dict(cpu_only=True, cuda_visible_devices='', critical_imports=True,
                      four_task_first_rgb_state_action_samples=True,
                      tactile_read_for_tac=True, nonzero_contact_or_neural_use_proven=False,
                      full_raw_dataset_checksums_verified=False, model_weights_loaded=False,
                      neural_forward=False, training=False, closed_loop=False,
                      real_hardware_connected=False, old_environment_equivalence=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Refusing to replace an existing evidence report')
    report = collect(args.root)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(passed=report['passed'], passed_cases=report['passed_cases'],
                          total_cases=report['total_cases'], report=str(args.output), sha256=digest(args.output))))
