"""Probe all frozen gripper cases using the original archive scoring release.

This performs one uncontrolled physics step per case. It neither runs a policy
nor certifies a closed-loop trial. Original terminal outcomes are not generated.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[1]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def plain(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(type(value).__name__)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, default=plain, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets-manifest', type=Path, required=True)
    parser.add_argument('--capture-config', type=Path, required=True)
    parser.add_argument('--service-dir', type=Path, required=True)
    parser.add_argument('--legacy-source', type=Path, required=True)
    parser.add_argument('--legacy-replay', type=Path, required=True)
    parser.add_argument('--native-library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protected = [PACKAGE, args.legacy_source.resolve(), args.service_dir.resolve(),
                 args.assets_manifest.resolve().parent]
    output = args.output.absolute()
    if output.exists() or output.is_symlink() or any(
            output.resolve().is_relative_to(p) or p.is_relative_to(output.resolve()) for p in protected):
        parser.error('Use a new output separate from original sources and resources')
    pins = json.loads((PACKAGE/'vendor/gripper/scorer-pins.json').read_text())
    legacy = args.legacy_source.resolve(strict=True)
    for relative, expected in pins.items():
        if sha(legacy/relative) != expected:
            raise ValueError('Original scoring source identity mismatch: '+relative)
    if sha(args.legacy_replay) != sha(PACKAGE/'vendor/gripper/replay_batch.py'):
        raise ValueError('Original archive replay source differs from the pinned source')
    config = json.loads(args.capture_config.read_text())
    assets = json.loads(args.assets_manifest.read_text())
    # The prepared manifest relocates files; it is not itself the authority for
    # what constitutes an original frozen case. Bind every model/initial/seed
    # to the unchanged public installer inventory independently.
    frozen_path = REPO/'runtime/scene-bundles/full40-render-control/task-assets.json'
    installation = json.loads((REPO/'resources/scene-bundles/full40-render-control.json').read_text())
    frozen_pin = next(row for row in installation['code_files']
                      if row['source'] == str(frozen_path.relative_to(REPO)))
    if sha(frozen_path) != frozen_pin['sha256'] or frozen_path.stat().st_size != frozen_pin['bytes']:
        raise ValueError('Original frozen task identity inventory differs from installer pin')
    frozen = {row['runtime_task']: row for row in json.loads(frozen_path.read_text())}
    # Keep the untouched archive modules ahead of the migrated modules. The CLI
    # comparison below runs in a fresh isolated process, never this namespace.
    sys.path[:0] = [str(legacy/'robocasa-tools'), str(legacy/'humanoidbench'),
                   str(legacy/'robosuite'), str(args.service_dir), config['batch_dir'],
                   config['scoring_dir'], config['controller_dir'], str(PACKAGE/'python')]
    os.environ['HUMANOIDDOJO_SCORING_NATIVE'] = str(args.native_library.absolute())
    import mujoco
    import numpy as np
    from dense_reader import NativeSnapshot
    from native_worker import load_environment, restore
    from g1_humanoidbench_bridge import SonicAdapter
    from g1_scoring_observer import SceneScoringObserver
    from g1_task_scoring import TaskScorer, _refresh
    tree = ast.parse(args.legacy_replay.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'stage_snapshot')
    namespace = {'_refresh': _refresh}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(args.legacy_replay), 'exec'), namespace)
    finish = namespace['stage_snapshot']
    snapshot = NativeSnapshot()
    binding = json.loads((PACKAGE/'gripper-protocol.json').read_text())
    output.mkdir(parents=True)
    evidence = output/'evidence'
    evidence.mkdir()
    rows, originals, checks = [], [], []
    for task in binding['tasks']:
        asset = assets['tasks'][task]
        expected = frozen[task]
        if (len(asset['cases']) != 20 or sha(asset['model']) != asset['model_sha256']
                or asset['model_sha256'] != expected['model_sha256']):
            raise ValueError('Expected all twenty original cases and admitted model: '+task)
        with load_environment(asset) as env:
            adapter = SonicAdapter(env, Path(config['sonic_root']))
            assert env.model.nu == 43 and abs(float(env.model.opt.timestep)-.002) < 1e-12
            for trial, case in enumerate(asset['cases']):
                admitted = expected['initial_states'][trial]
                if (admitted['trial'] != trial or case['sha256'] != admitted['sha256']
                        or case['episode_seed'] != admitted['seed']):
                    raise ValueError('Prepared case differs from original frozen task/trial')
                receipt = json.loads(Path(case['manifest']).read_text())
                if sha(case['path']) != case['sha256']:
                    raise ValueError('Initial state source mismatch')
                # Preserve original case identity without relying on filename order.
                if (receipt.get('case_id') != case['case_id'] or receipt.get('task') != task
                        or receipt.get('episode_seed') != case['episode_seed']):
                    raise ValueError('Frozen case receipt identity mismatch')
                restore(env, adapter, case)
                state = np.r_[env.data.qpos[adapter.qa],
                              env.data.xmat[adapter.pelvis].reshape(3,3).T@np.array([0.,0.,-1.])].astype(np.float32)
                assert state.shape == (46,) and np.isfinite(state).all()
                assert np.isfinite(env.data.qvel).all() and np.isfinite(env.data.ctrl).all()
                before = snapshot.pack(env.model, env.data)
                observer = SceneScoringObserver(env).start()
                scorer = TaskScorer(task, mode='autonomous')
                scorer.start(float(env.data.time))
                assert before == snapshot.pack(env.model, env.data), 'Observer start mutated native state'
                mujoco.mj_step(env.model, env.data)
                before = snapshot.pack(env.model, env.data)
                observer.capture_step()
                observed = observer.observe_final()
                assert before == snapshot.pack(env.model, env.data), 'Observer read mutated native state'
                observed['scored_step'] = 1
                score = scorer.update(observed)
                reason = ('system_error' if score.get('execution_valid') is False else
                          'terminated' if score.get('terminated') else 'archive_end')
                result = finish(observer, scorer, observed, 1, reason)
                assert observed.get('valid') is not False and result['execution_valid'] is not False
                assert not result['required_missing'], 'Required original measurement is unavailable'
                episode = task+'-cpu-probe-'+str(trial).zfill(2)
                rows.append(dict(episode_id=episode, task_id=task,
                                 numbering_version='runtime-full40-20261203-snapshot',
                                 protocol=binding['protocol'], observer_source_sha256=pins['robocasa-tools/g1_scoring_observer.py'],
                                 start_sim_time=0., observations=[observed], finish_reason='archive_end'))
                originals.append(dict(episode_id=episode, result=result))
                checks.append(dict(task=task, trial=trial, case_id=case['case_id'], seed=case['episode_seed'],
                                   model_sha256=asset['model_sha256'], initial_sha256=case['sha256'],
                                   case_sha256=sha(case['manifest']), state46_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
                                   original_observer_available=True, observer_did_not_mutate_native_state=True,
                                   physics_steps=1, physics_dt=.002, formal_policy_rollout=False))
    for path, values in [(evidence/'observations.jsonl', rows), (output/'original-results.jsonl', originals)]:
        path.write_text(''.join(json.dumps(v, default=plain, allow_nan=False)+'\n' for v in values))
    command = [sys.executable, '-I', '-B', str(PACKAGE/'score.py'), '--suite', 'tac', '--variant', 'gripper',
               '--input', str(evidence), '--output', str(output/'native-cli')]
    subprocess.run(command, check=True)
    actual = [json.loads(line) for line in (output/'native-cli/scores.jsonl').read_text().splitlines()]
    assert len(actual) == len(originals) == 80
    for old, new in zip(originals, actual):
        assert old['episode_id'] == new['episode_id'] and old['result'] == new['result'], 'Original/native replay mismatch'
    original_manifest = {r['path']: r for r in json.loads((legacy/'MANIFEST.json').read_text())}
    imported = []
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.is_relative_to(legacy) and path.suffix == '.py':
            relative = str(path.relative_to(legacy))
            row = original_manifest[relative]
            assert sha(path) == row['sha256'], 'Imported original module differs from release manifest'
            imported.append(dict(path=relative, sha256=row['sha256']))
    write(output/'verification.json', dict(schema='humanoiddojo-gripper-all-frozen-cases-v1', status='passed',
          python=platform.python_version(), mujoco=mujoco.__version__, numpy=np.__version__, tasks=4, cases=80,
          protocol=binding['protocol'], source_pins=pins, imported_original_sources=sorted(imported, key=lambda r:r['path']),
          legacy_replay_sha256=sha(args.legacy_replay), assets_manifest_sha256=sha(args.assets_manifest),
          frozen_task_assets_sha256=sha(frozen_path),
          observations_sha256=sha(evidence/'observations.jsonl'), original_vs_native_exact_json=True,
          closed_loop_accepted=False, formal_policy_rollout=False, terminal_outcome_generated=False,
          checks=checks, scope='All eighty initial identities, state46, original physical observer nonmutation and original archive finalizer vs native CLI. One uncontrolled step per case, no policy/SONIC/renderer or task SR acceptance.'))
    print(json.dumps(dict(status='passed', tasks=4, cases=80, closed_loop_accepted=False)))


if __name__ == '__main__':
    main()
