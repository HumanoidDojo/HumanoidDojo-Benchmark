"""Audit all 80 frozen Wuji cases with original state/tactile/scoring code.

One uncontrolled physics step per case checks measurement availability and
observer nonmutation. This does not execute a policy, SONIC or a task trial.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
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


def checked(root, row):
    path = root/row['path'].removeprefix('bundle/')
    if not path.is_file() or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
        raise ValueError('Scene source/resource identity mismatch: '+str(path))


def worker(args, scenes, output):
    import mujoco
    import numpy as np
    from types import SimpleNamespace
    manifest = json.loads((REPO/'resources/scene-bundles/fivefinger-cpu.json').read_text())
    for row in manifest['code_files']:
        if row['path'].removeprefix('bundle/').startswith('python/'):
            checked(scenes, row)
    specs = json.loads((PACKAGE/'scene-tasks.json').read_text())['tasks']
    spec = next(x for x in specs if x['id'] == args.task)
    sys.path[:0] = [str(scenes/'python'), str(PACKAGE/'python')]
    os.environ['HUMANOIDDOJO_SCORING_NATIVE'] = str(args.native_library.absolute())
    import fivefinger
    import scoring
    from dense_reader import NativeSnapshot
    scoring.activate('fivefinger')
    from g1_stage_runtime import StageRuntime
    interface = json.loads((REPO/'runtime/scene-bundles/fivefinger-render-control/control-interface.json').read_text())
    model_file = scenes/spec['model']
    assert sha(model_file) == spec['model_sha256']
    model = fivefinger.load_model(args.task)
    data = mujoco.MjData(model)
    assert model.nu == 69 and abs(float(model.opt.timestep)-.001) < 1e-12
    names = interface['state72']['fields']
    qa = [int(model.joint('g1_'+name).qposadr[0]) for name in names[0]['order']]
    hand_qa = [int(model.joint(name).qposadr[0]) for name in names[1]['order']]
    pelvis = model.body('g1_pelvis').id
    contracts = {}
    for rate, relative in spec['tactile_contracts'].items():
        row = next(x for x in manifest['code_files'] if x['path'] == 'bundle/'+relative)
        checked(scenes, row)
        contracts[rate] = sha(scenes/relative)
    native = NativeSnapshot()
    rows = []
    for trial, case in enumerate(spec['cases']):
        assert trial == case['trial'] and sha(scenes/case['initial']) == case['initial_sha256']
        receipt = json.loads((scenes/case['case']).read_text())
        assert receipt['task'] == args.task and receipt['trial'] == trial
        assert receipt['sha256'] == case['initial_sha256'] and receipt['seed'] == case['seed']
        fivefinger.restore(model, data, args.task, trial)
        state = np.r_[data.qpos[qa], data.qpos[hand_qa],
                      data.xmat[pelvis].reshape(3,3).T@np.array([0.,0.,-1.])].astype(np.float32)
        assert state.shape == (72,) and np.isfinite(state).all() and np.isfinite(data.ctrl).all()
        assert np.isfinite(data.qvel).all()
        sensor30 = fivefinger.tactile_sensor(model, data, args.task, 30)
        sensor50 = fivefinger.tactile_sensor(model, data, args.task, 50)
        tactile30, tactile50 = sensor30.sample(), sensor50.sample()
        assert tactile30.shape == tactile50.shape == (2,1,24,32)
        assert tactile30.dtype == tactile50.dtype == np.float32
        assert np.isfinite(tactile30).all() and np.isfinite(tactile50).all()
        assert np.array_equal(tactile30, tactile50) and tactile30.min() >= 0 and tactile30.max() <= 1
        wrapped = scoring.create_live(args.task, model, data, output, max_control_steps=1)
        direct = StageRuntime(SimpleNamespace(model=model, data=data, task=dict(
            id=scoring.ALIASES[args.task], instruction=spec['prompt'])), output, max_control_steps=1)
        before = native.pack(model, data)
        wrapped.start(); direct.start()
        assert before == native.pack(model, data), 'Observer initialization changed native state'
        mujoco.mj_step(model, data)
        before = native.pack(model, data)
        wrapped.capture_step(); direct.capture_step()
        assert before == native.pack(model, data), 'Observer update changed native state'
        left, right = wrapped.snapshot(), direct.snapshot()
        keys = ['phases','status','official_score','config_sha256','captured_physics_steps',
                'termination_reason','physical_condition_version','observation']
        for key in keys:
            assert left[key] == right[key], 'Original/wrapper discrepancy: '+key
        assert left['captured_physics_steps'] == 1 and left['control_substeps'] == 20
        assert not left['observation']['unavailable'], 'Original physical measurement is unavailable'
        wrapped.finish('interrupted'); direct.finish('interrupted')
        assert wrapped.snapshot()['official_score'] is None
        rows.append(dict(task=args.task, trial=trial, initial_sha256=case['initial_sha256'],
                         case_sha256=sha(scenes/case['case']), seed=case['seed'],
                         state72_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
                         tactile_shape=list(tactile30.shape), tactile_rates_equal_on_same_state=True,
                         tactile30_sha256=hashlib.sha256(tactile30.tobytes()).hexdigest(),
                         original_observer_available=True, original_vs_wrapper_equal=True,
                         observer_did_not_mutate_native_state=True,
                         physics_steps=1, physics_dt=.001,
                         score_protocol=left['score_policy_version'],
                         physical_condition_version=left['physical_condition_version'],
                         scoring_config_sha256=left['config_sha256'],
                         official_score=None, formal_policy_rollout=False))
    report = dict(status='passed', task=args.task, cases=len(rows), checks=rows,
                  model_sha256=spec['model_sha256'], tactile_contract_sha256=contracts,
                  scoring_source_lock_sha256=sha(PACKAGE/'source-lock.json'),
                  scope='All frozen case identities, state72, native tactile and scoring observer probe. One uncontrolled physics step per case; no SONIC/policy/renderer/task-trial acceptance.')
    (output/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(task=args.task, cases=len(rows), status='passed')), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--native-library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', choices=['S01','S02','S03','S04'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    scenes = args.scenes.resolve(strict=True)
    output = args.output.absolute()
    if output.exists() or any(output.resolve().is_relative_to(x) or x.is_relative_to(output.resolve())
                              for x in (PACKAGE, scenes)):
        parser.error('Use a new output separate from scene/scoring sources')
    output.mkdir(parents=True)
    if args.task:
        worker(args, scenes, output)
        return
    results = []
    for task in ['S01','S02','S03','S04']:
        command = [sys.executable,'-I','-B',str(Path(__file__).absolute()),'--scenes',str(scenes),
                   '--native-library',str(args.native_library.absolute()),'--output',str(output/task),'--task',task]
        with (output/(task+'.log')).open('w') as log:
            result = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(task+' case audit failed; see '+str(output/(task+'.log')))
        results.append(json.loads((output/task/'verification.json').read_text()))
    report = dict(schema='humanoiddojo-wuji-all-frozen-cases-v1',status='passed',tasks=4,
                  cases=sum(r['cases'] for r in results),results=results,formal_policy_rollout=False,
                  covers=['Dex Wuji four tasks','Tac Wuji four-task subset'],
                  gripper_subset_included=False,closed_loop_accepted=False,
                  scope='80 case identities and one uncontrolled physical measurement step per case; no policy, SONIC, renderer or task success-rate acceptance.')
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status='passed',tasks=4,cases=report['cases'],closed_loop_accepted=False)),flush=True)


if __name__ == '__main__':
    main()
