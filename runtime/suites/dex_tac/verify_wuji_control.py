"""Compare original and repository Wuji104 control with CPU SONIC only.

Uses four original frozen trial-zero states and the original standing/finger
motion check. No renderer, VLA task policy, DDS or hardware process is started.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate import initial_pins

REPO = Path(__file__).resolve().parents[3]
SCORING = REPO/'extensions/scoring'
CONTROL = REPO/'runtime/scene-bundles/fivefinger-render-control'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def verify_resources(args):
    manifest = read(REPO/'resources/scene-bundles/fivefinger-render-control.json')
    pins = {row['path']: row for row in manifest['code_files']+manifest['asset_files']}
    # All live code and small hand-provenance assets are checked. The massive
    # rendering USD/mesh bundle is neither required nor claimed verified here.
    for row in manifest['code_files']:
        if row['path'].startswith('bundle/python/'):
            original = args.reference_root/row['source']
            candidate = REPO/row['source']
            for path in (original, candidate):
                if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
                    raise ValueError('Original control source identity mismatch: '+str(path))
    for relative in ['SOURCE.json', 'body/mjcf/left.xml', 'body/mjcf/right.xml']:
        name = 'python/g1_wuji/assets/'+relative
        row = pins['bundle/'+name]
        if sha(args.original_bundle/name) != row['sha256']:
            raise ValueError('Original Wuji hand provenance differs: '+name)
    for row in read(CONTROL/'DELIVERY.json')['external_dependencies']:
        if row['path'].endswith(('.onnx', '.onnx.data')):
            path = args.sonic/row['path'].removeprefix('sonic/')
            if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
                raise ValueError('SONIC model differs from original Wuji release pin')
    for relative in ['gear_sonic_deploy/g1/g1_29dof_with_hand.xml',
                     'gear_sonic_deploy/policy/release/observation_config.yaml']:
        path = args.original_bundle/'sonic'/relative
        if sha(args.sonic/relative) != sha(path):
            raise ValueError('SONIC configuration differs from original Wuji bundle')


def worker(args, output):
    import mujoco
    import numpy as np
    import onnxruntime
    manifest = read(REPO/'resources/scene-bundles/fivefinger-render-control.json')
    folder = output/'bundle/python'
    # Reconstruct the installer's merged package topology. In particular,
    # g1_wuji/__init__.py and tactile.py come from the CPU source selection,
    # while g1_wuji/scene.py comes from the control source selection.
    for row in manifest['code_files']:
        if row['path'].startswith('bundle/python/'):
            source = (args.reference_root if args.side == 'before' else REPO)/row['source']
            target = output/row['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
    for row in manifest['asset_files']:
        if not row['path'].startswith('bundle/python/'):
            continue
        target = output/row['path']
        if target.exists():
            if sha(target) != row['sha256']:
                raise ValueError('Code/asset selection conflict: '+row['path'])
            continue
        candidates = [root/row['path'].removeprefix('bundle/') for root in [args.original_bundle,args.scenes]]
        source = next((p for p in candidates if p.is_file() and sha(p) == row['sha256']), None)
        if source is None:
            raise ValueError('Missing original hand/tactile asset: '+row['path'])
        target.parent.mkdir(parents=True,exist_ok=True)
        target.symlink_to(source)
    sys.path[:0] = [str(folder), str(args.scenes/'python')]
    import control_runtime as runtime
    # Only resource locations are rebound. All functions execute the original
    # pinned source bytes. No write is made to either original resource tree.
    (output/'bundle/sonic').symlink_to(args.sonic, target_is_directory=True)
    spec = next(row for row in read(SCORING/'scene-tasks.json')['tasks'] if row['id'] == args.task)
    if sha(args.scenes/spec['model']) != spec['model_sha256']:
        raise ValueError('Model differs from original frozen Wuji task')
    initial_pin=initial_pins(args.initial_state_version)[spec['cases'][0]['initial']]
    if sha(args.scenes/spec['cases'][0]['initial']) != initial_pin['sha256']:
        raise ValueError('Initial state differs from original frozen Wuji task/trial')
    env, adapter = runtime.environment(args.task, 0)
    model, data = env.model, env.data
    encoder = runtime.SonicMotionEncoder(sonic_root=args.sonic)
    controller = runtime.SonicPolicyBackend(model, data, adapter, sonic_root=args.sonic)
    before = data.qpos.copy()
    for invalid in (np.zeros(103), np.full(104, np.nan)):
        try:
            runtime.control_step(env, adapter, controller, invalid)
        except ValueError:
            pass
        else:
            raise ValueError('Invalid action was accepted')
    assert np.array_equal(before, data.qpos) and controller.policy_ticks == 0
    q = np.tile(data.qpos[adapter.qa], (10,1))
    dq = np.zeros_like(q)
    root_quat = slice(adapter.rootqa+3, adapter.rootqa+7)
    quats = np.tile(data.qpos[root_quat], (10,1))
    encoder.reset_heading(quats[0], quats[0])
    hands = data.qpos[adapter.hand_qa].copy()
    sensor = runtime.fivefinger.tactile_sensor(model, data, args.task, 50)
    trace = {key: [] for key in ['state72', 'qpos', 'qvel', 'qacc_warmstart', 'ctrl',
              'actuator_force', 'qfrc_constraint', 'cfrc_ext', 'time', 'token64', 'command219',
              'decoder_observation994', 'decoder_raw_action29', 'tactile']}
    metrics = []
    try:
        for tick in range(150):
            token, _ = encoder.encode_g1(q, dq, quats, data.qpos[root_quat], playing=False)
            offset = 0. if tick < 100 else .04*np.sin(np.pi*(tick-100)/49)
            command, diagnostics = runtime.control_step(env, adapter, controller, np.r_[token, hands+offset])
            state = runtime.state72(env, adapter)
            tactile = sensor.sample()
            assert state.shape == (72,) and tactile.shape == (2,1,24,32)
            assert np.isfinite(tactile).all() and tactile.min() >= 0 and tactile.max() <= 1
            assert np.array_equal(data.ctrl[adapter.hand_ids], adapter.hand_targets)
            assert np.all(data.ctrl[adapter.acts] >= adapter.limits[:,0]-1e-10)
            assert np.all(data.ctrl[adapter.acts] <= adapter.limits[:,1]+1e-10)
            for key in ['qpos','qvel','qacc_warmstart','ctrl','actuator_force','qfrc_constraint','cfrc_ext']:
                trace[key].append(getattr(data, key).copy())
            for key, value in [('state72',state),('time',float(data.time)),('token64',token),
                               ('command219',command),('decoder_observation994',diagnostics['observation994']),
                               ('decoder_raw_action29',diagnostics['raw_action29']),('tactile',tactile)]:
                trace[key].append(value)
            metrics.append(dict(tick=tick, pelvis_z=float(data.xpos[adapter.pelvis,2]),
                                upright=float(data.xmat[adapter.pelvis].reshape(3,3)[2,2])))
            if tick == 99:
                hand_start = data.qpos[adapter.hand_qa].copy()
        assert abs(float(data.time)-3.) < 1e-8 and controller.policy_ticks == 150
        response = np.max(np.abs(np.asarray(trace['qpos'])[100:,adapter.hand_qa]-hand_start), axis=0)
        assert min(float(response[:20].max()), float(response[20:].max())) >= 1e-4
        np.savez_compressed(output/'trace.npz', **{key:np.asarray(value) for key,value in trace.items()})
        write(output/'verification.json', dict(status='passed', side=args.side, task=args.task,
              trial=0, model_sha256=spec['model_sha256'], initial_sha256=initial_pin['sha256'],initial_state_version=args.initial_state_version,
              physics_steps=3000, control_ticks=150, physics_dt=.001, control_hz=50,
              state_dim=72, action_dim=104, body_channels=29, hand_channels=40,
              left_hand_response_max_rad=float(response[:20].max()), right_hand_response_max_rad=float(response[20:].max()),
              min_pelvis_z=min(row['pelvis_z'] for row in metrics), min_upright=min(row['upright'] for row in metrics),
              python=sys.version, mujoco=mujoco.__version__, numpy=np.__version__, onnxruntime=onnxruntime.__version__,
              encoder=encoder.provenance, controller=controller.provenance,
              trace_sha256=sha(output/'trace.npz'), source_sha256=sha(folder/'control_runtime.py'),
              formal_policy_rollout=False, formal_denominator=0,
              scope='Original CPU SONIC frozen-pose hold and small finger motion; no VLA, renderer, DDS, hardware or task-success acceptance.'))
    finally:
        encoder.close()
        controller.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-bundle', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True,
                        help='Unchanged reference Git archive/checkout, never the candidate itself')
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--sonic', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--initial-state-version',choices=['fixed-delivery','english-assets'],default='fixed-delivery')
    parser.add_argument('--task', choices=['S01','S02','S03','S04'], help=argparse.SUPPRESS)
    parser.add_argument('--side', choices=['before','after'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    for key in ['original_bundle','reference_root','scenes','sonic']:
        setattr(args,key,getattr(args,key).resolve(strict=True))
    if args.reference_root == REPO or args.reference_root.is_relative_to(CONTROL):
        parser.error('Reference source must be a separate frozen checkout/archive')
    output = args.output.absolute()
    if output.exists() or output.is_symlink() or any(
            output.resolve().is_relative_to(p) or p.is_relative_to(output.resolve())
            for p in [args.original_bundle,args.reference_root,args.scenes,args.sonic,CONTROL]):
        parser.error('Use a new output separate from all sources and resources')
    verify_resources(args)
    output.mkdir(parents=True)
    if args.side:
        worker(args, output)
        return
    import numpy as np
    comparisons = []
    for task in ['S01','S02','S03','S04']:
        results = []
        for side in ['before','after']:
            target = output/(task+'-'+side)
            command = [sys.executable,'-I','-B',str(Path(__file__).absolute()),
                       '--original-bundle',str(args.original_bundle),'--scenes',str(args.scenes),
                       '--reference-root',str(args.reference_root),
                       '--sonic',str(args.sonic),'--output',str(target),'--task',task,'--side',side]
            command+=['--initial-state-version',args.initial_state_version]
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                               MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
            with (output/(task+'-'+side+'.log')).open('w') as log:
                result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(task+' '+side+' control check failed; inspect its log')
            results.append(read(target/'verification.json'))
        with np.load(output/(task+'-before')/'trace.npz') as before, np.load(output/(task+'-after')/'trace.npz') as after:
            assert set(before.files) == set(after.files)
            fields = {key:bool(np.array_equal(before[key],after[key])) for key in before.files}
            if not all(fields.values()):
                raise ValueError('Original/repository control traces differ: '+str(fields))
        comparisons.append(dict(task=task, exact_fields=fields, before=results[0], after=results[1]))
        print(json.dumps(dict(task=task,status='passed',trace_fields_equal=True)),flush=True)
    write(output/'verification.json', dict(schema='humanoiddojo-wuji104-cpu-sonic-comparison-v1',status='passed',
          comparisons=comparisons, tasks=4, trials_per_task=1, control_ticks_per_trial=150, physics_steps_per_trial=3000,
          original_vs_repository_exact=True,initial_state_version=args.initial_state_version, formal_denominator=0, formal_policy_rollout=False,
          formal_suite_accepted=False, gpu_used=False, renderer_used=False, hardware_used=False,
          source_sha256=sha(Path(__file__)),
          scope='Same-interpreter original locked public Wuji104 CPU SONIC controller vs repository source and explicit resource path bindings. Four frozen trial-zero scripted hold/finger checks, not VLA task trials or a formal SR.'))


if __name__ == '__main__':
    main()
