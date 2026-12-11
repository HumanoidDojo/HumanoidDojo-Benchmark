"""Conda path binding to frozen Full40 gripper control, independent of Wuji104."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PUBLIC = {'I01': 'I01', 'H05': 'H04', 'O03': 'O02', 'R06': 'R05'}
PROTOCOL = 'dex3_margin_aware_contact_depth_v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def assemble_control(output, sonic, source_root=REPO):
    """Copy only hash-selected original CPU source; never execute archive code."""
    output = Path(output).absolute()
    source_root = Path(source_root).resolve(strict=True)
    sonic = Path(sonic).resolve(strict=True)
    if output.exists() or output.is_symlink() or output.is_relative_to(source_root) or source_root.is_relative_to(output):
        raise ValueError('Use a new private control directory outside the selected source tree')
    manifest = read(REPO / 'resources/scene-bundles/full40-render-control.json')
    rows = [row for row in manifest['code_files'] if row['path'] in (
        'bundle/python/full40.py', 'bundle/task-numbering.json') or row['path'].startswith((
        'bundle/runtime_assets/tools/', 'bundle/runtime_assets/humanoidbench/',
        'bundle/runtime/guobench/vendor/boxlift/tools/'))]
    if not rows:
        raise ValueError('Original CPU source inventory is empty')
    for row in rows:
        source = source_root / row['source']
        if source.stat().st_size != row['bytes'] or sha(source) != row['sha256']:
            raise ValueError('Frozen gripper control source mismatch: ' + row['source'])
    # Encoder/decoder/config identities are the original Full40 dependencies.
    pins = read(REPO / 'runtime/scene-bundles/full40-render-control/DELIVERY.json')
    checked = []
    for row in pins['external_dependencies']:
        relative = row['path']
        if relative.startswith('runtime_assets/sonic/') and relative.endswith(('.onnx', '.onnx.data', '.yaml', '.xml')):
            path = sonic / relative.removeprefix('runtime_assets/sonic/')
            if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
                raise ValueError('Original Full40 SONIC dependency differs: ' + relative)
            checked.append(row)
    xml = next(row for row in manifest['asset_files'] if row['path'] == 'bundle/runtime_assets/sonic/gear_sonic_deploy/g1/g1_29dof_with_hand.xml')
    if sha(sonic / 'gear_sonic_deploy/g1/g1_29dof_with_hand.xml') != xml['sha256']:
        raise ValueError('Original Full40 SONIC motor configuration differs')
    for row in rows:
        target = output / row['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source_root / row['source']).read_bytes())
    (output / 'bundle/runtime_assets/sonic').symlink_to(sonic, target_is_directory=True)
    return output / 'bundle', dict(source_files=len(rows), source_root=str(source_root),
                                  source_inventory_sha256=sha(REPO / 'resources/scene-bundles/full40-render-control.json'),
                                  sonic_dependencies=checked, motor_xml_sha256=xml['sha256'])


def load_control(bundle):
    path = Path(bundle) / 'python/full40.py'
    spec = importlib.util.spec_from_file_location('_gripper_frozen_full40', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def environment(runtime, public_task, scenes, trial=0):
    if public_task not in PUBLIC or type(trial) is not int or trial not in range(20):
        raise ValueError('Select an admitted Tac gripper task and frozen trial0..19')
    native = PUBLIC[public_task]
    pins = next(row for row in read(REPO / 'runtime/scene-bundles/full40-render-control/task-assets.json')
                if row['runtime_task'] == native)
    initial = pins['initial_states'][trial]
    folder = Path(scenes) / native
    source_inventory=next(row for row in read(REPO/'resources/scene-bundles/full40-render-control.json')['code_files'] if row['path']=='bundle/resources/scene-files.json')
    inventory=REPO/source_inventory['source']
    if inventory.stat().st_size!=source_inventory['bytes'] or sha(inventory)!=source_inventory['sha256']:raise ValueError('Original task metadata inventory version differs')
    task_file=next(row for row in read(inventory)['files'] if row['path']==native+'/task.json')
    if (folder/'task.json').stat().st_size!=task_file['bytes'] or sha(folder/'task.json')!=task_file['sha256']:raise ValueError('Task configuration differs from the original frozen archive')
    if sha(folder / 'model.mjb') != pins['model_sha256'] or sha(folder / f'initial-{trial:02d}.npz') != initial['sha256']:
        raise ValueError('Task model/initial state differs from the original frozen bank')
    env, adapter, spec, case = runtime.environment(public_task, scenes, trial)
    if spec['task_id'] != native or case['sha256'] != initial['sha256'] or case['episode_seed'] != initial['seed']:
        raise ValueError('Loaded task/case identity differs from the original frozen bank')
    if env.model.nu != 43 or abs(float(env.model.opt.timestep) - .002) > 1e-12:
        raise ValueError('Expected original gripper43 motor / 500Hz physics model')
    return env, adapter, spec, case


def state46(env, adapter):
    import numpy as np
    result = np.r_[env.data.qpos[adapter.qa],
                   env.data.xmat[adapter.pelvis].reshape(3, 3).T @ np.array([0., 0., -1.])].astype(np.float32)
    if result.shape != (46,) or not np.isfinite(result).all():
        raise ValueError('Expected full physical state46 (body29, thumb-first hands14, gravity3)')
    return result


def collect_state46(env, adapter):
    """The original collect_trial raw-state gravity calculation, unchanged."""
    import numpy as np
    from sonic_policy_backend import native_gravity_direction
    gravity=native_gravity_direction(env.data.qpos[adapter.rootqa+3:adapter.rootqa+7])
    result=np.asarray(np.r_[env.data.qpos[adapter.qa],gravity],dtype='<f4')
    if result.shape!=(46,) or not np.isfinite(result).all():raise ValueError('Complete original collect state46 required')
    return result
