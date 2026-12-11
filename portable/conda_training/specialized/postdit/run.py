"""Opt-in Conda execution of the hash-verified original four-task Wuji branch.

Only filesystem/resource bindings change. Original data counts, native horizons,
8 GPUs, training scope, precision and optimizer choices remain in the source.
"""
import argparse
import ast
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TASKS = ['S01', 'S02', 'S03', 'S04']


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def verified_sources():
    manifest = json.loads((HERE / 'provenance.json').read_text())
    files = manifest['files']
    expected = {row['path'] for row in files}
    actual = {path.relative_to(HERE / 'source').as_posix() for path in (HERE / 'source').rglob('*') if path.is_file() and path.suffix in ['.py', '.json']}
    if actual != expected:
        raise ValueError('Restored original source file set differs')
    for row in files:
        path = HERE / 'source' / row['path']
        if path.stat().st_size != row['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Restored original source integrity mismatch: ' + row['path'])
    return files


class BindExplicitPaths(ast.NodeTransformer):
    """Replace only absolute path literals with explicit, reviewed boundaries."""
    def __init__(self, bindings):
        self.bindings = sorted(bindings.items(), key=lambda item: -len(item[0]))
        self.changes = []

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            for old, new in self.bindings:
                if node.value == old or node.value.startswith(old + '/'):
                    value = new + node.value[len(old):]
                    self.changes.append({'line': node.lineno, 'old': node.value, 'new': value})
                    return ast.copy_location(ast.Constant(value), node)
        return node


def materialize(output, model, repo=REPO, stop_after_updates=None, smoke_selection=None, smoke_variant='fivefinger'):
    files = verified_sources()
    root = output / 'source'
    shutil.copytree(HERE / 'source', root)
    if model == 'Psi0':
        shutil.copytree(repo / 'benchmark/sources/models/Psi0/src/psi', root / 'overlay/psi/code/psi', dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    else:
        spec = importlib.util.spec_from_file_location('specialized_xr1_source', repo / 'portable/xr1/prepare.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        source = module.prepare(repo, output / 'shared-xr1')
        shutil.copytree(source / 'source', root / 'overlay/xr1/source', dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    # Reapply the verified original differences over the shared frozen source.
    for row in files:
        path = root / row['path']
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / 'source' / row['path'], path)
    bindings = {
        '/gaozt-test1/guoerxin/guobench/models/XR-1': str(root / 'overlay/xr1'),
        '/gaozt-test1/guoerxin/guobench/models/Psi0': str(repo / 'benchmark/sources/models/Psi0'),
    }
    changes = []
    # Binding is limited to the restored adapters, never a tensor/hyperparameter edit.
    for row in files:
        path = root / row['path']
        if path.suffix != '.py':
            continue
        binder = BindExplicitPaths(bindings)
        tree = ast.fix_missing_locations(binder.visit(ast.parse(path.read_text())))
        if binder.changes:
            path.write_text(ast.unparse(tree) + '\n')
            changes.append({'path': row['path'], 'bindings': binder.changes})
        compile(path.read_text(), str(path), 'exec')
    write(output / 'source-bindings.json', {'source_manifest': str(HERE / 'provenance.json'),
                                          'changes': changes, 'algorithm_changes': False, 'python': sys.version})
    helper_spec=importlib.util.spec_from_file_location('native_private_stop_control',HERE/'stop_control.py')
    helper=importlib.util.module_from_spec(helper_spec);helper_spec.loader.exec_module(helper)
    helper.apply(root,model,stop_after_updates)
    if smoke_selection is not None:
        spec=importlib.util.spec_from_file_location('private_complete_episode_binding',HERE/'smoke_context.py')
        smoke=importlib.util.module_from_spec(spec);spec.loader.exec_module(smoke)
        smoke.apply(root,model,smoke_selection,smoke_variant)
    return root


def data_contract(root, fps, tactile):
    spec=importlib.util.spec_from_file_location('complete_episode_contract',HERE/'smoke_context.py')
    smoke=importlib.util.module_from_spec(spec);spec.loader.exec_module(smoke)
    selection=smoke.contract(root,fps,TASKS)
    sources = [root / task / f'{fps}hz' for task in TASKS]
    frames = 0
    contracts = []
    for i,data in enumerate(sources):
        info = json.loads((data / 'meta/info.json').read_text())
        if (info.get('codebase_version') != 'v2.1' or info.get('fps') != fps or
                info.get('total_episodes') != (selection['tasks'][i]['episodes'] if selection else 50) or info['features']['observation.state']['shape'] != [72] or
                info['features']['action']['shape'] != [104]):
            raise ValueError('Original four-task Wuji recipe requires existing 50-episode state72/action104 data: ' + str(data))
        frames += info['total_frames']
        if tactile:
            contract = data / 'meta/tactile_contract.json'
            spec = json.loads(contract.read_text())
            if spec['schema'] != 'wuji_margin_aware_contact_depth_v1' or spec['fps'] != fps or spec['shape'] != [2, 1, 24, 32]:
                raise ValueError('Original tactile contract mismatch')
            contracts.append(contract)
    if fps == 50 and frames != (selection['frames'] if selection else 231618):
        raise ValueError('Original XR1 four-task frame count is 231618; this entry does not silently change its data recipe')
    if contracts and len({hashlib.sha256(path.read_bytes()).hexdigest() for path in contracts}) != 1:
        raise ValueError('All four datasets must use the identical tactile contract')
    return sources, contracts[0] if contracts else None


def verify_existing_data(root, fps, repo=REPO):
    meta = repo / 'datasets/v1.0'
    manifest = json.loads((meta / 'manifest.json').read_text())
    inventory_file = meta / 'files.json'
    if hashlib.sha256(inventory_file.read_bytes()).hexdigest() != manifest['files_manifest_sha256']:
        raise ValueError('Pinned benchmark inventory identity differs')
    inventory = json.loads(inventory_file.read_text())
    if inventory['snapshot_id'] != manifest['snapshot_id']:
        raise ValueError('Pinned benchmark dataset snapshot differs')
    checked = 0
    for task in TASKS:
        prefix = f'Humanoid-Tac/five-finger/{task}/{fps}hz/'
        selected = {name: row for name, row in inventory['files'].items() if name.startswith(prefix)}
        if not selected:
            raise ValueError('No pinned source files for ' + task)
        for name, row in selected.items():
            relative = Path(name.removeprefix('Humanoid-Tac/five-finger/'))
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Invalid benchmark inventory path')
            path = root / relative
            if not path.is_file() or path.stat().st_size != row['bytes']:
                raise ValueError('Missing or mismatched original Wuji data: ' + str(path))
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != row['sha256']:
                raise ValueError('Original Wuji data checksum differs: ' + str(path))
            checked += 1
    return {'mode': 'manifest', 'checksums_verified': True, 'checked_files': checked,
            'snapshot_id': inventory['snapshot_id'], 'resampling': False, 'new_split': False}


def tactile_for_suite(suite, selected):
    if suite not in ['Dex', 'Tac']:
        raise ValueError('--specialized wuji-postdit requires --suite Dex or Tac')
    expected = suite == 'Tac'
    if selected is not None and (selected == 'on') != expected:
        raise ValueError('Wuji Dex uses no tactile input and Wuji Tac uses tactile input; the suite and branch must agree')
    return expected


def launch(args):
    if args.model not in ['XR1', 'Psi0']:
        raise ValueError('The restored Wuji branch currently supports XR1 and Psi0 only')
    diagnostic = getattr(args, 'diagnostic_mode', None)
    stop=getattr(args,'stop_after_updates',None)
    if stop is not None and (type(stop) is not int or not 0<stop<=40000):
        raise ValueError('--stop-after-updates must be in1..40000; configured target remains40000')
    if stop is not None and (diagnostic or args.check_env or args.prepare_data):
        raise ValueError('Choose a formal native early stop or a CPU/diagnostic check')
    if args.check_env:
        if diagnostic and diagnostic != 'validate':
            raise ValueError('--check-env selects validate and cannot be combined with another diagnostic mode')
        diagnostic = 'validate'
    if args.resume or args.task or (args.steps is not None and args.steps != 40000):
        raise ValueError('This original four-task recipe keeps its 40000-update configuration; omit --task/--resume and use --diagnostic-mode for bounded checks')
    if args.prepare_data and diagnostic:
        raise ValueError('Choose --prepare-data or an explicit diagnostic mode')
    tactile = tactile_for_suite(args.suite, args.tactile)
    project = args.project.resolve(strict=True)
    fps = 30 if args.model == 'Psi0' else 50
    root = (args.data or (args.dataset_root or project / 'data/dataset') / 'Humanoid-Tac/five-finger').resolve()
    sources, contract = data_contract(root, fps, tactile)
    prefix = (args.env_prefix or project / 'envs' / args.model.lower()).resolve()
    python = prefix / 'bin/python'
    if not python.is_file() or not (prefix / 'conda-meta').is_dir():
        raise ValueError('Missing model-specific Conda environment: ' + str(prefix))
    gpus = (args.gpus or '0,1,2,3,4,5,6,7').split(',')
    if len(gpus) != 8 or len(set(gpus)) != 8 or not all(value.isdigit() for value in gpus):
        raise ValueError('The original Wuji recipe requires eight distinct GPU indices')
    template = HERE / 'source/overlay/configs' / (('psi0' if args.model == 'Psi0' else 'xr1') +
                    ('_tactile_' if tactile else '_no_tactile_') + str(fps) + 'hz.json')
    cfg = json.loads((args.config or template).read_text())
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = (args.output or project / 'runs' / ('wuji-' + args.model.lower() + '-' + stamp + '-' + uuid.uuid4().hex[:6])).resolve()
    if output.exists() or (output.is_relative_to(REPO) and not output.is_relative_to(REPO / 'runs')) or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('Output must be a new run directory disjoint from data and source')
    defaults = {'XR1': {'weights': project / 'models/xr1/stage2', 'tokenizer': project / 'models/xr1/tokenizer'},
                'Psi0': {'weights': project / 'models/psi0/foundation', 'clip': project / 'models/psi0/clip'}}[args.model]
    for value in args.resource:
        name, separator, path = value.partition('=')
        if not separator or name not in defaults or not path:
            raise ValueError('Use --resource ' + '|'.join(defaults) + '=/absolute/path')
        defaults[name] = Path(path)
    resources = {name: path.resolve(strict=True) for name, path in defaults.items()}
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in resources.values()):
        raise ValueError('Output overlaps initial model resources')
    summary = {'model': args.model, 'suite': args.suite, 'tasks': TASKS, 'data': list(map(str, sources)),
               'collection': 'Wuji', 'source_fps': fps, 'state_dim': 72, 'physical_action_dim': 104, 'tactile': tactile,
               'conda_prefix': str(prefix), 'output': str(output), 'gpus': list(map(int, gpus)),
               'source_status': 'exact_archived_hashes_restored', 'new_gpu_validation': False,
               'fresh_machine_installer_validated': False, 'resampling': False, 'new_split': False,
               'resume_supported': False, 'docker_used': False, 'data_verification': args.data_verification, 'publication_status': 'local_restoration_pending_upstream_license_review'}
    summary.update(diagnostic_mode=diagnostic, formal_training_requested=diagnostic is None and not args.prepare_data,
                   original_formal_configuration_steps=40000, diagnostic_is_formal_first_batch=False,
                   stop_after_updates=stop,expected_completed_updates=stop or 40000)
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return
    verification = (verify_existing_data(root, fps) if args.data_verification == 'manifest' else
                    {'mode': 'structure', 'checksums_verified': False})
    needs_gpu = not args.prepare_data and diagnostic not in ('validate', 'loader')
    probe = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True) if needs_gpu else ''
    devices = {int(row[0]): [int(value) for value in row[1:]] for line in probe.splitlines() if (row := line.split(','))}
    if needs_gpu and any(int(value) not in devices or devices[int(value)][0] > 1024 or devices[int(value)][1] > 10 for value in gpus):
        raise ValueError('An explicitly selected GPU is unavailable or occupied')
    output.mkdir(parents=True)
    write(output / 'launch.json', summary)
    write(output / 'data-verification.json', verification)
    # Unparse and compile with the selected model interpreter (normally 3.11),
    # never the launcher interpreter which may emit newer f-string syntax.
    materialize_command=[str(python), '-I', '-B', str(HERE / 'run.py'), '--materialize',
                    '--output', str(output), '--model', args.model]
    if stop is not None:materialize_command.extend(['--stop-after-updates',str(stop)])
    if (root/'smoke-selection.json').is_file():materialize_command.extend(['--smoke-root',str(root)])
    subprocess.run(materialize_command, check=True)
    source = output / 'source'
    native_output = output / 'train'
    stats = output / 'stats.json'
    env = dict(os.environ)
    for key in ['PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'LD_PRELOAD']:
        env.pop(key, None)
    toolkit=(getattr(args,'cuda_home',None) or prefix).resolve(strict=True)
    if needs_gpu and not (toolkit/'bin/nvcc').is_file():raise ValueError('CUDA toolkit compiler missing; provide --cuda-home /matching/toolkit/prefix or finish the method Conda toolkit installation')
    env.update(CONDA_PREFIX=str(prefix), PATH=str(prefix / 'bin') + ':' + env.get('PATH', ''), CUDA_HOME=str(toolkit),
               CUDA_VISIBLE_DEVICES=','.join(gpus) if needs_gpu else '', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='offline',
               START_FORMAL_TRAINING='yes', DEX_RUN_STATUS_DIR=str(output), DEX_CHECKPOINT_CACHE=str(output / 'checkpoint-cache'),
               PSI_ROOT=str(REPO / 'benchmark/sources/models/Psi0'), TORCH_EXTENSIONS_DIR=str(output / 'torch-extensions'))
    subprocess.run([str(python), '-I', '-B', str(HERE / 'prepare_stats.py'), '--datasets', *map(str, sources), '--output', str(stats)], env=env, check=True)
    if args.model == 'XR1':
        cfg.update(datasets=list(map(str, sources)), stats=str(stats), output_dir=str(native_output))
        cfg['tactile_contract'] = str(contract) if contract else None
        xr1 = source / 'overlay/xr1'
        (xr1 / 'XR-1-Stage2').symlink_to(resources['weights'], target_is_directory=True)
        (xr1 / 'pretrained').mkdir()
        (xr1 / 'pretrained/paligemma-3b-pt-224').symlink_to(resources['tokenizer'], target_is_directory=True)
        if cfg.get('steps') != 40000 or cfg.get('world_size') != 8 or cfg.get('use_tactile') != tactile:
            raise ValueError('The original XR1 recipe requires 40000 updates, 8 GPUs and the selected tactile branch')
    else:
        cfg['train']['output_dir'] = str(native_output)
        cfg['data']['root_dir'] = str(root)
        cfg['data']['transform']['field']['stat_path'] = str(stats)
        if contract:
            cfg['data']['transform']['repack']['tactile_contract_path'] = str(contract)
        cfg['model'].update(model_name_or_path=str(resources['weights']), pretrained_action_header_path=str(resources['weights']),
                            pooled_text_encoder_path=str(resources['clip']), pooled_cache_path=str(output / 'clip.pt'))
        cfg['log']['report_to'] = None
        if cfg['train']['max_training_steps'] != 40000 or cfg['model']['use_tactile'] != tactile:
            raise ValueError('The original Psi0 recipe requires 40000 updates and the selected tactile branch')
    config = output / 'native-config.json'
    write(config, cfg)
    if args.prepare_data:
        return
    if diagnostic:
        env['PYTHONPATH'] = str(source)
        if tactile:
            command = [str(python), '-B', str(HERE / 'diagnostic_entry.py'), '--source', str(source),
                       '--model', args.model.lower(), '--config', str(config), '--mode', diagnostic]
        else:
            target = source / 'overlay' / ('psi' if args.model == 'Psi0' else 'xr1') / 'dex_entry.py'
            command = [str(python), '-B', str(target), '--config', str(config), '--mode', diagnostic]
        if diagnostic == 'step':
            command[2:2] = ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc-per-node=8']
        write(output / 'diagnostic-command.json', dict(command=command, mode=diagnostic,
              original_formal_configuration_steps=40000, formal_training=False,
              formal_first_batch=False, diagnostic_samples_from_original_audit=diagnostic == 'step'))
        with (output / 'diagnostic.log').open('w') as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        report = source / 'overlay/results' / (('psi0' if args.model == 'Psi0' else 'xr1') +
                 ('_tactile_' if tactile else '_no_tactile_') + str(fps) + 'hz_' + diagnostic +
                 '_w' + ('8' if diagnostic == 'step' else '1') + '.json')
        if diagnostic != 'validate':
            result = json.loads(report.read_text())
            if not result.get('passed'):
                raise ValueError('Original diagnostic report did not pass')
        write(output / 'diagnostic-completion.json', dict(passed=True, mode=diagnostic,
              original_report=str(report) if diagnostic != 'validate' else None,
              formal_training=False, formal_first_batch=False, model_reload_validated=False,
              gpu_used=needs_gpu, real_hardware_connected=False))
        return
    target = source / 'formal_entry.py' if tactile else source / 'overlay' / ('psi' if args.model == 'Psi0' else 'xr1') / 'dex_entry.py'
    native_args = ['--model', args.model.lower(), '--config', str(config)] if tactile else ['--config', str(config), '--mode', 'train']
    # The original formal entry imports its sibling post-DiT fusion module.
    env['PYTHONPATH'] = str(source)
    subprocess.run([str(python), '-B', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc-per-node=8', str(target), *native_args], env=env, check=True)
    actual=stop or 40000
    checkpoint = native_output / (f'checkpoint-{actual}' if args.model == 'XR1' else f'checkpoints/ckpt_{actual}')
    if not checkpoint.is_dir():
        raise ValueError('Native trainer exited without the expected final checkpoint')
    asset_spec=importlib.util.spec_from_file_location('saved_native_inference_assets',HERE/'checkpoint_assets.py')
    asset_module=importlib.util.module_from_spec(asset_spec);asset_spec.loader.exec_module(asset_module)
    asset_module.export(output,args.model,checkpoint,suite=args.suite,variant='fivefinger',actual_step=actual)
    write(output / 'checkpoint-manifest.json', dict(schema='humanoiddojo-native-training-checkpoint-v1', model=args.model,
          suite=args.suite, tasks=TASKS, checkpoint=str(checkpoint), config='native-config.json',
          action_schema='sonic-wuji-motion64-hands20-20', physical_action_dim=104, state_dim=72, fps=fps,
          resources={name: str(path) for name, path in resources.items()}, evaluation_reload_validated=False,
          actual_completed_updates=actual,configured_target_updates=40000,
          resume_supported_by_launcher=False, tactile=tactile, tactile_contract=str(contract) if contract else None))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--materialize', action='store_true', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=['XR1', 'Psi0'], required=True)
    parser.add_argument('--stop-after-updates',type=int)
    parser.add_argument('--smoke-root',type=Path)
    options = parser.parse_args()
    selection=None
    if options.smoke_root:
        helper_spec=importlib.util.spec_from_file_location('materialize_complete_episode_contract',HERE/'smoke_context.py')
        helper=importlib.util.module_from_spec(helper_spec);helper_spec.loader.exec_module(helper)
        selection=helper.contract(options.smoke_root,50 if options.model=='XR1' else 30,TASKS)
        if selection is None:raise ValueError('Explicit ten-episode collection receipt required')
    materialize(options.output, options.model,stop_after_updates=options.stop_after_updates,smoke_selection=selection)
