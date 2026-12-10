"""Explicit Conda training launcher; no container or foreign Python fallback."""
import argparse
import ast
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import uuid

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MODELS = {'XR1': 'xr1', 'Psi0': 'psi0', 'pi05': 'pi05', 'FastWAM': 'fastwam',
          'GR00T': 'groot', 'XiaomiXR1': 'xiaomi'}


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


class BindPaths(ast.NodeTransformer):
    """Resolve explicit resource tokens into ordinary native filesystem paths."""
    def __init__(self, mapping):
        self.mapping = mapping

    def visit_Constant(self, node):
        if not isinstance(node.value, str):
            return node
        value = node.value
        for key, replacement in sorted(self.mapping.items(), key=lambda x: -len(x[0])):
            token = '/' + key
            if value == token or value.startswith(token + '/'):
                return ast.copy_location(ast.Constant(replacement + value[len(token):]), node)
        # Source-overlay patch strings can themselves contain quoted paths.
        for key, replacement in self.mapping.items():
            value = value.replace('"/' + key + '"', json.dumps(replacement))
            value = value.replace("'/" + key + "'", repr(replacement))
            # Hydra overrides encode a resource path after '=' rather than at
            # the beginning of the string. Match a complete resource token.
            value = re.sub(r"(?<==)/" + re.escape(key) + r"(?=/|$|[,\]])",
                           lambda match: replacement, value)
        return ast.copy_location(ast.Constant(value), node)


def materialize_workers(out, bindings):
    destination = out / 'workers'
    destination.mkdir()
    records = []
    for source in (HERE / 'workers').glob('*.py'):
        text = source.read_text().replace('REPO = Path(__file__).resolve().parents[3]',
                                         'REPO = Path(' + repr(str(REPO)) + ')')
        if source.stem in {'xr1', 'psi0', 'fastwam', 'groot', 'xiaomi'}:
            text = text.replace("if __name__ == '__main__':", "import audit\naudit.install()\n\nif __name__ == '__main__':")
            text = text.replace('if __name__ == "__main__":', 'import audit\naudit.install()\n\nif __name__ == "__main__":')
        tree = BindPaths(bindings).visit(ast.parse(text))
        ast.fix_missing_locations(tree)
        target = destination / source.name
        target.write_text(ast.unparse(tree) + '\n')
        records.append({'source': str(source.relative_to(REPO)),
                        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                        'bound_sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
    write(out / 'worker-bindings.json', {'bindings': bindings, 'files': records})
    return destination


def command(argv, env, log=None):
    print('+ ' + shlex.join(map(str, argv)), flush=True)
    if log is None:
        subprocess.run(list(map(str, argv)), env=env, check=True)
        return
    with Path(log).open('w') as f:
        process = subprocess.Popen(list(map(str, argv)), env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                f.write(line)
                f.flush()
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if code:
        raise subprocess.CalledProcessError(code, argv)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=MODELS)
    p.add_argument('--project', type=Path, default=os.environ.get('PROJECT', str(REPO)))
    p.add_argument('--gpus', help='Comma-separated physical GPU indices; defaults to the accepted recipe')
    p.add_argument('--steps', type=int, help='Override the configuration for a 1-50 update short run')
    p.add_argument('--cuda-compat-lib', type=Path, help='Optional existing CUDA compatibility library directory')
    p.add_argument('--config', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--check-env', action='store_true')
    p.add_argument('--prepare-data', action='store_true')
    a = p.parse_args()
    if a.project is None:
        p.error('Set PROJECT or supply --project')
    project = a.project.resolve(strict=True)
    path = a.config or REPO / 'configs/conda-h10' / (a.model + '.json')
    cfg = json.loads(path.read_text())
    if a.steps is not None:
        cfg['steps'] = a.steps
        cfg['checkpoint_every'] = min(cfg['checkpoint_every'], a.steps)
    if a.cuda_compat_lib is not None:
        cfg['cuda_compat_lib'] = str(a.cuda_compat_lib.resolve(strict=True))
    if a.gpus is None:
        a.gpus = '0' if a.model == 'GR00T' else '0,1,2,3,4,5,6,7'
    if cfg['model'] != a.model or cfg['task'] != 'H10':
        p.error('Model/task configuration mismatch')
    expected_fps = 30 if a.model == 'Psi0' else 50
    if cfg['fps'] != expected_fps:
        p.error('Psi0 requires 30 Hz; the other models require 50 Hz')
    if not re.fullmatch(r'\d+(,\d+)*', a.gpus):
        p.error('--gpus must be a comma-separated list of physical GPU indices')
    indices = [int(x) for x in a.gpus.split(',')]
    if len(set(indices)) != len(indices):
        p.error('Repeated GPU index')
    for key in ['steps', 'per_device_batch', 'gradient_accumulation_steps', 'checkpoint_every', 'action_horizon']:
        if type(cfg[key]) is not int or cfg[key] <= 0:
            p.error(key + ' must be a positive integer')
    if cfg['steps'] > 50:
        p.error('This delivery accepts short runs only (1-50 optimizer updates)')
    cfg.update(world_size=len(indices), global_batch=len(indices) * cfg['per_device_batch'] * cfg['gradient_accumulation_steps'])
    prefix = project / 'envs' / ('h10-' + a.model.lower())
    python = prefix / 'bin/python'
    if not python.is_file() or not (prefix / 'conda-meta').is_dir():
        p.error('Missing model-specific Conda environment: ' + str(prefix))
    resources = {k: str(Path(v.format(project=str(project))).resolve(strict=not a.check_env))
                 for k, v in cfg['resources'].items()}
    data = project / 'data/dataset/Humanoid-Main%20/Apartment/H10' / f'{expected_fps}hz'
    info = json.loads((data / 'meta/info.json').read_text())
    if info['fps'] != expected_fps or info['total_episodes'] != 50:
        p.error('Expected all 50 H10 episodes at the requested frame rate')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = (a.output or project / 'runs' / f'h10-{a.model.lower()}-{stamp}-{uuid.uuid4().hex[:6]}').resolve()
    if out.exists() or (out.is_relative_to(REPO) and not out.is_relative_to(REPO / 'runs')) or any(out.is_relative_to(Path(v)) or Path(v).is_relative_to(out) for v in [str(data), *resources.values()]):
        p.error('Output must be new and disjoint from code, data and model inputs')
    env = dict(os.environ)
    for key in ['PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'LD_PRELOAD', 'HF_TOKEN', 'WANDB_API_KEY']:
        env.pop(key, None)
    env.update(CONDA_PREFIX=str(prefix), PATH=str(prefix / 'bin') + ':' + os.environ.get('PATH', ''),
               CUDA_VISIBLE_DEVICES=a.gpus, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               WANDB_MODE='disabled', OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
               NCCL_IB_DISABLE='1', NCCL_SOCKET_IFNAME='lo', GLOO_SOCKET_IFNAME='lo',
               DOJO_CONDA_PREFIX=str(prefix), DOJO_REPO=str(REPO),
               DOJO_MODEL=a.model, DOJO_PROJECT=str(project),
               TORCH_EXTENSIONS_DIR=str(project / 'runs/cache' / a.model / 'torch-extensions'))
    if (prefix / 'bin/nvcc').is_file():
        env['CUDA_HOME'] = str(prefix)
    env['LD_LIBRARY_PATH'] = str(prefix / 'lib') + (':' + os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
    # Optional per-run CUDA forward-compatibility libraries. Keep the host
    # driver and other model environments unchanged; do not silently auto-select.
    cuda_compat = cfg.get('cuda_compat_lib')
    if cuda_compat is not None:
        if not isinstance(cuda_compat, str) or not Path(cuda_compat).is_absolute():
            p.error('cuda_compat_lib must be an absolute directory')
        compat = Path(cuda_compat).resolve(strict=True)
        if not (compat / 'libcuda.so.1').is_file():
            p.error('cuda_compat_lib must contain libcuda.so.1')
        env['LD_LIBRARY_PATH'] = str(compat) + ':' + env['LD_LIBRARY_PATH']
    summary = {'model': a.model, 'conda_prefix': str(prefix), 'config': cfg, 'gpus': indices,
               'data': str(data), 'episodes': 50, 'fps': expected_fps, 'output': str(out),
               'resources': resources, 'docker_used': False}
    if a.dry_run:
        print(json.dumps(summary, indent=2))
        return
    # Reject an occupied GPU before any model process uses it.
    probe = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True)
    devices = {int(row[0]): [int(x) for x in row[1:]] for line in probe.splitlines() if (row := line.split(','))}
    for index in indices:
        if index not in devices or devices[index][0] > 1024 or devices[index][1] > 10:
            p.error('GPU is unavailable or occupied: ' + str(index))
    out.mkdir(parents=True)
    write(out / 'launch.json', summary)
    write(out / 'train-config.json', cfg)
    try:
        command([python, '-I', '-B', HERE / 'probe.py', '--output', out / 'environment.json'], env)
        if a.check_env:
            return
        command([python, '-I', '-B', HERE / 'verify_data.py', '--repo', REPO,
                 '--dataset', project / 'data/dataset', '--tasks', 'H10', '--hz', f'{expected_fps}hz'], env)
        command([python, '-I', '-B', HERE / 'prepare.py', '--repo', REPO, '--model', a.model,
                 '--data', data, '--output', out, '--resources', json.dumps(resources)], env, out / 'prepare.log')
        if a.prepare_data:
            return
        # Unparse with the model interpreter: Python 3.12 may emit f-strings
        # that are invalid in the Python 3.11 model environments.
        command([python, '-B', HERE / 'bind_workers.py', '--output', out], env)
        workers = out / 'workers'
        worker = workers / (MODELS[a.model] + '.py')
        args = [python, '-B', str(worker)]
        if a.model in ['FastWAM', 'GR00T', 'XiaomiXR1']:
            args = [python, '-B', '-m', 'torch.distributed.run', '--standalone',
                    '--nnodes=1', '--nproc-per-node=' + str(len(indices)), str(worker)]
        command(args, env, out / 'train.log')
        write(out / 'exit.json', {'returncode': 0, 'training_process_completed': True,
                                  'checkpoint_reload_pending': True})
    except BaseException as exc:
        write(out / 'exit.json', {'returncode': getattr(exc, 'returncode', 1), 'error': str(exc)})
        raise


if __name__ == '__main__':
    main()
