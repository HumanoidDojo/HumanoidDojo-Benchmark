"""Portable, explicit local setup and open-ended adapter configuration."""
import copy
import os
from pathlib import Path
import shutil
import sys

from core import read, write, validate_model

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_CONFIG = REPO/'runs/evaluation-config.json'


def default_config():
    return Path(os.environ.get('HUMANOIDDOJO_EVAL_CONFIG', str(DEFAULT_CONFIG))).expanduser().absolute()


def configure(path, *, reference_runtime, scene_bundle, workspace, isaac_python, gpu=0,
              sim_image='humanoiddojo-xr1-h01-sim:741-v1', backend='conda',
              sim_python=None, policy_python=None):
    if backend not in ('conda', 'docker'):
        raise ValueError('backend must be conda or docker')
    reference = Path(reference_runtime).expanduser().resolve(strict=True)
    bundle = Path(scene_bundle).expanduser().resolve(strict=True)
    if not (bundle/'assets-manifest.json').is_file() and (bundle/'bundle/assets-manifest.json').is_file():
        bundle = bundle/'bundle'
    output = Path(workspace).expanduser().resolve()
    # Preserve a venv's executable path: resolving its symlink can select the
    # base interpreter and lose the installed Isaac Sim packages.
    python = Path(isaac_python).expanduser().absolute()
    required = [reference/'runtime/xr1-741/deployment/config.json',
                reference/'runtime/xr1-741/active/releases/outcome_compact_v2_20261202/collect_trial.py',
                reference/'runtime/xr1-741/active/releases/outcome_compact_v2_20261202/figure_renderer_optimized.py',
                bundle/'assets-manifest.json', bundle/'task-numbering.json',
                bundle/'resources/scene-files.json', bundle/'scene-archive.json', bundle/'resources/full40.tar.zst']
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise ValueError('Install the XR1 runtime and full40 scene delivery first; missing: '+', '.join(missing))
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError('isaac-python must be an existing executable in your Isaac Sim environment')
    if type(gpu) is not int or gpu < 0:
        raise ValueError('gpu must be a nonnegative integer')
    for source in (reference, bundle):
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('Evaluation workspace must be disjoint from installed runtime and scene assets')
    for item in (reference, bundle, output, python) if backend == 'docker' else ():
        if ',' in str(item):
            raise ValueError('Commas in Docker mount paths are unsupported')
    config = dict(schema='humanoiddojo-eval-local-v1', reference_runtime=str(reference),
                  scene_bundle=str(bundle), workspace=str(output), isaac_python=str(python),
                  sim_image=sim_image, gpu=gpu, backend=backend)
    if backend == 'conda':
        from execution import executable
        config['sim_python'] = (executable(sim_python, 'sim-python') if sim_python else
                                str(REPO/'envs/eval-sim/bin/python'))
        if policy_python:
            config['policy_python'] = executable(policy_python, 'policy-python')
    path = Path(path).expanduser().absolute()
    if path.is_relative_to(REPO) and not path.is_relative_to(REPO/'runs'):
        raise ValueError('Keep machine-specific configuration outside the checkout or under runs/')
    write(path, config)
    return dict(status='configured', config=str(path), **config)


def init_adapter(output, name, from_model=None):
    output = Path(output).expanduser().resolve()
    if not isinstance(name, str) or not name.strip():
        raise ValueError('name must be a nonempty display name')
    if output.exists():
        raise ValueError('Adapter output directory already exists; refusing to replace it')
    if output.is_relative_to(REPO) and not output.is_relative_to(REPO/'runs'):
        raise ValueError('Keep custom adapters outside the checkout or under runs/')
    if from_model:
        models = read(HERE/'models.json')
        if from_model not in models:
            raise ValueError('Unknown preset for --from-model: '+from_model)
        model = copy.deepcopy(models[from_model])
        model['name'] = name
    else:
        model = read(HERE/'examples/new_model.json')
        model['name'] = name
    validate_model(model)
    output.mkdir(parents=True)
    if not from_model:
        shutil.copyfile(HERE/'examples/new_model.py', output/'new_model.py')
    write(output/'model.json', model)
    return dict(status='created', model_config=str(output/'model.json'), name=name,
                loader_implemented=bool(from_model),
                next_step='Provide compatible weights and --policy-python from this model\'s Conda environment' if from_model else
                          'Implement new_model.py and set policy_python and the input/action contract in model.json')
