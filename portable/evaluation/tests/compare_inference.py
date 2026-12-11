"""Explicit real-weight adapter check, run separately in one model environment.

This is a manual GPU acceptance utility, not a synthetic unittest. The legacy
option relocates path literals only so the original adapter can run natively.
It does not compare renderer/physics behavior or certify task success.
"""
import argparse
import ast
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from core import read, write, sha
from execution import identity, environment


def relocate(source, destination, mapping):
    class Bind(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str):
                for old, value in sorted(mapping.items(), key=lambda row: -len(row[0])):
                    if node.value == old or node.value.startswith(old+'/'):
                        return ast.copy_location(ast.Constant(str(value)+node.value[len(old):]), node)
            return node
    tree = Bind().visit(ast.parse(source.read_text(), filename=str(source)))
    ast.fix_missing_locations(tree)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(ast.unparse(tree)+'\n')
    return dict(source=str(source), source_sha256=sha(source), relocated=str(destination),
                relocated_sha256=sha(destination), modification='absolute path literals only')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--toolkit', type=Path, required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--model-config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--legacy-path-relocation', action='store_true')
    parser.add_argument('--shared-pi05-wrapper', type=Path, help='Diagnostic only: reuse the original native sampler and compare a second wrapper')
    args = parser.parse_args()
    model = read(args.model_config)
    if model.get('cuda_compat_lib') and os.environ.get('LD_LIBRARY_PATH', '').split(os.pathsep)[0] != model['cuda_compat_lib']:
        raise ValueError('Pass the declared cuda_compat_lib first in LD_LIBRARY_PATH before starting this Python process')
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(args.toolkit), str(args.toolkit/'adapters')]
    toolkit_hashes = {p.relative_to(args.toolkit).as_posix(): sha(p)
                      for p in sorted(args.toolkit.rglob('*.py'))}
    scratch = args.output/'scratch'; scratch.mkdir()
    reference = scratch/'reference'
    deployment = reference/'deployment'; deployment.mkdir(parents=True)
    template = args.repo/'portable/xr1_h01/runtime-template/runtime'
    for name in ('policy_server.py', 'office_xr_builder.py'):
        shutil.copyfile(template/'xr1-741/deployment'/name, deployment/name)
    xr = scratch/'xr'; xr.mkdir()
    # XR1's accepted tokenizer path is relative to its physical cwd. A source
    # symlink would resolve '..' against the archived source rather than xr/.
    shutil.copytree(template/'xr1-assets/source', xr/'source',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (xr/'h01_data.py').symlink_to(template/'xr1-assets/h01_data.py')
    tokenizer = args.tokenizer or model.get('resources', {}).get('tokenizer')
    if tokenizer:
        (xr/'pretrained').mkdir()
        (xr/'pretrained/paligemma-3b-pt-224').symlink_to(Path(tokenizer), target_is_directory=True)
    resources = scratch/'resources'; resources.mkdir()
    for name, value in model.get('resources', {}).items():
        (resources/name).symlink_to(Path(value), target_is_directory=Path(value).is_dir())
    context = dict(checkpoint=str(args.checkpoint), reference=str(reference), xr=str(xr),
                   source=str(args.repo/model['source']) if model.get('source') else '',
                   resources=model.get('resources', {}), scratch=str(scratch/'native'), tokenizer=str(tokenizer or ''))
    selected_environment = environment(model, context, python=sys.executable)
    os.environ.clear(); os.environ.update(selected_environment)
    relocations = []
    if args.legacy_path_relocation:
        old_tmp = scratch/'tmp'; old_tmp.mkdir()
        mapping = {'/xr': xr, '/reference': reference, '/checkpoint': args.checkpoint,
                   '/resources': resources, '/model-source': context['source'], '/tmp': old_tmp}
        if tokenizer:
            mapping['/xr/pretrained/paligemma-3b-pt-224'] = Path(tokenizer)
        adapters = scratch/'legacy-adapters'
        for source in (args.toolkit/'adapters').glob('*.py'):
            relocations.append(relocate(source, adapters/source.name, mapping))
        original = template/'xr1-741/deployment/policy_server.py'
        relocations.append(relocate(original, deployment/'policy_server.py', mapping))
        sys.path.insert(0, str(adapters))
    else:
        (scratch/'native').mkdir(exist_ok=True)
    for key, value in model.get('environment', {}).items():
        if value.startswith('/xr/'):
            value = str(xr/value.removeprefix('/xr/'))
        os.environ[key] = value
    import numpy as np
    with np.load(args.input, allow_pickle=False) as packet:
        values = {key: packet[key] for key in packet.files}
    names = [str(n).removeprefix('g1_') for n in values['joint_names']]
    wanted = [n.removeprefix('g1_') for n in model['state_joint_names']]
    state = values['joints'][[names.index(n) for n in wanted]].astype(np.float32)
    if model['state_dim'] == 46:
        state = np.r_[state, values['gravity']].astype(np.float32)
    instruction = str(values['instruction'])
    module, name = model['factory'].split(':')
    started = time.monotonic()
    policy = getattr(importlib.import_module(module), name)(dict(checkpoint=str(args.checkpoint),
                    parameters=model.get('parameters', {}), model=model,
                    runtime_paths={} if args.legacy_path_relocation else context))
    policy.reset({'instruction': instruction})
    observation = dict(rgb=values['rgb'], state=state, seed=args.seed)
    native_rng = getattr(getattr(policy, 'policy', None), '_rng', None)
    actions = np.asarray(policy.predict(observation), dtype=np.float32)
    if actions.shape != (model['action_horizon'], 78) or not np.isfinite(actions).all():
        raise ValueError('Adapter returned invalid physical actions')
    np.save(args.output/'actions.npy', actions)
    if args.shared_pi05_wrapper:
        if model['name'] != 'pi05' or native_rng is None:
            raise ValueError('The shared sampler diagnostic requires the native pi05 wrapper')
        loaded = importlib.util.spec_from_file_location('dojo_shared_pi05_wrapper', args.shared_pi05_wrapper)
        wrapper_module = importlib.util.module_from_spec(loaded)
        loaded.loader.exec_module(wrapper_module)
        other = wrapper_module.Pi05Policy.__new__(wrapper_module.Pi05Policy)
        other.__dict__.update(policy.__dict__)
        # Only the Python wrapper differs. Native parameters, transforms, compiled
        # sampler and RNG are shared; this cannot validate independent loaders.
        comparisons = {}
        for label, selected in [('original_repeat', policy), ('new_shared_sampler', other)]:
            policy.policy._rng = native_rng
            value = np.asarray(selected.predict(observation), dtype=np.float32)
            np.save(args.output/(label+'.npy'), value)
            delta = value.astype(np.float64)-actions.astype(np.float64)
            comparisons[label] = dict(exact_equal=bool(np.array_equal(value, actions)),
                max_abs_delta=float(np.max(np.abs(delta))), rms_delta=float(np.sqrt(np.mean(delta**2))))
        write(args.output/'shared-wrapper-control.json', dict(comparisons=comparisons,
            wrapper_file=str(args.shared_pi05_wrapper), wrapper_sha256=sha(args.shared_pi05_wrapper),
            scope='Python predict wrapper only; one shared native model, transforms and JIT sampler, reset original RNG; independent loading and JIT not validated'))
    policy.close()
    write(args.output/'inference.json', dict(model=model['name'], checkpoint=str(args.checkpoint),
        toolkit=str(args.toolkit), repo=str(args.repo), input_sha256=sha(args.input), seed=args.seed,
        shape=list(actions.shape), finite=True, seconds=time.monotonic()-started,
        environment=identity(sys.executable), relocation=relocations,
        toolkit_source_sha256=toolkit_hashes,
        runtime_environment={k: os.environ.get(k) for k in ('LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES',
            'CUDA_DEVICE_ORDER', 'CUDA_HOME', 'XLA_FLAGS', 'XLA_PYTHON_CLIENT_PREALLOCATE', 'DOJO_TOKENIZER')},
        loaded_cuda_libraries=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                                     if any(token in line for token in ('libcuda.so', 'libcublas.so'))}),
        legacy_path_relocation=args.legacy_path_relocation, model_configuration=model,
        scope='One real recorded observation; no simulator, renderer, robot command or task verdict'))


if __name__ == '__main__':
    main()
