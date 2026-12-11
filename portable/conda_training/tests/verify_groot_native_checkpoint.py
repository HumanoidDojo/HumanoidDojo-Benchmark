"""Strictly reload an original native-v4 GR00T export, including tactile keys.

This checks saved architecture, tensors and processor on CPU. It does not run a
neural forward, policy server, simulation, scoring or a robot connection.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Keep the public verifier helper import compatible with existing CPU tests.
import importlib.util
_module_path=Path(__file__).resolve().parents[1]/'specialized/native_v4/groot_inference.py'
_module_spec=importlib.util.spec_from_file_location('native_groot_strict_inference',_module_path)
_module=importlib.util.module_from_spec(_module_spec);_module_spec.loader.exec_module(_module)
strict_sharded_load=_module.strict_sharded_load


def child(run):
    import torch
    from transformers import AutoConfig, AutoModel, AutoProcessor
    from transformers.modeling_utils import no_init_weights
    import gr00t.model  # Registers the original OLD model and processor classes.
    from tactile_extension import install_tactile_head
    torch.set_num_threads(2)
    plan = json.loads((run / 'launch-plan.json').read_text())
    checkpoint = Path(plan['native_output']) / 'final_model'
    saved = json.loads((checkpoint / 'adapter_config.json').read_text())
    if saved['model'] != 'GR00T' or saved['group'] != plan['specification']['group']:
        raise ValueError('Saved native model/group differs from the original run')
    loading = dict(local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(checkpoint, **loading)
    # All persistent state is strictly replaced below. Derived nonpersistent
    # buffers retain the original constructor's analytic values.
    with no_init_weights():
        model = AutoModel.from_config(config, transformers_loading_kwargs=loading)
    if saved['tactile']:
        install_tactile_head(model)
    tensors = strict_sharded_load(model, checkpoint)
    processor = AutoProcessor.from_pretrained(checkpoint, transformers_loading_kwargs=loading, **loading)
    state = model.state_dict()
    encoder = [key for key in state if key.startswith('action_head.tactile_encoder.')]
    fusion = [key for key in state if key.startswith('action_head.tactile_fusion.')]
    if saved['tactile'] and (not encoder or not fusion):
        raise ValueError('Tactile export did not restore both encoder and post-DiT fusion')
    foreign = {name: str(module.__file__) for name, module in sys.modules.items()
               if getattr(module, '__file__', None) and '/.venv' in str(module.__file__)}
    if foreign:
        raise ValueError('Foreign virtualenv modules were loaded')
    tensor_devices=sorted({str(value.device) for value in model.state_dict().values()})
    if tensor_devices != ['cpu']:
        raise ValueError('This reload verifier keeps all model tensors on CPU')
    return dict(passed=True, run=str(run), checkpoint=str(checkpoint), **tensors,
        tactile=saved['tactile'], encoder_tensors=len(encoder), fusion_tensors=len(fusion),
        processor_class=type(processor).__name__, processor_loaded=True,
        old_model_module=str(gr00t.model.__file__), foreign_venv_modules=foreign,
        source_manifest_sha256=plan['source_manifest_sha256'], verifier_sha256=sha(Path(__file__)),
        neural_forward=False, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES',''),
        cuda_context_initialized=torch.cuda.is_initialized(), model_tensor_devices=tensor_devices,
        complete_policy_inference_validated=False,
        simulation=False, scoring=False, real_hardware_connected=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--child', action='store_true')
    parser.add_argument('--cuda-visible-device', help='Optional one CUDA device for the original FlashAttention constructor check; model tensors remain CPU')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a fresh verification report path')
    run = args.run_dir.resolve(strict=True)
    if args.child:
        report = child(run)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(passed=True, report=str(args.output))), flush=True)
    else:
        plan = json.loads((run / 'launch-plan.json').read_text())
        if plan['model'] != 'GR00T':
            raise ValueError('This verifier is only for the original native-v4 GR00T branch')
        env = json.loads((run / 'environment.json').read_text())
        if args.cuda_visible_device is not None and not args.cuda_visible_device.isdigit():
            raise ValueError('Select exactly one explicit numeric CUDA device')
        env['CUDA_VISIBLE_DEVICES'] = args.cuda_visible_device or ''
        if env.get('GROOT_SKIP_HF_MODEL_WEIGHTS'):
            raise ValueError('Weight-skipping test mode cannot prove checkpoint reload')
        command = [plan['python'], '-B', str(Path(__file__).resolve()), '--run-dir', str(run),
                   '--output', str(args.output), '--child']
        subprocess.run(command, env=env, check=True)
