"""Check a genuinely saved native Xiaomi checkpoint on four real observations.

Single selected GPU, no optimizer, no training, no simulator or scoring. Native
40000-step schedule metadata and actual completed updates remain separate.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admission-run', type=Path, required=True)
    parser.add_argument('--loader', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', choices=['1'], default='1')
    parser.add_argument('--child', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a fresh prediction report')
    plan = json.loads((args.admission_run/'launch-plan.json').read_text())
    if not args.child:
        environment = json.loads((args.admission_run/'environment.json').read_text())
        environment['CUDA_VISIBLE_DEVICES'] = args.gpu
        for key in list(environment):
            if key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT') or key.startswith('TORCHELASTIC_'):
                environment.pop(key, None)
        command = [plan['python'], '-B', str(Path(__file__).resolve()),
            '--admission-run', str(args.admission_run), '--loader', str(args.loader),
            '--output', str(args.output), '--gpu', args.gpu, '--child']
        print(json.dumps(dict(command=command, physical_gpu=args.gpu, optimizer_updates=0)), flush=True)
        subprocess.run(command, env=environment, check=True)
    else:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != args.gpu:
            raise ValueError('Only the explicitly allocated physical GPU1 may be used')
        started = time.monotonic()
        import numpy as np
        import torch
        torch.set_num_threads(2)
        if torch.cuda.device_count() != 1:
            raise ValueError('Exactly one CUDA device must be visible')
        torch.cuda.set_device(0)
        spec = importlib.util.spec_from_file_location('native_xiaomi_prediction_loader', args.loader)
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        checkpoint = Path(plan['native_output'])/'final_model'
        policy = loader.load_native(checkpoint, device='cuda:0')
        from inputs import Frames, sample_positions
        frames = Frames(plan['specification']['view'])
        positions = sample_positions(frames)
        if len(positions) != 4:
            raise ValueError('Four distinct original task observations are required')
        versions = {name:value._version for name, value in policy['model'].named_parameters()}
        rows = []
        outputs = {}
        for index in positions:
            observation = frames.sample(index, 30)
            predicted = []
            for repeat in range(2):
                torch.manual_seed(92731)
                torch.cuda.manual_seed_all(92731)
                random.seed(92731)
                np.random.seed(92731)
                predicted.append(loader.predict_raw(policy, state=observation['state'],
                    rgb=observation['image'], prompt=observation['prompt']))
            if not np.array_equal(*predicted):
                raise ValueError('Same actual observation and noise did not repeat exactly')
            outputs[str(index)] = predicted[0]
            rows.append(dict(index=index, prompt=observation['prompt'],
                raw_state_shape=list(observation['state'].shape),
                raw_state_sha256=hashlib.sha256(observation['state'].tobytes()).hexdigest(),
                rgb_shape=list(observation['image'].shape),
                rgb_sha256=hashlib.sha256(observation['image'].tobytes()).hexdigest(),
                physical_action_shape=list(predicted[0].shape), finite=True,
                physical_action_absmax=float(np.abs(predicted[0]).max()),
                physical_action_sha256=hashlib.sha256(predicted[0].tobytes()).hexdigest(),
                same_input_same_noise_exact=True, repeated_max_abs_difference=0.0,
                demonstrated_future_actions_passed_to_predictor=False))
            print(json.dumps(dict(native_index=index, action_shape=list(predicted[0].shape), finite=True)), flush=True)
        if versions != {name:value._version for name, value in policy['model'].named_parameters()}:
            raise ValueError('Inference changed a model parameter')
        artifact = args.output.with_suffix('.actions.npz')
        if artifact.exists():
            raise ValueError('Never overwrite a prediction artifact')
        np.savez(artifact, **outputs)
        foreign = {name:str(module.__file__) for name, module in sys.modules.items()
            if getattr(module, '__file__', None) and '/.venv' in str(module.__file__)}
        if foreign:
            raise ValueError('A foreign virtualenv module was imported')
        report = dict(passed=True, model='XiaomiXR1', group=policy['spec']['group'],
            actual_completed_updates=policy['receipt']['actual_completed_updates'],
            scheduler_steps=40000, inference_optimizer_updates=0,
            native_full_model_strict_load=policy['receipt'], observations=rows,
            original_neural_generate_path=True, original_flow_steps=policy['model'].num_steps,
            augmentation=False, ground_truth_future_actions_input=False,
            original_full_native_state_and_action_dimensions_preserved=True,
            no_projection_expansion_or_random_missing_weights=True,
            model_parameter_versions_unchanged=True, foreign_venv_modules=foreign,
            physical_gpu=args.gpu, visible_device_count=1,
            gpu_name=torch.cuda.get_device_name(0),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
            elapsed_seconds=time.monotonic()-started,
            evidence_sha256=dict(loader=sha(args.loader), verifier=sha(Path(__file__)),
                model_config=sha(checkpoint/'model_config.json'),
                normalization=sha(checkpoint/'normalization.json'),
                native_integrity=sha(checkpoint/'integrity.json'),
                saved_physical_actions=sha(artifact)),
            actions_artifact=str(artifact), full40000_training_accepted=False,
            closed_loop_evaluation=False, scoring=False, real_hardware_connected=False,
            scope='Strict reconstruction of a real early-stop native export and four real-observation physical action forwards; not long training or closed-loop scoring.')
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(dict(passed=True, actual_completed_updates=report['actual_completed_updates'],
            complete_physical_action_dim=policy['spec']['action'], report=str(args.output))), flush=True)
