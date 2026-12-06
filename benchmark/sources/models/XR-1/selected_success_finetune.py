"""Fine-tune all XR-1 parameters from the 40k checkpoint on selected successes."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import time

import torch

from h01_data import H01Dataset, STATE_PARTS
from h01_training import ROOT, cpu_validation, event_time, resources_ready, write_json
from xr1_progress import show_progress


def verify_export(checkpoint):
    file = checkpoint / 'pretrained_model/model.safetensors'
    with file.open('rb') as stream:
        size, = struct.unpack('<Q', stream.read(8))
        if not 0 < size < 16*1024**2:
            raise ValueError('Invalid trained weight header')
        header = json.loads(stream.read(size))
    intervals = sorted(value['data_offsets'] for key, value in header.items() if key != '__metadata__')
    end = 0
    for start, stop in intervals:
        if start != end or stop < start:
            raise ValueError('Trained weights contain missing or overlapping tensor data')
        end = stop
    if file.stat().st_size != 8+size+end:
        raise ValueError('Trained weight file is truncated')
    if len(list(checkpoint.glob('random_states_*.pkl'))) != 8:
        raise ValueError('Expected all eight rank RNG checkpoints')
    return {'model_bytes': file.stat().st_size, 'exported_tensors': len(intervals), 'rng_ranks': 8}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT.parent.parent/'Dataset.v1/selected')
    parser.add_argument('--initial-checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--base-step', type=int, default=40000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    if args.watch:
        if args.output is None and not (ROOT/'selected_success_latest.json').is_file():
            print('Waiting for selected-training preflight to finish...', flush=True)
            while not (ROOT/'selected_success_latest.json').is_file():
                time.sleep(2)
        output = args.output or Path(json.loads((ROOT/'selected_success_latest.json').read_text())['output'])
        while not (output/'launch_plan.json').is_file() or not (output/'run_status.json').is_file():
            time.sleep(2)
        show_progress(output)
        return
    if args.initial_checkpoint is None or args.output is None:
        parser.error('Training requires --initial-checkpoint and --output')
    if args.steps <= 0 or args.batch_size <= 0 or args.batch_size % 8 or args.learning_rate <= 0:
        parser.error('Require positive steps/lr and a positive batch size divisible by eight')
    output, checkpoint = args.output.resolve(), args.initial_checkpoint.resolve()
    data_root = args.data_root.resolve()
    if output.exists():
        raise FileExistsError(output)
    parent_progress = json.loads((checkpoint.parent/'progress.json').read_text())
    if parent_progress['global_step'] != args.base_step:
        raise ValueError('Starting checkpoint does not have the requested base step')
    exported = json.loads((data_root/'export_manifest.json').read_text())
    if exported['status'] != 'complete':
        raise ValueError('Selected data export is not complete')
    tasks = [f'H{i:02d}' for i in range(1, 9)]
    roots = tuple(Path(exported['tasks'][task]['dataset']) for task in tasks)
    if any(root.parent.resolve() != data_root for root in roots):
        raise ValueError('All training datasets must be in the selected directory')
    if any(not 1 <= exported['tasks'][task]['episodes'] <= 10 for task in tasks):
        raise ValueError('Each task must have between one and ten selected successes')
    original = json.loads((checkpoint.parent/'data_features.json').read_text())
    dataset = H01Dataset(roots)
    metadata = dataset.metadata()
    dimensions = ('state_dim', 'action_dim', 'state_order', 'action_order', 'action_dimensions', 'action_horizon')
    if any(metadata[key] != original[key] for key in dimensions):
        raise ValueError('Selected feature layout differs from the 40k checkpoint')
    parent_root = Path(original['datasets'][0]['dataset_path'])
    info = json.loads((parent_root/'meta/info.json').read_text())
    modality = json.loads((parent_root/'meta/modality.json').read_text())
    names = info['features']['observation.state']['names']
    parent_names = []
    for part in STATE_PARTS[:-1]:
        field = modality['state'][part]
        parent_names.extend(names[field['start']:field['end']])
    if metadata['state_joint_names'] != parent_names:
        raise ValueError('Selected joint order differs from the 40k training data')
    if metadata['episodes'] != exported['episodes'] or metadata['frames'] != exported['frames']:
        raise ValueError('Selected export frame/episode counts disagree')
    metadata['normalization'] = original['normalization']
    dataset.stats = {key: {name: torch.tensor(values[name], dtype=torch.float32)
                          for name in ('mean', 'std')}
                     for key, values in original['normalization'].items()}
    print('Validating selected data and starting checkpoint on CPU', flush=True)
    validation = cpu_validation(dataset, checkpoint)
    resources_ready()
    output.mkdir(parents=True)
    config = {
        'model': 'XR-1', 'stage': 'stage3', 'full_finetune': True,
        'freeze_vision_encoder': False, 'freeze_language_encoder': False,
        'train_expert_only': False, 'train_state_proj': True, 'stage1_supervised': False,
        'gpus': list(range(8)), 'steps': args.steps, 'smoke_steps': 0, 'save_steps': args.steps,
        'per_gpu_batch_size': args.batch_size//8, 'gradient_accumulation_steps': 1,
        'effective_batch_size': args.batch_size, 'data_workers': 2, 'bf16': True,
        'deepspeed_zero_stage': 2, 'learning_rate': args.learning_rate,
        'initial_checkpoint': str(checkpoint), 'resume_checkpoint': None,
        'preserve_normalization': True, 'data': metadata, 'output_dir': str(output),
        'base_training_steps': args.base_step, 'additional_training_steps': args.steps,
        'cumulative_training_steps': args.base_step+args.steps,
        'optimizer_initialization': 'fresh AdamW for selected-success fine-tuning',
        'selected_export_manifest': str(data_root/'export_manifest.json'),
    }
    command = [sys.executable, '-B', '-m', 'torch.distributed.run', '--nnodes=1', '--nproc_per_node=8',
               '--master_addr=127.0.0.1', '--master_port=29671', str(ROOT/'h01_training.py'),
               '--worker-config', str(output/'launch_plan.json')]
    config['command'] = command
    write_json(output/'launch_plan.json', config)
    write_json(output/'cpu_validation.json', validation)
    write_json(ROOT/'selected_success_latest.json', {'output': str(output), 'data_root': str(data_root),
               'initial_checkpoint': str(checkpoint), 'base_step': args.base_step,
               'additional_steps': args.steps, 'cumulative_steps': args.base_step+args.steps})
    status = {'status': 'starting', 'output_dir': str(output), 'launcher_pid': os.getpid(),
              'hostname': socket.gethostname(), 'started_at': event_time(), 'initial_step': 0}
    write_json(output/'run_status.json', status)
    child, code, completed = None, 1, False

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        with (output/'train.log').open('w') as log:
            child = subprocess.Popen(command, cwd=ROOT/'source', stdout=log, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7'),
                                     start_new_session=True)
            status.update(status='running', torchrun_pid=child.pid, log_offset=0)
            write_json(output/'run_status.json', status)
            print('Training log:', output/'train.log', flush=True)
            print('Monitor: bash', ROOT/'train_selected_success.sh', '--watch', flush=True)
            if sys.stderr.isatty():
                show_progress(output, child=child)
            code = child.wait()
        if code:
            raise RuntimeError(f'Eight-GPU training exited with code {code}; see train.log')
        final = output/f'checkpoint-{args.steps}'
        if json.loads((final/'progress.json').read_text())['global_step'] != args.steps:
            raise ValueError('Final checkpoint has the wrong completed step count')
        integrity = verify_export(final)
        alias = output/f'checkpoint-{args.base_step+args.steps}'
        alias.symlink_to(final.name, target_is_directory=True)
        lineage = {'initial_checkpoint': str(checkpoint), 'base_step': args.base_step,
                   'additional_steps': args.steps, 'cumulative_steps': args.base_step+args.steps,
                   'checkpoint': str(final), 'cumulative_checkpoint_alias': str(alias),
                   'model': str(alias/'pretrained_model'), 'integrity': integrity}
        write_json(output/'lineage.json', lineage)
        completed = True
    except BaseException as error:
        status['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        status.update(status='completed' if completed else 'failed',
                      exit_code=0 if completed else (code or 1), ended_at=event_time())
        write_json(output/'run_status.json', status)
    print('Completed:', output/f'checkpoint-{args.base_step+args.steps}/pretrained_model', flush=True)


if __name__ == '__main__':
    main()
