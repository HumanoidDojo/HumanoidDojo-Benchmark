"""Start and supervise HumanoidBench teleoperation and its SONIC dataset exporter."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent


def option(args, name, default=None):
    for index, arg in enumerate(args):
        if arg == name and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith(name + '='):
            return arg.split('=', 1)[1]
    return default


def stop(process, sig, timeout=15):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f'Waiting for PID {process.pid} to finish saving and close.', flush=True)
        process.wait()


def main(argv=None):
    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    # Unknown simulation flags must pass through verbatim. argparse's default
    # abbreviation would consume --task as our --task-prompt option.
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--collect-data', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--dataset-name', help='Dataset directory name; defaults to scene_task_timestamp')
    parser.add_argument('--task-prompt', help='English task instruction saved with the dataset')
    parser.add_argument('--root-output-dir', type=Path, default=HERE/'datasets')
    parser.add_argument('--deferred-render-policy', choices=('manual', 'immediate'), default='manual')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print the resolved simulation/exporter commands without starting or stopping anything')
    args, sim_args = parser.parse_known_args(argv)
    scene = option(sim_args, '--humanoidbench-scene', option(sim_args, '--scene', 'factory'))
    task = option(sim_args, '--task')
    if task is None:
        parser.error('Specify --task for this scene')
    mode = option(sim_args, '--camera-mode', 'deferred')
    if mode not in ('live', 'deferred'):
        parser.error('--camera-mode must be live or deferred')
    if mode == 'live' and args.deferred_render_policy != 'manual':
        parser.error('--deferred-render-policy applies only to deferred camera mode')
    name = args.dataset_name or f'{scene}_{task}_{datetime.now():%Y%m%d_%H%M%S}'
    prompt = args.task_prompt
    if prompt is None:
        root = Path(option(sim_args, '--humanoidbench-root',
                           os.environ.get('HUMANOIDBENCH_ROOT', '/home/wbc/projects/humanoidbench')))
        catalog = json.loads((root/'tasks/catalog40.json').read_text())['tasks']
        row = next((row for row in catalog if row['id'] == task and scene in row['scenes']), None)
        if row is None:
            parser.error(f'{task} is not defined for {scene}')
        row = {**row, **row.get('scene_overrides', {}).get(scene, {})}
        prompt = row.get('task_prompt') or row.get('instruction_en') or row['instruction']
    if '--publish-data' not in sim_args:
        sim_args.append('--publish-data')
    if option(sim_args, '--camera-mode') is None:
        sim_args += ['--camera-mode', mode]
    if mode == 'deferred' and option(sim_args, '--appearance-profile') is None:
        sim_args += ['--appearance-profile', 'original']
    sim_cmd = [str(HERE/'run_g1_humanoidbench_teleop.sh'), *sim_args]
    child_env = os.environ.copy()
    child_env.update(G1_DATASET_ROOT=str(args.root_output_dir.resolve()),
                     G1_COLLECTION_SCENE=scene, G1_COLLECTION_TASK=task)
    exporter_cmd = [str(HERE/'run_g1_sonic_data_exporter.sh'), '--source', 'sim',
                    '--camera-mode', mode, '--dataset-name', name,
                    '--task-prompt', prompt, '--root-output-dir', str(args.root_output_dir)]
    if mode == 'deferred':
        exporter_cmd += ['--deferred-render-policy', args.deferred_render_policy]
    if args.dry_run:
        print(json.dumps(dict(scene=scene, task=task,
                              simulation_command=sim_cmd, exporter_command=exporter_cmd,
                              dataset_root=str(args.root_output_dir.resolve())),
                         ensure_ascii=False, indent=2))
        return 0
    from g1_sonic_instances import process_table, project_script, _signal, _wait, _alive
    table = process_table()
    existing = {pid: row for pid, row in table.items()
                if row['uid'] == os.getuid() and project_script(row, {'g1_sonic_data_exporter.py'})}
    if existing and '--restart-existing' not in sim_args:
        parser.error('An existing project data exporter is running; use --restart-existing to replace it')
    if existing:
        for pid, row in existing.items():
            print(f'Stopping previous data exporter PID {pid}.', flush=True)
            _signal(pid, row, signal.SIGTERM)
        _wait(existing, 20.)
        if any(_alive(pid, row) for pid, row in existing.items()):
            parser.error('Previous data exporter did not exit')
    sim = exporter = None
    ready = threading.Event()
    wrong_scene = threading.Event()
    expected_marker = f'MuJoCo teleop: {scene} / {task}:'

    def relay(process, marker=None):
        for line in process.stdout:
            print(line, end='', flush=True)
            if marker and marker in line:
                if expected_marker in line:
                    ready.set()
                else:
                    wrong_scene.set()

    try:
        print(f'Starting simulation {scene}/{task} and dataset {name}.', flush=True)
        sim = subprocess.Popen(sim_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1, start_new_session=True, env=child_env)
        threading.Thread(target=relay, args=(sim, 'MuJoCo teleop:'), daemon=True).start()
        while not ready.wait(.2):
            if wrong_scene.is_set():
                raise RuntimeError(f'Simulation task does not match {scene}/{task}; collector was not started')
            if sim.poll() is not None:
                raise RuntimeError(f'Simulation exited before the collector could start (exit {sim.returncode})')
        exporter = subprocess.Popen(exporter_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1, start_new_session=True, env=child_env)
        threading.Thread(target=relay, args=(exporter,), daemon=True).start()
        print('Simulation and data exporter are running together. Ctrl+C stops both.', flush=True)
        while True:
            if sim.poll() is not None:
                return sim.returncode
            if exporter.poll() is not None:
                raise RuntimeError(f'Data exporter exited (exit {exporter.returncode}); stopping simulation')
            time.sleep(.2)
    except KeyboardInterrupt:
        return 130
    finally:
        stop(sim, signal.SIGINT, timeout=30)
        stop(exporter, signal.SIGTERM, timeout=20)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except RuntimeError as exc:
        print(f'Collection failed: {exc}', file=sys.stderr)
        sys.exit(1)
