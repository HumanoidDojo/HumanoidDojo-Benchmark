"""Index an immutable formal case plan by its declared task and trial identifiers."""
import re
from pathlib import Path

from fullspeed import digest, read

TASK_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*\Z')
TRIAL_NAME = re.compile(r'[0-9]+\Z')
MAX_LEGACY_SLOTS = 64
CONFIG = Path(__file__).resolve().parents[2] / 'offline_eval_20261202/config.json'


def gpu_limits(defaults=None):
    if defaults is None:
        defaults = read(CONFIG)['evaluation_defaults'] if CONFIG.is_file() else {}
    total = defaults.get('parallel_trials_per_gpu', 40)
    by_backend = defaults.get('parallel_trials_per_gpu_by_backend', {'pi05': 20})
    for limit in (total, *by_backend.values()):
        if type(limit) is not int or not 1 <= limit <= MAX_LEGACY_SLOTS:
            raise ValueError('Invalid formal simulation slot limit')
    return total, {backend: min(limit, total) for backend, limit in by_backend.items()}


def per_gpu_target(backend, defaults=None):
    total, overrides = gpu_limits(defaults)
    return overrides.get(backend, total)


# Compatibility for older consumers during a rolling deployment.
PARALLEL_TRIALS_PER_GPU = gpu_limits()[0]


def partition_plan(plan, plan_digest):
    cases = plan.get('cases')
    if not cases:
        return None
    tasks = {}
    for case in cases:
        task, sep, trial = case.partition('/')
        if not sep or not TASK_NAME.fullmatch(task) or not TRIAL_NAME.fullmatch(trial):
            raise ValueError('Invalid formal task/trial identifier: '+case)
        tasks.setdefault(task, []).append(trial)
    if 'trials_per_scene' in plan and sum(map(len, tasks.values())) != plan['trials_per_scene']:
        raise ValueError('Formal case list differs from the registered trial target')
    return dict(schema=1, unit='task', parallel_trials_per_gpu=per_gpu_target(plan.get('checkpoint', {}).get('backend')),
                plan_sha256=plan_digest, tasks=tasks)


def current(job, record):
    value = job.get('task_partition') or {}
    return (value.get('schema') == 1 and value.get('unit') == 'task'
            and value.get('parallel_trials_per_gpu') == per_gpu_target(record.get('backend'))
            and bool(value.get('tasks')) and value.get('plan_sha256') == record['digest'])


def reconcile(queue):
    snapshot = queue.snapshot()
    patches = {}
    for key, job in snapshot['jobs'].items():
        record = snapshot['checkpoints'][job['checkpoint']]
        if current(job, record):
            continue
        plan = read(record['path'])
        if digest(plan) != record['digest'] or plan.get('scene') != job['scene']:
            raise ValueError('Immutable task plan changed: '+key)
        value = partition_plan(plan, record['digest'])
        if value is not None:
            patches[key] = value
    if not patches:
        return 0
    count = 0
    with queue.edit() as data:
        for key, value in patches.items():
            job = data['jobs'].get(key)
            if not job:
                continue
            rec = data['checkpoints'][job['checkpoint']]
            if rec['digest'] == value['plan_sha256'] and not current(job, rec):
                job['task_partition'] = value
                count += 1
    return count
