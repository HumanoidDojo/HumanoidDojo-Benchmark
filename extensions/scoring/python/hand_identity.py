"""Validate the Wuji archive contract, then expose canonical intake fields.

Normalization is in memory; sealed source JSON and its signed hashes are never
rewritten. A case identifies a frozen initial condition shared across policies;
the checkpoint/task/trial queue key identifies an individual policy rollout.
"""
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

VERSION = 'wuji-intake-identity-v2-20261204'
ALIASES = {'S01': {'S01', 'ODEN'}, 'S02': {'S02'}, 'S03': {'S03'}, 'S04': {'S04', 'COFFEE'}}


def integer(value, name):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r'[0-9]+', value):
        return int(value)
    raise ValueError(name + ' must be a nonnegative integer; floats and booleans are not allowed')


def sha256_value(value, name):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError(name + ' is not a valid SHA256')
    return value


@lru_cache(maxsize=1024)
def _file_hash(path, stamp):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def model_hash(path):
    # Archives share content-addressed model symlinks; hash each target once.
    path = path.resolve(strict=True)
    stat = path.stat()
    return _file_hash(str(path), (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def binding_digest(binding):
    # Exact fullspeed.digest contract used by the source collector.
    return hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def normalize(m, outcome, binding, *, weight, task, trial, binding_sha256):
    """Reject conflicts before deriving binding.task and case.case_id."""
    aliases = ALIASES[task]
    identity, case, bound = m['identity'], m['case'], binding['identity']
    if binding.get('native_schema') != 'wuji-terminal-only-4-v1':
        raise ValueError('Unknown five-finger binding format')
    if outcome['binding_sha256'] != binding_digest(binding):
        raise ValueError('Original binding hash referenced by outcome does not match')
    records = (identity, outcome, bound)
    if any(v['checkpoint'] != weight for v in records):
        raise ValueError('Five-finger checkpoint identity does not match')
    if any(v['task'] not in aliases for v in (*records, case)):
        raise ValueError('Five-finger task identity does not match')
    if 'task' in binding and binding['task'] not in aliases:
        raise ValueError('binding.task conflicts with binding.identity.task')
    trial_number = integer(trial, 'trial')
    if any(integer(v['trial'], 'trial') != trial_number for v in (*records, case)):
        raise ValueError('Five-finger trial identity does not match')
    seed = integer(identity['seed'], 'seed')
    if any(integer(v['seed'], 'seed') != seed for v in (outcome, bound, case)):
        raise ValueError('Five-finger random seed does not match')
    if any(v['smoke_test'] is not False or type(v['formal_denominator']) is not int
           or v['formal_denominator'] != 1 for v in records):
        raise ValueError('Five-finger formal trial flags do not match')
    checkpoint_sha = sha256_value(identity['checkpoint_sha256'], 'checkpoint_sha256')
    if any(v['checkpoint_sha256'] != checkpoint_sha for v in (outcome, bound)):
        raise ValueError('Five-finger checkpoint hash does not match')
    max_steps = integer(identity['max_control_steps'], 'max_control_steps')
    if max_steps == 0 or any(integer(v['max_control_steps'], 'max_control_steps') != max_steps for v in (outcome, bound)):
        raise ValueError('Five-finger control step limit does not match')
    initial_sha = sha256_value(case['sha256'], 'initial_sha256')
    model_sha = sha256_value(m['model_sha256'], 'model_sha256')
    if binding['initial_sha256'] != initial_sha or binding['model_sha256'] != model_sha:
        raise ValueError('Five-finger initial-state or model binding does not match')
    if m['task_spec']['id'] not in aliases:
        raise ValueError('Five-finger task specification does not match the task ID')
    # task_spec.model_sha256 identifies the source asset; the recorder saves
    # the initialized runtime model. Verify the latter against binding and
    # the actual model.mjb bytes in native_row, not against the source asset.
    source_model_sha = sha256_value(m['task_spec']['model_sha256'], 'source_model_sha256')
    if m['mujoco_version'] != '3.3.1':
        raise ValueError('Five-finger MuJoCo version does not match')
    step_keys = [k for k in ('physics_step', 'physics_steps') if k in outcome]
    if not step_keys:
        raise ValueError('Five-finger archive is missing the final physics step')
    end = integer(outcome[step_keys[0]], 'physics_steps')
    if any(integer(outcome[k], k) != end for k in step_keys):
        raise ValueError('physics_step conflicts with physics_steps')
    if end > integer(m['integrated_physics_steps'], 'integrated_physics_steps'):
        raise ValueError('Final physics step exceeds archive coverage')
    if end > max_steps * integer(m['control_substeps'], 'control_substeps'):
        raise ValueError('Final physics step exceeds the formal trial limit')
    # Exclude checkpoint, file location and current time: the same frozen case
    # must keep its ID across policies, copies and repeated intake scans.
    identity_key = dict(schema='wuji-frozen-case-id-v1', task=task, trial=trial_number,
                        seed=str(seed), initial_sha256=initial_sha, model_sha256=model_sha)
    digest = hashlib.sha256(json.dumps(identity_key, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    supplied = case.get('case_id')
    if 'case_id' in case and (not isinstance(supplied, str) or not supplied.strip()):
        raise ValueError('Supplied case_id is empty or has the wrong type')
    case_id = supplied if supplied is not None else f'dexhuman-{task}-{trial_number:02d}-{digest}'
    canonical_binding = dict(binding, task=task)
    canonical_case = dict(case, task=task, case_id=case_id)
    return canonical_binding, canonical_case, end, dict(
        version=VERSION, binding_task_source='binding.identity.task', binding_task=task,
        binding_source_sha256=binding_sha256, binding_canonical_sha256=outcome['binding_sha256'],
        case_id_source='manifest.case.case_id' if supplied is not None else 'derived_sha256_v1',
        case_identity=identity_key, outcome_step_source=step_keys[0],
        checkpoint_sha256=checkpoint_sha, source_model_sha256=source_model_sha,
        replay_model_sha256=model_sha, source_archive_modified=False)
