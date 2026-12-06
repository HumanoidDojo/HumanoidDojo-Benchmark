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
    raise ValueError(name + ' 必须是非负整数，不能使用浮点数或布尔值')


def sha256_value(value, name):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError(name + ' 不是有效 SHA256')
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
        raise ValueError('未知五指手 binding 格式')
    if outcome['binding_sha256'] != binding_digest(binding):
        raise ValueError('outcome 绑定的原始 binding 哈希不符')
    records = (identity, outcome, bound)
    if any(v['checkpoint'] != weight for v in records):
        raise ValueError('五指手权重身份不符')
    if any(v['task'] not in aliases for v in (*records, case)):
        raise ValueError('五指手任务身份不符')
    if 'task' in binding and binding['task'] not in aliases:
        raise ValueError('binding.task 与 binding.identity.task 冲突')
    trial_number = integer(trial, 'trial')
    if any(integer(v['trial'], 'trial') != trial_number for v in (*records, case)):
        raise ValueError('五指手回合身份不符')
    seed = integer(identity['seed'], 'seed')
    if any(integer(v['seed'], 'seed') != seed for v in (outcome, bound, case)):
        raise ValueError('五指手随机种子不符')
    if any(v['smoke_test'] is not False or type(v['formal_denominator']) is not int
           or v['formal_denominator'] != 1 for v in records):
        raise ValueError('五指手正式回合标志不符')
    checkpoint_sha = sha256_value(identity['checkpoint_sha256'], 'checkpoint_sha256')
    if any(v['checkpoint_sha256'] != checkpoint_sha for v in (outcome, bound)):
        raise ValueError('五指手权重哈希不符')
    max_steps = integer(identity['max_control_steps'], 'max_control_steps')
    if max_steps == 0 or any(integer(v['max_control_steps'], 'max_control_steps') != max_steps for v in (outcome, bound)):
        raise ValueError('五指手控制步数上限不符')
    initial_sha = sha256_value(case['sha256'], 'initial_sha256')
    model_sha = sha256_value(m['model_sha256'], 'model_sha256')
    if binding['initial_sha256'] != initial_sha or binding['model_sha256'] != model_sha:
        raise ValueError('五指手初态或模型绑定不符')
    if m['task_spec']['id'] not in aliases:
        raise ValueError('五指手任务规格与任务编号不符')
    # task_spec.model_sha256 identifies the source asset; the recorder saves
    # the initialized runtime model. Verify the latter against binding and
    # the actual model.mjb bytes in native_row, not against the source asset.
    source_model_sha = sha256_value(m['task_spec']['model_sha256'], 'source_model_sha256')
    if m['mujoco_version'] != '3.3.1':
        raise ValueError('五指手 MuJoCo 版本不符')
    step_keys = [k for k in ('physics_step', 'physics_steps') if k in outcome]
    if not step_keys:
        raise ValueError('五指手归档缺少结束物理步数')
    end = integer(outcome[step_keys[0]], 'physics_steps')
    if any(integer(outcome[k], k) != end for k in step_keys):
        raise ValueError('physics_step 与 physics_steps 冲突')
    if end > integer(m['integrated_physics_steps'], 'integrated_physics_steps'):
        raise ValueError('结束物理步数超过归档覆盖范围')
    if end > max_steps * integer(m['control_substeps'], 'control_substeps'):
        raise ValueError('结束物理步数超过正式回合上限')
    # Exclude checkpoint, file location and current time: the same frozen case
    # must keep its ID across policies, copies and repeated intake scans.
    identity_key = dict(schema='wuji-frozen-case-id-v1', task=task, trial=trial_number,
                        seed=str(seed), initial_sha256=initial_sha, model_sha256=model_sha)
    digest = hashlib.sha256(json.dumps(identity_key, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    supplied = case.get('case_id')
    if 'case_id' in case and (not isinstance(supplied, str) or not supplied.strip()):
        raise ValueError('提供的 case_id 为空或类型不符')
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
