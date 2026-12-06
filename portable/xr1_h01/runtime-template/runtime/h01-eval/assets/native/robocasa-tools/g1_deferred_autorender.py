"""Foreground handoff from a sealed collector to its automatic RGB renderer.

No camera, controller, simulator, or GPU package is imported here. A handoff
authorizes only the current process to replace its own *closed* collector role;
it never exempts the producer or another live simulation from the idle gate.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import time

HERE = Path(__file__).resolve().parent
TERMINAL_SEALS = {'sealed', 'complete', 'completed', 'ok', 'stopped', 'failed'}


class EmptyRecording(ValueError):
    pass


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text())


def process_identity(pid):
    try:
        text = Path(f'/proc/{int(pid)}/stat').read_text()
        fields = text[text.rfind(')')+2:].split()
        return None if fields[0] == 'Z' else fields[19]
    except (OSError, ValueError, IndexError):
        return None


def current_identity():
    return {'pid': os.getpid(), 'proc_start_ticks': process_identity(os.getpid())}


def _same_identity(first, second):
    return (first.get('pid') is not None and first.get('proc_start_ticks') is not None
            and int(first['pid']) == int(second.get('pid', -1))
            and str(first['proc_start_ticks']) == str(second.get('proc_start_ticks')))


def write_auto_status(raw_dataset, status, *, source_raw_dataset=None, **details):
    path = Path(raw_dataset)/'meta/auto_render.json'
    value = {'schema_version': 1, 'status': status, 'updated_unix_s': time.time(),
             'raw_dataset': str(Path(source_raw_dataset or raw_dataset).resolve()), **details}
    temporary = path.with_name(path.name+'.'+secrets.token_hex(4)+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)
    return value


def _safe_status(raw_dataset, status, **details):
    try:
        return write_auto_status(raw_dataset, status, **details)
    except Exception as exc:
        print(f'自动渲染状态写入失败：{exc}', file=sys.stderr, flush=True)


def _eligible(raw):
    metadata = _json(raw/'meta/deferred_render.json')
    info = _json(raw/'meta/info.json')
    if (metadata.get('camera_mode') != 'deferred' or metadata.get('sealed') is not True
            or metadata.get('status') != 'pending' or metadata.get('rgb_available') is not False):
        raise ValueError('原始数据尚未正确封存，或保存失败；不能自动渲染')
    if int(info.get('total_episodes', 0)) <= 0 or int(info.get('total_frames', 0)) <= 0:
        raise EmptyRecording('没有已保存的数据帧，跳过自动渲染')
    return metadata, info


def start_after_collection(destination):
    """Called once after collector.run/cleanup; valid handoffs replace this PID.

    Returns False for ineligible/empty/failed data or handoff failures. Successful
    os.execv never returns; the same terminal can interrupt waiting/rendering.
    """
    raw = Path(destination).resolve()
    token = None
    handoff_written = False
    try:
        _eligible(raw)
        # Native cleanup can swallow a save error. Verify actual sidecars and
        # Parquet rows before handoff, rather than trusting metadata alone.
        from g1_deferred_dataset import validate_raw_dataset
        validate_raw_dataset(raw, require_sealed=True)
        link_path = raw/'meta/scene_recording/source_link.json'
        link = _json(link_path)
        identity = current_identity()
        if not identity['proc_start_ticks'] or not _same_identity(link.get('collector', {}), identity):
            raise ValueError('自动渲染交接必须来自本数据集的原采集进程')
        source_path = raw/'meta/scene_recording/source.json'
        source = _json(source_path)
        if _sha256(source_path) != link.get('manifest_sha256'):
            raise ValueError('原始场景清单哈希不匹配')
        output = raw.with_name(raw.name+'_rgb')
        if output.exists():
            raise FileExistsError(f'RGB输出已存在，不能覆盖：{output}')
        python = Path(source['humanoidbench_root'])/'.venv/bin/python'
        if not python.is_file():
            raise FileNotFoundError(python)
        token = secrets.token_urlsafe(32)
        handoff = {'schema_version': 1, 'token': token, 'raw_dataset': str(raw),
                   'collector': identity, 'created_unix_s': time.time(),
                   'raw_info_sha256': _sha256(raw/'meta/info.json'),
                   'source_link_sha256': _sha256(link_path),
                   'source_manifest_sha256': _sha256(source_path),
                   'deferred_metadata_sha256': _sha256(raw/'meta/deferred_render.json')}
        # Exclusive creation prevents duplicate callbacks from scheduling again.
        with (raw/'meta/auto_render_handoff.json').open('x') as stream:
            json.dump(handoff, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        handoff_written = True
        write_auto_status(raw, 'waiting', reason='collector_handoff', output_dir=str(output))
        print('原始采集已封存；将等待仿真关闭后自动生成RGB。此终端按Ctrl+C可取消。', flush=True)
        os.execv(str(python), [str(python), '-u', str(HERE/'render_g1_deferred_dataset.py'),
                              str(raw), '--collector-handoff', token])
        return True  # Only reached by injected exec stubs in CPU tests.
    except EmptyRecording as exc:
        _safe_status(raw, 'skipped_empty', scheduled=False, reason=str(exc))
        print(str(exc), flush=True)
        return False
    except Exception as exc:
        if handoff_written:
            path = raw/'meta/auto_render_handoff.json'
            try:
                if secrets.compare_digest(str(_json(path).get('token', '')), token):
                    path.unlink()
            except (OSError, ValueError, TypeError):
                pass
        _safe_status(raw, 'failed', scheduled=False, reason=str(exc))
        print(f'未启动自动渲染：{exc}', file=sys.stderr, flush=True)
        return False


def validate_handoff(raw_dataset, token):
    raw = Path(raw_dataset).resolve()
    proof = _json(raw/'meta/auto_render_handoff.json')
    if (proof.get('schema_version') != 1 or not isinstance(token, str)
            or not secrets.compare_digest(str(proof.get('token', '')), token)
            or proof.get('raw_dataset') != str(raw)):
        raise ValueError('无效的自动渲染交接令牌')
    if not _same_identity(proof.get('collector', {}), current_identity()):
        raise ValueError('交接令牌不属于当前原采集进程身份')
    link = _json(raw/'meta/scene_recording/source_link.json')
    if not _same_identity(link.get('collector', {}), proof['collector']):
        raise ValueError('原始采集身份与交接不一致')
    checks = {'raw_info_sha256': raw/'meta/info.json',
              'source_link_sha256': raw/'meta/scene_recording/source_link.json',
              'source_manifest_sha256': raw/'meta/scene_recording/source.json',
              'deferred_metadata_sha256': raw/'meta/deferred_render.json'}
    for key, path in checks.items():
        if _sha256(path) != proof.get(key):
            raise ValueError(f'交接后原始数据发生变化：{key}')
    _eligible(raw)
    return proof


def handoff_exempts_collector(raw_dataset, token, owner):
    proof = validate_handoff(raw_dataset, token)
    return _same_identity(owner, proof['collector'])


def active_simulations():
    result = []
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit() or int(folder.name) == os.getpid():
            continue
        try:
            arguments = (folder/'cmdline').read_bytes().split(b'\0')
            names = {Path(os.fsdecode(value)).name for value in arguments if value}
            matched = names & {'g1_humanoidbench_teleop.py', 'g1_humanoidbench_isaac.py'}
            identity = process_identity(int(folder.name))
        except OSError:
            continue
        if matched and identity is not None:
            result.append({'pid': int(folder.name), 'proc_start_ticks': identity,
                           'programs': sorted(matched)})
    return sorted(result, key=lambda row: row['pid'])


def wait_until_idle(raw_dataset, token, *, owner_probe=process_identity,
                    simulation_probe=active_simulations, sleep=time.sleep):
    """One-second light polling; no asset hashing, GPU work, or process signals."""
    raw = Path(raw_dataset).resolve()
    proof = validate_handoff(raw, token)
    source = _json(raw/'meta/scene_recording/source.json')
    link = _json(raw/'meta/scene_recording/source_link.json')
    producer = source.get('producer', {})
    if not producer.get('pid') or producer.get('proc_start_ticks') is None:
        raise ValueError('场景清单缺少生产仿真进程身份')
    if _same_identity(producer, proof['collector']):
        raise ValueError('生产仿真与交接采集器身份不能混用')
    seal_path = Path(link['manifest_path']).with_name('deferred_render_complete.json')
    previous = None
    while True:
        actual_start = owner_probe(producer['pid'])
        producer_alive = (actual_start is not None
                          and str(actual_start) == str(producer['proc_start_ticks']))
        blockers = []
        if producer_alive:
            blockers.append({'role': 'producer', **producer})
        # A reused PID with another start tick is not the original producer.
        seal = None
        if seal_path.exists():
            try:
                seal = _json(seal_path)
            except (OSError, ValueError):
                if not producer_alive:
                    raise ValueError('生产仿真已退出，但封存记录不完整')
        if seal is not None:
            if (seal.get('manifest_sha256') != link['manifest_sha256']
                    or seal.get('status') not in TERMINAL_SEALS
                    or (seal.get('producer') and not _same_identity(seal['producer'], producer))):
                raise ValueError('生产仿真封存记录与本次采集不匹配')
        elif not producer_alive:
            raise ValueError('生产仿真已退出，但缺少有效封存记录；不会无限等待')
        blockers.extend({'role': 'simulation', **row} for row in simulation_probe())
        if not blockers:
            validate_handoff(raw, token)
            return proof
        signature = json.dumps(blockers, sort_keys=True)
        if signature != previous:
            previous = signature
            write_auto_status(raw, 'waiting', reason='simulation_active', blockers=blockers)
            pids = '、'.join(str(row['pid']) for row in blockers)
            print(f'原始数据已保存，等待仿真进程退出（PID：{pids}）；Ctrl+C可取消自动渲染。', flush=True)
        sleep(1.)


@contextmanager
def render_job_lock(raw_dataset):
    """One job per canonical raw directory, held through rendering/assembly."""
    raw = Path(raw_dataset).resolve()
    path = raw.with_name('.'+raw.name+'.deferred-render.lock')
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('同一原始数据已有渲染任务，不能重复启动') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
