"""Local batch entrypoint with one or two isolated Isaac workers."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import signal
import sys
import threading
import time
import uuid


def read_json(path):
    return json.loads(Path(path).read_text())


def duration(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


class ProgressLog:
    """Read new log bytes and retain evidence after it leaves the log tail.

    A crash record can belong to a child process. This class reports its
    presence only; it never infers that the renderer exited or sends a signal.
    """
    crash_pattern = re.compile(r'\[crash\]\s+Crash detected in pid\s+(\d+)\b')
    frame_pattern = re.compile(r'OFFLINE_RGB episode=(\d+) frames=(\d+)/(\d+)')

    def __init__(self):
        self.identity = None
        self.offset = 0
        self.carry = ''
        self.crash_pids = set()
        self.frames = None

    def read(self, path, episode):
        path = Path(path)
        with path.open('rb') as stream:
            stat = stream.seek(0, 2)
            info = path.stat()
            identity = (str(path.resolve()), info.st_dev, info.st_ino, episode)
            if identity != self.identity or stat < self.offset:
                self.identity = identity
                self.offset = 0
                self.carry = ''
                self.crash_pids.clear()
                self.frames = None
            stream.seek(self.offset)
            while chunk := stream.read(65536):
                text = self.carry + chunk.decode('utf-8', errors='replace')
                complete, separator, partial = text.rpartition('\n')
                self.carry = partial[-4096:]
                if not separator:
                    continue
                text = complete
                self.crash_pids.update(self.crash_pattern.findall(text))
                for match in self.frame_pattern.finditer(text):
                    if int(match[1]) == episode:
                        self.frames = (int(match[2]), int(match[3]))
            self.offset = stream.tell()


def progress_detail(state, episode, log_state):
    status = state.get('status')
    if status == 'complete':
        return '渲染已完成'
    if status == 'failed':
        return '渲染失败：' + str(state.get('reason', '请查看渲染日志'))
    if status == 'cancelled':
        return '渲染已取消'
    if status != 'rendering' or not state.get('staging'):
        return '准备场景或校验数据'
    log = Path(state['staging'])/'isaac.log'
    log_state.read(log, episode)
    detail = (f'三路图像 {log_state.frames[0]}/{log_state.frames[1]} 帧组'
              if log_state.frames else 'Isaac 正在启动或加载场景')
    if log_state.crash_pids:
        pids = ','.join(sorted(log_state.crash_pids, key=int))
        measured = detail if log_state.frames else '尚未记录帧进度'
        detail = f'发现崩溃记录（PID {pids}）；{measured}；日志：{log}'
    return detail


def progress(raw, episode, position, total, started, stopped):
    marker = raw/'meta/episode_render'/f'episode_{episode:06d}.json'
    log_state = ProgressLog()
    while not stopped.wait(10):
        detail = '准备场景或校验数据'
        try:
            detail = progress_detail(read_json(marker), episode, log_state)
        except (OSError, ValueError, TypeError):
            pass
        print(f'[{position}/{total}] episode {episode:06d} | {detail} | '
              f'已用时 {duration(time.monotonic()-started)}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='本机离线批量渲染：单/双进程，三路视频写回原数据集，校验后跳过已完成条目。')
    parser.add_argument('dataset', type=Path, help='本版 deferred 模式采集的完整数据集目录')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--episode', type=int, help='只处理指定 episode，例如 0；默认全部')
    selection.add_argument('--limit', type=int, help='只处理前 N 条，超过总条数时处理全部')
    parser.add_argument('--workers', type=int, choices=(1, 2), default=1, help='同时运行的 Isaac 进程数，默认 1')
    parser.add_argument('--report-path', type=Path, help='指定新的耗时报告文件；已有文件不会覆盖')
    parser.add_argument('--preflight-only', action='store_true', help='只校验数据及版本，不启动 Isaac')
    parser.add_argument('--isaac-python', type=Path, help='覆盖本机已安装的 Isaac Python 路径')
    parser.add_argument('--path-map', type=Path, help='可选：与该数据匹配的迁移包路径映射')
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit 必须为正整数')
    if args.report_path is not None:
        args.report_path = args.report_path.expanduser().resolve()
        if args.report_path.exists():
            raise FileExistsError(f'耗时报告已存在，不能覆盖：{args.report_path}')
    batch_start = time.monotonic()
    started_unix_s = time.time()
    from g1_deferred_autorender import process_identity
    from g1_deferred_episode import _atomic
    from render_g1_deferred_dataset import run_episode_driver
    raw = args.dataset.expanduser().resolve()
    info = read_json(raw/'meta/info.json')
    meta = read_json(raw/'meta/deferred_render.json')
    link = read_json(raw/'meta/scene_recording/source_link.json')
    if meta.get('camera_mode') != 'deferred' or meta.get('sealed') is not True:
        raise ValueError('请先保存数据并结束数采，使 deferred 数据集封存；不需要关闭仿真窗口。')
    collector = link.get('collector', {})
    if (collector.get('pid') is not None and collector.get('proc_start_ticks') is not None
            and process_identity(collector['pid']) == str(collector['proc_start_ticks'])):
        raise ValueError('这个数据集的数采进程仍在运行；请结束该数采进程后再批量渲染。')
    count = int(info.get('total_episodes', 0))
    if count <= 0:
        raise ValueError('没有已保存的 episode')
    episodes = [args.episode] if args.episode is not None else list(range(count))
    if args.limit is not None:
        episodes = episodes[:args.limit]
    if any(index < 0 or index >= count for index in episodes):
        raise ValueError(f'episode 必须在 0 到 {count-1} 之间')
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    print(f'数据集：{raw}\n本机批量渲染：{len(episodes)} 条，最多 {args.workers} 个 Isaac 进程；'
          f'输出：{raw / "videos"}', flush=True)
    # Validate every selected episode before starting any expensive GPU job.
    for index in episodes:
        options = argparse.Namespace(dataset=raw, episode=index, in_place=True,
            output_dir=None, collector_handoff=None, preflight_only=True,
            isaac_python=args.isaac_python, path_map=args.path_map)
        run_episode_driver(options)
    preflight_elapsed = time.monotonic()-batch_start
    print(f'数据、源码版本和封存证据预检通过，用时 {preflight_elapsed:.1f} 秒。', flush=True)
    if args.preflight_only:
        return 0
    run_id = datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]
    report_path = args.report_path or raw/'meta/local_render_runs'/f'{run_id}.json'
    report = dict(schema_version=1, status='running', workers=args.workers, raw_dataset=str(raw),
                  selected_episodes=episodes, started_unix_s=started_unix_s,
                  preflight_elapsed_s=preflight_elapsed, results=[])
    def save(status):
        report.update(status=status, elapsed_s=time.monotonic()-batch_start,
                      updated_unix_s=time.time())
        report['render_elapsed_s'] = max(0., report['elapsed_s']-preflight_elapsed)
        report['rendered_episode_indices'] = sorted(row['episode_index'] for row in report['results']
            if row['status'] == 'complete' and not row.get('already_complete', False))
        report['skipped_episode_indices'] = sorted(row['episode_index'] for row in report['results']
            if row.get('already_complete', False))
        report['failed_episode_indices'] = sorted(row['episode_index'] for row in report['results']
            if row['status'] == 'failed')
        _atomic(report_path, report)
    save('running')
    print(f'耗时报告：{report_path}\nCtrl+C 可取消本次渲染；已保存的原始数据保留。', flush=True)
    try:
        if args.workers == 2:
            from g1_local_render_parallel import run_parallel
            def completed(row):
                report['results'].append(row)
                save('running')
                label = '已校验，跳过已有视频' if row.get('already_complete') else row['status']
                print(f'[{len(report["results"])}/{len(episodes)}] episode {row["episode_index"]:06d} '
                      f'{label} | 本条 {duration(row["elapsed_s"])} | '
                      f'累计 {duration(report["elapsed_s"])}', flush=True)
                if row.get('reason'):
                    print(row['reason'], file=sys.stderr, flush=True)
            run_parallel(raw, episodes, workers=2, isaac_python=args.isaac_python,
                         path_map=args.path_map, on_result=completed)
        for position, index in enumerate(episodes if args.workers == 1 else [], 1):
            options = argparse.Namespace(dataset=raw, episode=index, in_place=True,
                output_dir=None, collector_handoff=None, preflight_only=False,
                isaac_python=args.isaac_python, path_map=args.path_map)
            started = time.monotonic()
            stopped = threading.Event()
            monitor = threading.Thread(target=progress, args=(raw,index,position,len(episodes),started,stopped), daemon=True)
            monitor.start()
            print(f'[{position}/{len(episodes)}] 开始 episode {index:06d}', flush=True)
            row = dict(episode_index=index)
            try:
                result = run_episode_driver(options)
                row.update(status='complete', already_complete=bool(result.get('already_complete')),
                           frame_count=int(result.get('frame_count', 0)))
            except KeyboardInterrupt:
                row.update(status='cancelled', elapsed_s=time.monotonic()-started)
                report['results'].append(row)
                raise
            except Exception as exc:
                row.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
            finally:
                stopped.set()
                monitor.join(timeout=2)
            row['elapsed_s'] = time.monotonic()-started
            report['results'].append(row)
            label = '已校验，跳过已有视频' if row.get('already_complete') else row['status']
            print(f'[{position}/{len(episodes)}] {label} | 本条 {duration(row["elapsed_s"])} | '
                  f'累计 {duration(time.monotonic()-batch_start)}', flush=True)
            if row.get('reason'):
                print(row['reason'], file=sys.stderr, flush=True)
            save('running')
    except KeyboardInterrupt:
        save('cancelled')
        print(f'本次渲染已取消，原始数据保留。报告：{report_path}', flush=True)
        return 130
    except Exception as exc:
        report['reason'] = f'{type(exc).__name__}: {exc}'
        save('failed')
        raise
    result_indices = [row['episode_index'] for row in report['results']]
    if len(result_indices) != len(episodes) or set(result_indices) != set(episodes):
        report['reason'] = '调度结果与所选 episode 不一致'
        save('failed')
        raise RuntimeError(report['reason'])
    failed = sum(row['status'] == 'failed' for row in report['results'])
    skipped = sum(row.get('already_complete', False) for row in report['results'])
    save('partial_failed' if failed else 'complete')
    print(f'批量结束：新完成 {len(episodes)-failed-skipped} 条，跳过 {skipped} 条，失败 {failed} 条；'
          f'耗时 {duration(report["elapsed_s"])}。\n报告：{report_path}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('已取消预检。', file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f'未能完成本机渲染：{type(exc).__name__}: {exc}', file=sys.stderr)
        print('若提示源码/资产 SHA 不一致，请使用与数据采集版本匹配的渲染环境；不要改写原始哈希。', file=sys.stderr)
        raise SystemExit(1)
