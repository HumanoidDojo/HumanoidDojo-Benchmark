"""Read-only robot dashboard with isolated persistence and separate human reviews.

ScoringPanel.publish never performs network or disk I/O. A one-item local queue
coalesces stale live snapshots, retaining terminal records; a sender thread moves
these to a spawned process that owns HTTP and persistence. Standalone serving can
outlive a simulation and reads the same saved results. No endpoint controls a robot.
"""
from __future__ import annotations

import argparse
from g1_scoring_copy import copy_evidence
import hashlib
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import multiprocessing as mp
from pathlib import Path
import queue
import re
import signal
import sys
import threading
import time
import traceback
from urllib.parse import unquote, urlparse
import uuid
import webbrowser

HERE = Path(__file__).resolve().parent
HTML_PATH = HERE / 'scoring_panel' / 'index.html'
ID = re.compile(r'^[A-Za-z0-9_.-]{1,180}$')


def _identity(snapshot):
    value = snapshot.get('episode_id') or snapshot.get('attempt_id') or snapshot.get('case_id')
    if not isinstance(value, str) or not ID.fullmatch(value) or value in ('.', '..'):
        raise ValueError('Scoring snapshot needs a safe episode_id (or attempt_id/case_id)')
    return value


def _terminal(snapshot):
    # The scorer's `terminal` means the goal condition, not episode finality.
    if 'lifecycle' in snapshot:
        return snapshot['lifecycle'] == 'finished'
    return snapshot.get('terminal') is True


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


class _Store:
    def __init__(self, output_dir):
        self.root = Path(output_dir).resolve() / 'scoring'
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / 'episodes').mkdir(exist_ok=True)
        (self.root / 'reviews').mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.dataset_root = Path(os.environ.get('G1_DATASET_ROOT', HERE/'datasets')).resolve()
        self.previous = {}
        self.event_ids = set()
        event_path = self.root / 'events.jsonl'
        if event_path.exists():
            for line in event_path.read_text(encoding='utf-8').splitlines():
                try:
                    self.event_ids.add(json.loads(line)['event_id'])
                except (ValueError, KeyError):
                    continue
        for path in (self.root / 'episodes').glob('*.json'):
            row = self._read(path)
            if row:
                self.previous[row['episode_id']] = (
                    (row.get('status'), row.get('lifecycle'), _terminal(row)),
                    {str(p.get('id', i)): p.get('complete', p.get('completed'))
                     for i, p in enumerate(row.get('phases', []))})
        (self.root / 'index.html').write_text(HTML_PATH.read_text(encoding='utf-8'), encoding='utf-8')

    def _read(self, path):
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return None

    def publish(self, snapshot):
        episode_id = _identity(snapshot)
        row = copy_evidence(snapshot)
        row['episode_id'] = episode_id
        row['panel_received_unix_s'] = time.time()
        with self.lock:
            old = self.previous.get(episode_id)
            events = []
            state = (row.get('status'), row.get('lifecycle'), _terminal(row))
            sim_time = row.get('sim_time', row.get('elapsed_s'))
            if old is None or state != old[0]:
                events.append({'kind': 'status', 'status': row.get('status'),
                               'lifecycle': row.get('lifecycle'), 'finished': _terminal(row),
                               'sim_time': sim_time})
            phases = {str(p.get('id', i)): p.get('complete', p.get('completed'))
                      for i, p in enumerate(row.get('phases', []))}
            previous_phases = old[1] if old else {}
            phase_times = {str(p.get('id', i)): p.get('completed_sim_time')
                           for i, p in enumerate(row.get('phases', []))}
            for phase_id, complete in phases.items():
                if phase_id not in previous_phases or previous_phases[phase_id] != complete:
                    events.append({'kind': 'phase', 'phase_id': phase_id, 'complete': complete,
                                   'sim_time': phase_times[phase_id]
                                   if complete is True and phase_times[phase_id] is not None
                                   else sim_time})
            for event in row.get('events', []):
                if isinstance(event, dict) and re.search(
                        r'phase|status|failure|fatal|lifecycle|finish|start|pause|resume|'
                        r'complete|constraint|timeout|reset|stop|success',
                        str(event.get('kind', event.get('type', ''))), re.I):
                    events.append(event)
            # Fatal events are transition records, never sample-by-sample metrics.
            for event in row.get('fatal_events', []):
                if isinstance(event, dict):
                    events.append({'kind': 'failure', **event})
            self.previous[episode_id] = (state, phases)
            with (self.root / 'events.jsonl').open('a', encoding='utf-8') as stream:
                for event in events:
                    record = {'episode_id': episode_id, 'sim_time': row.get('sim_time', row.get('elapsed_s')),
                              **copy_evidence(event)}
                    # Source event identity is preferred; repeated cumulative events deduplicate.
                    identity = {'episode_id': episode_id, **copy_evidence(event)}
                    canonical = json.dumps(identity, ensure_ascii=False, sort_keys=True, allow_nan=False)
                    event_id = hashlib.sha256(canonical.encode()).hexdigest()
                    if event_id in self.event_ids:
                        continue
                    self.event_ids.add(event_id)
                    record['event_id'] = event_id
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            _atomic_json(self.root / 'episodes' / (episode_id + '.json'), row)
            _atomic_json(self.root / 'latest.json', row)

    def latest(self):
        with self.lock:
            row = self._read(self.root / 'latest.json')
            heartbeat = self._read(self.root / 'writer.json') or {}
            connected = bool(heartbeat.get('active') and time.time() - heartbeat.get('updated_unix_s', 0) < 4)
            return {'snapshot': row, 'connected': connected,
                    'writer': heartbeat, 'server_time': time.time(),
                    'events': self.events(row['episode_id']) if row else []}

    def events(self, episode_id):
        result = []
        path = self.root / 'events.jsonl'
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                try:
                    event = json.loads(line)
                    if event.get('episode_id') == episode_id:
                        result.append(event)
                except ValueError:
                    continue  # Another writer may still be appending the last line.
        return result

    def history(self):
        rows = []
        with self.lock:
            for path in (self.root / 'episodes').glob('*.json'):
                row = self._read(path)
                if not row:
                    continue
                rows.append({key: row.get(key) for key in ('episode_id', 'task_id', 'task_name', 'scene',
                    'status', 'lifecycle', 'official_score', 'formal_score', 'process_score', 'terminal',
                    'elapsed_s', 'panel_received_unix_s', 'fixture')})
        rows.sort(key=lambda row: row.get('panel_received_unix_s') or 0, reverse=True)
        return rows

    def episode(self, episode_id):
        self.validate_id(episode_id)
        with self.lock:
            row = self._read(self.root / 'episodes' / (episode_id + '.json'))
            review = self._read(self.root / 'reviews' / (episode_id + '.json'))
        return {'snapshot': row, 'review': review, 'events': self.events(episode_id)}

    @staticmethod
    def validate_id(value):
        if not isinstance(value, str) or not ID.fullmatch(value) or value in ('.', '..'):
            raise ValueError('Invalid episode_id')

    def review(self, review):
        episode_id = review.get('episode_id')
        self.validate_id(episode_id)
        with self.lock:
            source = self._read(self.root / 'episodes' / (episode_id + '.json'))
            if source is None:
                raise FileNotFoundError('Episode does not exist')
            # Do not score against evidence that is still being updated.
            if not _terminal(source):
                raise ValueError('人工复核仅允许已结束回合，实时自动证据仍在更新')
            from g1_task_scoring import apply_review
            if source.get('scoring_backend') == 'factory_scoring_20261123':
                from factory_scoring_20261123.g1_task_scoring import apply_review
            path = self.root / 'reviews' / (episode_id + '.json')
            previous = self._read(path) or {'history': []}
            source_sha256 = hashlib.sha256(json.dumps(source, sort_keys=True,
                ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            base = source
            if previous.get('latest', {}).get('source_sha256') == source_sha256:
                base = previous['latest']['result']
            result = apply_review(copy_evidence(base), copy_evidence(review))
            entry = {'saved_unix_s': time.time(), 'review': copy_evidence(review), 'result': result,
                     'source_sha256': source_sha256}
            saved = {'episode_id': episode_id, 'automatic_evidence_unchanged': True,
                     'history': previous['history'] + [entry], 'latest': entry}
            _atomic_json(path, saved)
            return saved


def _make_server(store, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send_json(self, value, status=200):
            payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            try:
                if path in ('/', '/index.html'):
                    payload = HTML_PATH.read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(payload)))
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    self.wfile.write(payload)
                elif path == '/api/latest':
                    self.send_json(store.latest())
                elif path == '/api/history':
                    self.send_json({'episodes': store.history()})
                elif path == '/api/collection':
                    from g1_collection_status import collection_overview
                    self.send_json(collection_overview(store.dataset_root))
                elif path.startswith('/api/episodes/'):
                    result = store.episode(path[len('/api/episodes/'):])
                    self.send_json(result, 200 if result['snapshot'] is not None else 404)
                else:
                    self.send_json({'error': 'not found'}, 404)
            except (ValueError, FileNotFoundError) as exc:
                self.send_json({'error': str(exc)}, 400)

        def do_POST(self):
            # Only same-origin local pages may write separate review records.
            expected = f'http://127.0.0.1:{self.server.server_port}'
            if self.headers.get('Origin') not in (None, expected):
                self.send_json({'error': 'Cross-origin review rejected'}, 403)
                return
            if urlparse(self.path).path != '/api/reviews':
                self.send_json({'error': 'not found'}, 404)
                return
            try:
                count = int(self.headers.get('Content-Length', '0'))
                if not 0 < count <= 262144:
                    raise ValueError('Invalid review size')
                review = json.loads(self.rfile.read(count))
                if not isinstance(review, dict):
                    raise ValueError('Review must be an object')
                self.send_json(store.review(review))
            except (ValueError, TypeError, KeyError, FileNotFoundError, ImportError) as exc:
                self.send_json({'error': str(exc)}, 400)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    return server


def _worker(output_dir, port, enabled, connection):
    # The parent handles terminal Ctrl+C, then sends the flush/shutdown message.
    # Interrupting both processes can discard the final scoring publication.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    server = None
    store = None
    try:
        store = _Store(output_dir)
        url = None
        if enabled:
            server = _make_server(store, port)
            url = f'http://127.0.0.1:{server.server_port}/'
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
        _atomic_json(store.root / 'url.json', {'url': url, 'enabled': bool(enabled),
                     'run_dir': str(Path(output_dir).resolve())})
        connection.send({'ready': True, 'url': url})
        while True:
            if connection.poll(1):
                envelope = connection.recv()
                if envelope is None:
                    break
                for snapshot in envelope.get('terminals', []):
                    store.publish(snapshot)
                store.publish(envelope['snapshot'])
            _atomic_json(store.root / 'writer.json', {'active': True, 'updated_unix_s': time.time()})
        _atomic_json(store.root / 'writer.json', {'active': False, 'updated_unix_s': time.time(), 'ended': True})
        connection.send({'flushed': True})
    except EOFError:
        if store is not None:
            _atomic_json(store.root / 'writer.json', {'active': False, 'updated_unix_s': time.time(), 'ended': True})
    except BaseException:
        try:
            connection.send({'error': traceback.format_exc()})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        connection.close()


class ScoringPanel:
    """Isolated HTTP + writer; publish coalesces a maxsize-one queue without I/O."""
    def __init__(self, output_dir, port=0, open_browser=False, enabled=True):
        self.output_dir = Path(output_dir).resolve()
        self._pending = queue.Queue(maxsize=1)
        self._closed = False
        self._error = None
        self._failed = False
        self._diagnostics = []
        self._flushed = threading.Event()
        self._sender = None
        self._process = None
        self._connection = None
        self.url = None
        self.enabled = bool(enabled)
        context = mp.get_context('spawn')
        try:
            self._connection, child = context.Pipe()
            self._process = context.Process(target=_worker,
                args=(str(self.output_dir), int(port), self.enabled, child), name='g1-scoring-panel')
            self._process.start()
            child.close()
            if not self._connection.poll(20):
                raise RuntimeError('Scoring panel did not initialize within 20 seconds')
            response = self._connection.recv()
            if not response.get('ready'):
                raise RuntimeError(response.get('error', 'Scoring panel failed to start'))
            self.url = response['url']
            self._sender = threading.Thread(target=self._send, name='g1-scoring-publish', daemon=True)
            self._sender.start()
            if self.url:
                print('评分面板: ' + self.url, flush=True)
                if open_browser:
                    try:
                        webbrowser.open(self.url)
                    except Exception as exc:
                        self._record_error('open_browser', exc, fatal=False)
        except KeyboardInterrupt:
            if self._process and self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2)
            if self._connection:
                self._connection.close()
            raise
        except Exception as exc:
            self._record_error('startup', exc)
            if self._process and self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2)

    def _record_error(self, operation, error, fatal=True):
        description = str(error) or type(error).__name__
        message = f'{operation}: {description}'
        self._error = message
        self._failed = self._failed or fatal
        self._diagnostics.append({'operation': operation, 'error': description,
                                  'fatal_to_writer': fatal, 'unix_s': time.time()})
        self._diagnostics = self._diagnostics[-16:]
        print('评分记录诊断（不影响机器人控制）: ' + message, file=sys.stderr, flush=True)

    @property
    def diagnostics(self):
        return {'ok': self._error is None, 'error': self._error,
                'messages': copy_evidence(self._diagnostics), 'closed': self._closed,
                'flushed': self._flushed.is_set(), 'url': self.url,
                'writer_alive': bool(self._process and self._process.is_alive())}

    def _responses(self):
        while self._connection.poll(0):
            response = self._connection.recv()
            if response.get('error'):
                raise RuntimeError(response['error'])
            if response.get('flushed'):
                self._flushed.set()
                return

    def _send(self):
        try:
            while True:
                try:
                    envelope = self._pending.get(timeout=.2)
                except queue.Empty:
                    self._responses()
                    if not self._process.is_alive():
                        raise RuntimeError('Scoring writer exited unexpectedly')
                    continue
                self._connection.send(envelope)
                if envelope is None:
                    if not self._connection.poll(15):
                        raise RuntimeError('Scoring writer flush timeout')
                    self._responses()
                    return
                self._responses()
        except Exception as exc:
            self._record_error('writer', exc)

    def publish(self, snapshot):
        if self._closed or self._failed or self._sender is None:
            return False
        try:
            _identity(snapshot)
            envelope = {'snapshot': copy_evidence(snapshot), 'terminals': []}
        except Exception as exc:
            self._record_error('publish', exc, fatal=False)
            return False
        try:
            old = self._pending.get_nowait()
        except queue.Empty:
            old = None
        if old is not None:
            envelope['terminals'].extend(old.get('terminals', []))
            if _terminal(old['snapshot']):
                envelope['terminals'].append(old['snapshot'])
        try:
            self._pending.put_nowait(envelope)
            return True
        except queue.Full:
            # A single producer is expected; never block the control loop.
            return False

    def close(self):
        if self._closed:
            return self._flushed.is_set()
        self._closed = True
        if self._sender is None:
            if self._connection:
                self._connection.close()
            return False
        # Called at a lifecycle boundary, never inside a physical substep.
        deadline = time.monotonic() + 10
        while self._sender.is_alive():
            try:
                self._pending.put(None, timeout=.1)
                break
            except queue.Full:
                if self._failed:
                    break
                if time.monotonic() > deadline:
                    self._record_error('close', 'Scoring writer queue did not drain before timeout')
                    break
        self._sender.join(timeout=20)
        self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=2)
        self._connection.close()
        if not self._flushed.is_set() and self._error is None:
            self._record_error('close', 'Scoring writer could not flush before timeout')
        return self._flushed.is_set()


def demo_snapshot():
    """Explicitly synthetic fixture, never presented as robot execution evidence."""
    from g1_task_scoring import TaskScorer
    scorer = TaskScorer('H01')
    scorer.start(0.)
    scorer.update({'sim_time': 12.3, 'terminal': True, 'constraints_ok': True,
        'phases': {p['id']: {'complete': True,
            'evidence': {'fixture': True, 'note': '合成 UI 验证证据，非机器人执行'}}
            for p in scorer.snapshot()['phases']}})
    row = scorer.finish('demo_fixture')
    row.update(episode_id='DEMO-fixture-001', scene='reference_apartment', fixture=True,
               task_name='演示样例：' + row['task_name'],
               mode='DEMO / 合成界面测试，不是实测')
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--open-browser', action='store_true')
    parser.add_argument('--demo', action='store_true', help='Add a clearly marked synthetic UI fixture')
    args = parser.parse_args(argv)
    store = _Store(args.run_dir)
    if args.demo:
        store.publish(demo_snapshot())
    server = _make_server(store, args.port)
    url = f'http://127.0.0.1:{server.server_port}/'
    _atomic_json(store.root / 'url.json', {'url': url, 'run_dir': str(args.run_dir.resolve()), 'standalone': True})
    print('评分历史面板: ' + url, flush=True)
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
