"""Use the selected auxiliary Isaac for an observation, with the native socket as fallback."""
from collections import Counter
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import struct
import time

import numpy as np

HERE = Path(__file__).resolve().parent


def atomic(path, value):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def state_id(packet, check_rgb=False):
    with np.load(io.BytesIO(memoryview(packet)[8:]), allow_pickle=False) as arrays:
        if check_rgb:
            rgb=arrays['rgb']
            if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:
                raise ValueError('Auxiliary reply has an invalid RGB image')
        return int(arrays['sequence']), float(arrays['sim_time'])


def reply_packet(sock):
    from isaac_transport import MAX_BYTES, exact
    head = exact(sock, 8)
    size, = struct.unpack('<Q', head)
    if not 0 < size <= MAX_BYTES:
        raise ValueError('Invalid Isaac reply length')
    return head + exact(sock, size)


class BorrowSocket:
    def __init__(self, reference, service, task, trial):
        self.local = reference.socket
        primary = getattr(self.local, 'primary', self.local)
        self.local_address = primary.getpeername()
        self.local_timeout = primary.gettimeout()
        self.held_model = (reference.output/'model.mjb').open('rb')
        self.settings = (reference.output/'settings.json').read_text()
        self.output = str(reference.output.parent)
        self.token = service.parent.name
        self.case = f'{task}/{int(trial):02d}'
        self.route_file = HERE/'routes'/(self.token+'.json')
        stats_dir = HERE/'clients'/self.token
        stats_dir.mkdir(parents=True, exist_ok=True)
        self.stats_file = stats_dir/f'{task}-{int(trial):02d}-{os.getpid()}.json'
        self.digest = None
        self.peer = self.generation = None
        self.route = {}
        self.next_read = self.next_report = self.retry_after = 0.
        self.counts = Counter()
        self.last_result = self.error = self.fault = None
        self.buffer = memoryview(b'')

    def settimeout(self, value):
        self.local_timeout = value
        self.local.settimeout(value)

    def drop_peer(self):
        if self.peer is not None:
            self.peer.close()
        self.peer = self.generation = None

    def assignment(self, now):
        if now >= self.next_read:
            self.next_read = now + 1
            try:
                self.route = json.loads(self.route_file.read_text())
            except (OSError, ValueError):
                self.route = {}
        r = self.route
        if (r.get('token') == self.token and r.get('valid_until', 0) > time.time()
                and self.case in r.get('cases', ())):
            return r
        return None

    def registered_socket(self, address, timeout):
        from isaac_transport import send, receive
        if self.digest is None:
            sha = hashlib.sha256()
            self.held_model.seek(0)
            for block in iter(lambda: self.held_model.read(2<<20), b''):
                sha.update(block)
            self.digest = sha.hexdigest()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            sock.connect(address)
            send(sock, op='register', observation_output=self.output, worker_pid=os.getpid(),
                 model_path=f'/proc/{os.getpid()}/fd/{self.held_model.fileno()}',
                 model_sha=self.digest, settings=self.settings)
            if str(receive(sock).get('status')) != 'READY':
                raise ValueError('Isaac rejected the registered model')
        except BaseException:
            sock.close()
            raise
        return sock

    def connect(self, r):
        if self.peer is None or self.generation != r['generation']:
            self.drop_peer()
            self.peer = self.registered_socket(r['socket'], 45)
            self.generation = r['generation']
        return self.peer

    def on_primary(self, packet):
        """A primary left idle by a loan can expire while its Isaac is still healthy."""
        for attempt in range(2):
            try:
                self.local.sendall(packet)
                result = reply_packet(self.local)
                if state_id(result, check_rgb=True) != state_id(packet):
                    raise ValueError('Primary reply refers to a different physics state')
                self.buffer = memoryview(result)
                return
            except (OSError, EOFError, ValueError, KeyError):
                if attempt or not self.local_address:
                    raise
                replacement = self.registered_socket(self.local_address, self.local_timeout)
                self.local.close()
                self.local = replacement
                self.counts['primary_reconnects'] += 1

    def sendall(self, packet):
        now = time.monotonic()
        r = self.assignment(now)
        self.buffer = memoryview(b'')
        if r is not None and (now >= self.retry_after or not self.fault or
                              self.fault['generation'] != r['generation']):
            try:
                path = HERE/'generations'/r['generation']
                with (path/'inflight.lock').open('rb') as lock:
                    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    if (path/'draining').exists():
                        raise ConnectionAbortedError('Donor is draining')
                    peer = self.connect(r)
                    peer.sendall(packet)
                    result = reply_packet(peer)
                    sequence, sim_time = state_id(packet)
                    if (sequence, sim_time) != state_id(result,check_rgb=True):
                        raise ValueError('Auxiliary reply refers to a different physics state')
                    self.buffer = memoryview(result)
                self.counts[f"donor_gpu{r['gpu']}"] += 1
                self.last_result = dict(sequence=sequence, sim_time=sim_time, gpu=r['gpu'],
                                        generation=r['generation'], at=time.time())
                self.fault = self.error = None
                self.report(now)
                return
            except (OSError, EOFError, KeyError, ValueError) as exc:
                self.error = f'{type(exc).__name__}: {exc}'[:250]
                self.counts['local_retries'] += 1
                self.drop_peer()
                streak = self.fault['consecutive'] if self.fault and self.fault['generation']==r['generation'] else 0
                self.fault = dict(at=time.time(), generation=r['generation'], consecutive=streak+1)
                self.retry_after = time.monotonic() + min(45,4*(streak+1))
        elif self.peer is not None and (r is None or self.generation != r['generation']):
            self.drop_peer()
        self.on_primary(packet)
        self.counts['local'] += 1
        self.report(now)

    def recv(self, size):
        if len(self.buffer):
            chunk = self.buffer[:size]
            self.buffer = self.buffer[len(chunk):]
            return chunk
        return self.local.recv(size)

    def report(self, now, closed=False):
        if not closed and now < self.next_report:
            return
        self.next_report = now + 5
        try:
            atomic(self.stats_file, dict(token=self.token,case=self.case,pid=os.getpid(),at=time.time(),
                   primary_reconnect=True,
                   counts=self.counts, last_donor=self.last_result, last_error=self.error, fault=self.fault, closed=closed))
        except OSError:
            pass

    def close(self):
        self.report(time.monotonic(),closed=True)
        self.drop_peer()
        self.held_model.close()
        self.local.close()


def install(reference, service, task, trial):
    if service.name != 'service' or service.parent.parents[2].name != 'attempts':
        return
    if service.parents[2].name.startswith('GR00T-N1_7-3B_'):
        try:
            from gr00t_render_20261203.camera import ensure
            ensure(service)
        except Exception as exc:
            print('Optional GR00T camera startup:', type(exc).__name__, str(exc)[:180], flush=True)
    try:
        wrapper = BorrowSocket(reference, service, task, trial)
    except OSError:
        return
    reference.socket = wrapper
