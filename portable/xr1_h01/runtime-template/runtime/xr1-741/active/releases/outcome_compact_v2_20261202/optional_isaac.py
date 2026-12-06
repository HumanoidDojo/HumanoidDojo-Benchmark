"""Keep the primary camera available when an optional second Isaac serves a simulation."""
import hashlib
import os
from pathlib import Path
import socket
import time

from fullspeed import read, write
from pi05_borrow.borrow_client import reply_packet, state_id


class SecondCamera:
    def __init__(self, observation, service, address):
        self.primary = observation.socket
        self.primary_address = self.primary.getpeername()
        self.service = service
        self.address = address
        self.model = (observation.output / 'model.mjb').open('rb')
        self.settings = (observation.output / 'settings.json').read_text()
        self.output = str(observation.output.parent)
        self.peer = None
        self.buffer = memoryview(b'')
        self.use_second = False
        self.failed = False
        self.next_check = 0.
        self.timeout = observation.config['startup_timeout_s']

    def settimeout(self, value):
        self.timeout = value
        self.primary.settimeout(value)
        if self.peer is not None:
            self.peer.settimeout(value)

    def registered_socket(self, address):
        from isaac_transport import send, receive
        peer = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            peer.settimeout(self.timeout)
            peer.connect(str(address))
            self.model.seek(0)
            digest = hashlib.sha256()
            for block in iter(lambda: self.model.read(2 << 20), b''):
                digest.update(block)
            send(peer, op='register', observation_output=self.output, worker_pid=os.getpid(),
                 model_path=f'/proc/{os.getpid()}/fd/{self.model.fileno()}', model_sha=digest.hexdigest(),
                 settings=self.settings)
            if str(receive(peer).get('status')) != 'READY':
                raise ValueError('Secondary Isaac rejected the model')
        except BaseException:
            peer.close()
            raise
        return peer

    def sendall(self, packet):
        now = time.monotonic()
        if not self.failed and now >= self.next_check:
            self.next_check = now + 1
            try:
                self.use_second = (read(self.service/'renderer-pool.json')['ready_instances'] == 2
                                   and not (self.service/'secondary-render-failure.json').is_file())
            except (OSError, ValueError, KeyError):
                self.use_second = False
        if self.use_second and not self.failed:
            try:
                if self.peer is None:
                    self.peer = self.registered_socket(self.address)
                self.peer.sendall(packet)
                response = reply_packet(self.peer)
                if state_id(response, check_rgb=True) != state_id(packet):
                    raise ValueError('Secondary camera returned a different physical state')
                self.buffer = memoryview(response)
                return
            except (OSError, EOFError, ValueError, KeyError) as error:
                self.failed = True
                if self.peer is not None:
                    self.peer.close()
                    self.peer = None
                write(self.service/'secondary-render-failure.json',
                      dict(lease=self.service.parent.name, at=time.time(), error=str(error), worker=os.getpid()))
        for attempt in range(2):
            try:
                self.primary.sendall(packet)
                response = reply_packet(self.primary)
                if state_id(response, check_rgb=True) != state_id(packet):
                    raise ValueError('Primary camera returned a different physical state')
                self.buffer = memoryview(response)
                return
            except (OSError, EOFError, ValueError, KeyError):
                if attempt or not self.primary_address:
                    raise
                replacement = self.registered_socket(self.primary_address)
                self.primary.close()
                self.primary = replacement

    def recv(self, size):
        if self.buffer:
            result = self.buffer[:size].tobytes()
            self.buffer = self.buffer[size:]
            return result
        return self.primary.recv(size)

    def close(self):
        if self.peer is not None:
            self.peer.close()
        self.primary.close()
        self.model.close()


def open_camera(factory, env, settings, directory, service, trial):
    requested = Path(os.environ['GUOBENCH_RENDER_SOCKET'])
    if requested.name not in ('isaac', 'isaac-1'):
        return factory(env, settings, directory)
    pool = read(service/'renderer-pool.json')
    prefer_second = requested.name == 'isaac-1' or (pool['ready_instances'] < 2 and trial % 2 == 1)
    primary = requested.with_name('isaac')
    os.environ['GUOBENCH_RENDER_SOCKET'] = str(primary)
    try:
        observation = factory(env, settings, directory)
    finally:
        os.environ['GUOBENCH_RENDER_SOCKET'] = str(requested)
    if prefer_second:
        try:
            observation.socket = SecondCamera(observation, service, primary.with_name('isaac-1'))
        except BaseException:
            observation.close()
            raise
    if read(service/"checkpoint.json")["backend"] != "pi05":
        from pi05_borrow.borrow_client import install
        install(observation, service, settings["task_id"], trial)
    return observation
