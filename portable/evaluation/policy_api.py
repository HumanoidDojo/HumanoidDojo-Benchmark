"""Small socket protocol shared by simulation and isolated model workers."""
import io
import socket
import struct

MAX_BYTES = 128 << 20
API_VERSION = 1


def exact(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size-len(data))
        if not chunk:
            raise EOFError('Policy/renderer connection closed')
        data.extend(chunk)
    return bytes(data)


def send(sock, **arrays):
    import numpy as np
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    data = stream.getvalue()
    if len(data) > MAX_BYTES:
        raise ValueError('IPC packet exceeds size limit')
    sock.sendall(struct.pack('<Q', len(data)) + data)


def receive(sock):
    import numpy as np
    size, = struct.unpack('<Q', exact(sock, 8))
    if size > MAX_BYTES:
        raise ValueError('IPC packet exceeds size limit')
    with np.load(io.BytesIO(exact(sock, size)), allow_pickle=False) as packet:
        return {name: packet[name] for name in packet.files}


def validate_actions(actions, horizon):
    import numpy as np
    array = np.asarray(actions, dtype=np.float32)
    if array.shape != (horizon, 78) or not np.isfinite(array).all():
        raise ValueError(f'Adapter must return finite physical actions ({horizon}, 78); got {array.shape}')
    return array


class PolicyClient:
    def __init__(self, address, prompt, wire_spec, timeout):
        self.spec = wire_spec
        self.sequence = 0
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        self.sock.connect(address)
        send(self.sock, op='reset', api_version=API_VERSION, instruction=prompt)
        reply = receive(self.sock)
        if str(reply.get('status')) != 'READY':
            raise RuntimeError('Policy reset failed: ' + str(reply.get('error')))

    def __call__(self, rgb, state, seed):
        send(self.sock, op='predict', sequence=self.sequence, seed=seed, rgb=rgb, state=state)
        reply = receive(self.sock)
        if 'error' in reply:
            raise RuntimeError(str(reply['error']))
        if int(reply['sequence']) != self.sequence:
            raise ValueError('Stale policy reply rejected')
        self.sequence += 1
        return validate_actions(reply['actions'], self.spec['action_horizon'])

    def close(self):
        self.sock.close()
