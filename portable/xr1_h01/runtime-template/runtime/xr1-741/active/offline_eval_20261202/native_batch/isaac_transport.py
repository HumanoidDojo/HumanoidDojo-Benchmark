"""Length-delimited NumPy messages over a private inherited socket (no pickle)."""
import io
import struct

MAX_BYTES = 128 << 20

def exact(sock, count):
    data = bytearray()
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            raise EOFError('Isaac renderer disconnected')
        data.extend(chunk)
    return bytes(data)

def send(sock, **arrays):
    import numpy as np
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    data = stream.getvalue()
    if len(data) > MAX_BYTES:
        raise ValueError('Renderer message exceeds limit')
    sock.sendall(struct.pack('<Q', len(data)) + data)

def receive(sock):
    import numpy as np
    size, = struct.unpack('<Q', exact(sock, 8))
    if size > MAX_BYTES:
        raise ValueError('Renderer message exceeds limit')
    with np.load(io.BytesIO(exact(sock, size)), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}

