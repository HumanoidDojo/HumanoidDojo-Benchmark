"""Task-private atomic packets, no network, pickle, or inherited service."""
from pathlib import Path
import time
import json
import numpy as np

def save(path, **values):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    part = path.with_suffix('.partial')
    with part.open('xb') as stream:
        np.savez(stream, **values)
    part.rename(path)

def load(path):
    with np.load(path, allow_pickle=False) as packet:
        return {key: packet[key].copy() for key in packet.files}

def wait(path, timeout=1800):
    path = Path(path)
    deadline = time.monotonic() + timeout
    while not path.exists():
        error = path.parent / 'error.json'
        if error.exists():
            raise RuntimeError(error.read_text())
        if (path.parent/'STOP').exists():
            raise RuntimeError('Service stopped')
        if time.monotonic() > deadline:
            raise TimeoutError('No response: '+str(path))
        time.sleep(.05)
    return path

def call(root, index, **values):
    root = Path(root)
    save(root/f'{index:06d}-request.npz', sequence=index, **values)
    result = load(wait(root/f'{index:06d}-response.npz'))
    if int(result['sequence']) != index:
        raise ValueError('IPC sequence mismatch')
    return result

def serve(root, callback):
    root = Path(root)
    (root/'ready.json').write_text(json.dumps({'status':'ready'}))
    index = 0
    while not (root/'STOP').exists():
        path = root/f'{index:06d}-request.npz'
        if not path.exists():
            time.sleep(.05)
            continue
        request = load(path)
        if int(request['sequence']) != index:
            raise ValueError('IPC sequence mismatch')
        response = callback(request)
        response['sequence'] = index
        save(root/f'{index:06d}-response.npz', **response)
        index += 1
