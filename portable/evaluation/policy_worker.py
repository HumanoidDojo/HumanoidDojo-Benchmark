"""Load exactly one adapter in its explicitly selected Python environment."""
import argparse
import importlib
import json
from pathlib import Path
import signal
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).parent))
from core import read, write, validate_model
from policy_api import API_VERSION, send, receive, validate_actions


def serve(spec_path='/run-config/model.json', socket_path='/exchange/policy.sock'):
    import socket
    import numpy as np
    spec = validate_model(read(spec_path))
    paths = spec.get('runtime_paths', {})
    sys.path[:0] = [paths.get('adapter_dir') or '/plugin',
                    str(Path(__file__).parent/'adapters')]
    module, name = spec['factory'].split(':')
    policy = getattr(importlib.import_module(module), name)(dict(
        checkpoint=paths.get('checkpoint', '/checkpoint'), parameters=spec.get('parameters', {}),
        runtime_paths=paths, model=spec))
    for method in ('reset', 'predict', 'close'):
        if not callable(getattr(policy, method, None)):
            raise TypeError('Adapter is missing ' + method + '()')
    server = connection = None
    calls = 0
    try:
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(socket_path)
        server.listen(1)
        write(Path(socket_path).parent/'policy-ready.json', dict(status='ready', model=spec['name'], api_version=API_VERSION))
        print(spec['name'] + ' policy ready', flush=True)
        connection, _ = server.accept()
        connection.settimeout(600)
        request = receive(connection)
        if str(request.get('op')) != 'reset' or int(request.get('api_version', 0)) != API_VERSION:
            raise ValueError('Policy reset/API version required')
        policy.reset(dict(instruction=str(request['instruction'])))
        send(connection, status='READY')
        with (Path(socket_path).parent/'policy-timings.jsonl').open('w') as timings:
            while True:
                try:
                    request = receive(connection)
                except EOFError:
                    break
                if str(request.get('op')) != 'predict' or int(request['sequence']) != calls:
                    raise ValueError('Invalid policy request sequence')
                rgb, state = request['rgb'], request['state']
                if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
                    raise ValueError('Expected 640x480 uint8 RGB')
                if state.shape != (spec['state_dim'],) or not np.isfinite(state).all():
                    raise ValueError('Policy state shape or values do not match model contract')
                started = time.monotonic()
                actions = validate_actions(policy.predict(dict(rgb=rgb, state=state, seed=int(request['seed']))), spec['action_horizon'])
                send(connection, sequence=calls, actions=actions)
                timings.write(json.dumps(dict(sequence=calls, seconds=time.monotonic()-started))+'\n')
                timings.flush()
                calls += 1
    except Exception as error:
        if connection is not None:
            try:
                send(connection, error=type(error).__name__ + ': ' + str(error))
            except OSError:
                pass
        raise
    finally:
        policy.close()
        if connection is not None:
            connection.close()
        if server is not None:
            server.close()
        write(Path(socket_path).parent/'policy-complete.json', dict(model=spec['name'], calls=calls))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', default='/run-config/model.json')
    parser.add_argument('--socket', default='/exchange/policy.sock')
    args = parser.parse_args()
    serve(args.spec, args.socket)
