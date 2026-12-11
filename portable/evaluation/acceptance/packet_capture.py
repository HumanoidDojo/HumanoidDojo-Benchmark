"""Forward and record original policy_api frames without decoding their payloads.

One Unix client and one actual Unix upstream use the original little-endian
uint64 payload length. Transport exchange 0 is the reset; subsequent exchanges
are predictions. Payload operation/sequence fields remain opaque and unchanged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import stat
import struct
import time

MAX_BYTES = 128 << 20
HEADER = struct.Struct('<Q')


def _exact(connection, size, *, clean_eof=False, description='frame'):
    data = bytearray()
    while len(data) < size:
        chunk = connection.recv(size-len(data))
        if not chunk:
            if clean_eof and not data:
                return None
            raise EOFError(f'Truncated {description}: received {len(data)} of {size} bytes')
        data.extend(chunk)
    return bytes(data)


def read_frame(connection, max_bytes=MAX_BYTES):
    """Return original header+payload; None means EOF before a new header.

    EOF within a header or payload and advertised sizes above the original
    protocol bound are errors. No payload decoding or encoding is performed.
    """
    header = _exact(connection, HEADER.size, clean_eof=True, description='frame header')
    if header is None:
        return None
    size, = HEADER.unpack(header)
    if size > max_bytes:
        raise ValueError(f'IPC packet exceeds size limit: {size} > {max_bytes}')
    payload = _exact(connection, size, description='frame payload')
    return header+payload


def forward(source, destination, max_bytes=MAX_BYTES):
    """Copy one complete, validated frame verbatim and return its original bytes."""
    frame = read_frame(source, max_bytes)
    if frame is not None:
        destination.sendall(frame)
    return frame


def _write_json(path, value):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def _record(output, journal, direction, sequence, frame):
    filename = f'{direction}-{sequence:06d}.packet'
    with (output/filename).open('xb') as stream:
        stream.write(frame)
    row = dict(direction=direction, sequence=sequence, filename=filename,
               bytes=len(frame), header_bytes=HEADER.size, payload_bytes=len(frame)-HEADER.size,
               sha256=hashlib.sha256(frame).hexdigest())
    journal.write(json.dumps(row, sort_keys=True)+'\n')
    journal.flush()
    return row


class CaptureInterrupted(Exception):
    def __init__(self, signum):
        self.signum = signum
        super().__init__('Interrupted by signal '+str(signum))


def capture(listen, upstream, output, ready_file=None):
    """Capture one complete request/reply stream against a real upstream."""
    listen, upstream, output = Path(listen), Path(upstream), Path(output)
    ready_file = Path(ready_file) if ready_file else output/'ready.json'
    if listen.exists() or listen.is_symlink():
        raise ValueError('Refusing to replace an existing listening path: '+str(listen))
    if ready_file.exists() or ready_file.is_symlink():
        raise ValueError('Refusing to replace an existing ready file: '+str(ready_file))
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema='humanoiddojo-original-policy-packet-capture-v1', status='starting',
                  pid=os.getpid(), listen=str(listen), upstream=str(upstream),
                  framing='<Q payload length + original payload bytes', max_payload_bytes=MAX_BYTES,
                  payload_decoded=False, payload_reencoded=False,
                  sequence_definition='Transport exchanges: reset=0, then predictions=1..N; payload sequence remains opaque',
                  requests=0, replies=0, exchanges=0, request_bytes=0, reply_bytes=0,
                  ready_file=str(ready_file), sockets_closed=False,
                  listen_socket_removed=False, ready_file_removed=False)
    started = time.monotonic()
    sockets = []
    owned_socket = None
    ready_owned = False
    exit_code = 0
    _write_json(output/'capture.json', report)
    try:
        remote = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); sockets.append(remote)
        remote.connect(str(upstream))
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); sockets.append(listener)
        listen.parent.mkdir(parents=True, exist_ok=True)
        listener.bind(str(listen))
        owned_socket = listen.lstat().st_ino
        listener.listen(1)
        report['status'] = 'ready'
        _write_json(output/'capture.json', report)
        ready_file.parent.mkdir(parents=True, exist_ok=True)
        _write_json(ready_file, dict(status='ready', pid=os.getpid(), listen=str(listen),
                                     upstream=str(upstream), capture=str(output/'capture.json')))
        ready_owned = True
        client, _ = listener.accept(); sockets.append(client)
        report['status'] = 'running'
        _write_json(output/'capture.json', report)
        with (output/'frames.jsonl').open('x') as journal:
            sequence = 0
            while True:
                request = forward(client, remote)
                if request is None:
                    report['status'] = 'completed'
                    break
                _record(output, journal, 'request', sequence, request)
                report['requests'] += 1; report['request_bytes'] += len(request)
                reply = forward(remote, client)
                if reply is None:
                    raise EOFError('Upstream closed before reply for transport exchange '+str(sequence))
                _record(output, journal, 'reply', sequence, reply)
                report['replies'] += 1; report['reply_bytes'] += len(reply)
                sequence += 1; report['exchanges'] = sequence
                _write_json(output/'capture.json', report)
    except CaptureInterrupted as error:
        report.update(status='interrupted', signal=error.signum, error=str(error))
        exit_code = 128+error.signum
    except Exception as error:
        report.update(status='error', error=type(error).__name__+': '+str(error))
        exit_code = 2
    finally:
        for connection in reversed(sockets):
            connection.close()
        report['sockets_closed'] = all(connection.fileno() == -1 for connection in sockets)
        # Remove only the socket created by this process, never the upstream
        # or a replacement owned by another process.
        if owned_socket is not None and listen.exists():
            current = listen.lstat()
            if stat.S_ISSOCK(current.st_mode) and current.st_ino == owned_socket:
                listen.unlink()
        report['listen_socket_removed'] = owned_socket is None or not listen.exists()
        if ready_owned:
            ready_file.unlink(missing_ok=True)
        report['ready_file_removed'] = not ready_file.exists()
        report['elapsed_wall_s'] = time.monotonic()-started
        _write_json(output/'capture.json', report)
    return exit_code, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--listen', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ready-file', type=Path, help='Default: OUTPUT/ready.json; removed on exit')
    args = parser.parse_args(argv)
    previous = {}
    def interrupted(signum, _frame):
        raise CaptureInterrupted(signum)
    for signum in (signal.SIGINT, signal.SIGTERM):
        previous[signum] = signal.signal(signum, interrupted)
    try:
        code, report = capture(args.listen, args.upstream, args.output, args.ready_file)
        print(json.dumps(report, indent=2), flush=True)
        return code
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == '__main__':
    raise SystemExit(main())
