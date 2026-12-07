"""Bounded asynchronous evidence recording; no simulation or rendering writes."""
from g1_scoring_copy import copy_evidence
import hashlib
import json
from pathlib import Path
import queue
import multiprocessing


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _trace_writer_process(partial, records, written, errors):
    """Encode JSON outside the physics interpreter's GIL; None ends the stream."""
    try:
        with Path(partial).open('x', encoding='utf-8') as stream:
            while True:
                record = records.get()
                if record is None:
                    break
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False,
                                        separators=(',', ':'))+'\n')
                written.value += 1
            stream.flush()
    except Exception as exc:
        errors.send(f'{type(exc).__name__}: {exc}')
    finally:
        errors.close()


class QualityTraceWriter:
    """Bounded process writer; incomplete evidence is never sealed.

    JSON encoding and disk writes run in a separate interpreter. Queue transport
    preserves order; sealing also verifies that every accepted record was written.
    """
    def __init__(self, path, header, max_pending=2048):
        self.path = Path(path)
        self.partial = self.path.with_name(self.path.name + '.partial')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() or self.partial.exists():
            raise FileExistsError(f'Quality evidence already exists: {self.path}')
        context = multiprocessing.get_context('spawn')
        self.queue = context.Queue(maxsize=max_pending)
        self._written = context.Value('Q', 0, lock=False)
        self._errors, errors = context.Pipe(duplex=False)
        self.error = None
        self.closed = False
        self.digest = None
        self.accepted = 0
        self.process = context.Process(target=_trace_writer_process,
            args=(str(self.partial), self.queue, self._written, errors),
            name='quality-trace-writer', daemon=True)
        self.process.start()
        errors.close()
        self.emit_header(header)

    @property
    def written(self):
        return self._written.value

    def _check_error(self):
        if self.error is None and self._errors.poll():
            try:
                self.error = self._errors.recv()
            except EOFError:
                pass
        if self.error is None and self.process.exitcode not in (None, 0):
            self.error = f'quality_trace_worker_exit: {self.process.exitcode}'
        return self.error

    def emit_header(self, header):
        self.queue.put_nowait({'type': 'header', **copy_evidence(header)})
        self.accepted += 1

    def emit(self, kind, value, *, copy_value=True):
        """Queue evidence; copy_value=False requires an immutable snapshot."""
        if self._check_error() or self.closed:
            return False
        try:
            self.queue.put_nowait({'type': kind, 'value': copy_evidence(value) if copy_value else value})
            self.accepted += 1
            return True
        except queue.Full:
            self.error = 'quality_trace_queue_overflow: evidence is incomplete'
            return False

    def close(self, final=None):
        if not self.closed:
            if final is not None:
                self.emit('final', final)
            self.closed = True
            if not self._check_error():
                try:
                    self.queue.put(None, timeout=1.)
                except queue.Full:
                    self.error = 'quality_trace_flush_queue_full: evidence is incomplete'
                self.process.join(timeout=10.)
                if self.process.is_alive():
                    self.error = 'quality_trace_flush_timeout: evidence is incomplete'
                self._check_error()
                if self.error is None and self.written != self.accepted:
                    self.error = 'quality_trace_record_count_mismatch: evidence is incomplete'
            if self.error is not None:
                if self.process.is_alive():
                    self.process.terminate()
                self.process.join(timeout=2.)
                self.queue.cancel_join_thread()
            self.queue.close()
            if self.error is None:
                self.queue.join_thread()
                self.partial.replace(self.path)
                self.digest = file_sha256(self.path)
        return self.status()

    def status(self):
        self._check_error()
        return {'path': str(self.path), 'complete': self.closed and self.error is None and self.digest is not None,
                'sha256': self.digest, 'records_written': self.written, 'error': self.error}


def read_trace(path):
    """Read a sealed stream; reject truncation and non-finite JSON numbers."""
    header = None
    final = None
    samples = []
    events = []
    def reject(value):
        raise ValueError(f'Non-finite trace number: {value}')
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line, parse_constant=reject)
            if final is not None:
                raise ValueError('Quality trace has records after final seal')
            if header is None:
                if record.get('type') != 'header':
                    raise ValueError('Quality trace is missing its header')
                header = record
            elif record.get('type') == 'sample':
                samples.append(record['value'])
                events.append(record)
            elif record.get('type') == 'final':
                final = record['value']
            else:
                events.append(record)
    if header is None or final is None:
        raise ValueError('Quality trace was not sealed')
    return header, samples, events, final
