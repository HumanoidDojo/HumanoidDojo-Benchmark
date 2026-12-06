"""One lossless native physics state per replay frame, with full-rate control evidence."""
from pathlib import Path
import hashlib
import json
import os
import struct

import numpy as np
import zstandard as zstd

from fullspeed import file_sha, write
from trajectory_archive import FRAME, KINDS, PHASES, TrajectoryRecorder


SCHEMA = 'guobench-replay-frame-physics-v2'
MAGIC = b'GBPHYS2\0'
FPS = 12
PHYSICS_HZ = 500
KINDS_V2 = dict(KINDS, terminal=4)
SAMPLING = dict(fps=FPS, integration_hz=PHYSICS_HZ, schedule='round(frame_index * 500 / 12), ties up',
                clock_origin='first scored state after preparation', frame_zero_kind='boundary',
                extra_anchors=['initial preparation state', 'terminal state if outside the replay grid'],
                saved_frame_precision='original native bytes', control_hz=50)


def scheduled_step(index):
    return (2 * index * PHYSICS_HZ + FPS) // (2 * FPS)


def overlap_xor(value, previous):
    if not previous:
        return value
    data = np.frombuffer(value, np.uint8).copy()
    size = min(len(data), len(previous))
    np.bitwise_xor(data[:size], np.frombuffer(previous, np.uint8, count=size), out=data[:size])
    return data.tobytes()


def shuffle8(value, inverse=False):
    size = len(value) - len(value) % 8
    data = np.frombuffer(value, np.uint8, count=size)
    planes = data.reshape(8, -1).T if inverse else data.reshape(-1, 8).T
    return planes.tobytes() + value[size:]


def transform(raw, previous, mode):
    value = overlap_xor(raw, previous) if mode in ('xor', 'xor_shuffle') else raw
    return shuffle8(value) if mode in ('shuffle', 'xor_shuffle') else value


def invert(value, previous, mode):
    if mode in ('shuffle', 'xor_shuffle'):
        value = shuffle8(value, inverse=True)
    return overlap_xor(value, previous) if mode in ('xor', 'xor_shuffle') else value


MODES = ('raw', 'xor', 'shuffle', 'xor_shuffle')


class FrameWriter:
    def __init__(self, root, manifest, codec, chunk_frames=48):
        self.root, self.manifest = Path(root), manifest
        self.codec = codec
        self.compressor = zstd.ZstdCompressor(level=codec['level'], write_checksum=True)
        self.chunk_frames, self.frames, self.samples = chunk_frames, 0, 0
        self.stream = self.previous = None
        self.count = 0
        self.digest = hashlib.sha256()

    def add(self, kind, phase, step, scored, raw):
        if self.stream is None:
            name = f'physics-{len(self.manifest["chunks"]):06d}.bin.zst.partial'
            self.temp = self.root / name
            self.stream = self.temp.open('xb')
            self.stream.write(MAGIC)
            self.previous = None
            self.count = 0
        mode = self.codec['mode']
        encoded = self.compressor.compress(transform(raw, self.previous, mode))
        self.stream.write(FRAME.pack(KINDS_V2[kind], MODES.index(mode), PHASES[phase],
                                     step, scored, len(raw), len(encoded)))
        self.stream.write(encoded)
        self.digest.update(struct.pack('<BQ', KINDS_V2[kind], step))
        self.digest.update(raw)
        self.previous = raw
        self.count += 1
        self.frames += 1
        self.samples += kind in ('physics', 'boundary')
        if self.count >= self.chunk_frames:
            self.seal()

    def seal(self):
        if self.stream is None:
            return
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        self.stream = self.previous = None
        target = self.temp.with_suffix('')
        self.temp.replace(target)
        self.manifest['chunks'].append(dict(path=target.name, frames=self.count,
                                            bytes=target.stat().st_size, sha256=file_sha(target)))
        self.manifest.update(frames=self.frames, replay_frames=self.samples,
                             physics_frames=self.samples - int(self.samples > 0),
                             decoded_state_stream_sha256=self.digest.hexdigest())
        write(self.root / 'manifest.json', self.manifest)


def read_frames(reader):
    for chunk in reader.manifest['chunks']:
        path = reader.path / chunk['path']
        if not path.resolve().is_relative_to(reader.path.resolve()) or file_sha(path) != chunk['sha256']:
            raise ValueError(f'Invalid compact physics chunk: {path}')
        previous = None
        with path.open('rb') as f:
            if f.read(len(MAGIC)) != MAGIC:
                raise ValueError('Invalid compact physics magic')
            for _ in range(chunk['frames']):
                head = f.read(FRAME.size)
                if len(head) != FRAME.size:
                    raise ValueError('Truncated compact physics header')
                kind, flag, phase, step, scored, size, packed = FRAME.unpack(head)
                if not (size < 1 << 31 and packed < 1 << 31 and flag < len(MODES)):
                    raise ValueError('Invalid compact frame size or encoding')
                payload = f.read(packed)
                if len(payload) != packed:
                    raise ValueError('Truncated compact physics body')
                data = reader.decompressor.decompress(payload, max_output_size=size)
                if len(data) != size:
                    raise ValueError('Incorrect decoded state size')
                previous = invert(data, previous, MODES[flag])
                yield dict(kind=kind, phase=phase, global_step=step, scored_step=scored, state=previous)
            if f.read(1):
                raise ValueError('Unexpected bytes after compact chunk')


class ContactChanges:
    """Lossless transitions of the set of active collision geom pairs, including sub-frame touches."""
    def __init__(self, root):
        self.root = root
        self.temp = root / 'contact-pairs.jsonl.zst.partial'
        self.file = self.temp.open('xb')
        self.stream = zstd.ZstdCompressor(level=4).stream_writer(self.file, closefd=False)
        self.last = None
        self.events = self.steps = 0

    def update(self, data, step):
        self.steps += 1
        contacts = data.contact
        geom = contacts.geom[contacts.efc_address >= 0]
        # A contact manifold can contain several contact points for one unordered pair.
        pairs = frozenset((min(int(a), int(b)), max(int(a), int(b))) for a, b in geom)
        if pairs == self.last:
            return
        before = self.last or frozenset()
        row = [step, sorted(pairs - before), sorted(before - pairs)]
        self.stream.write((json.dumps(row, separators=(',', ':')) + '\n').encode())
        self.last = pairs
        self.events += 1

    def close(self):
        self.stream.close()
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()
        target = self.temp.with_suffix('')
        self.temp.replace(target)
        return dict(path=target.name, bytes=target.stat().st_size, sha256=file_sha(target),
                    evaluated_states=self.steps, change_records=self.events,
                    columns=['global_physics_step', 'active_geom_pairs_added', 'active_geom_pairs_removed'],
                    definition='unordered geometry ID pairs with efc_address >= 0; multiplicity and forces excluded')


class SampledRecorder(TrajectoryRecorder):
    def _open(self):
        # The base recorder also initializes the model, state ABI and policy/control blocks.
        # FrameWriter opens each compact chunk on its first actual frame.
        pass

    def __init__(self, env, path, *, codec=None, **kwargs):
        super().__init__(env, path, **kwargs)
        if abs(self.manifest['physics_timestep_s'] - 1 / PHYSICS_HZ) > 1e-12:
            raise ValueError('Replay clock differs from the native integration step')
        if codec is None:
            codec = json.loads((self.path.parents[2] / 'codec/selected.json').read_text())
        self.manifest.update(schema=SCHEMA, precision='lossless native bytes on every recorded frame',
                             sampling=SAMPLING, kinds=KINDS_V2, codec=codec,
                             integrated_physics_steps=0, replay_frames=0)
        self.writer = FrameWriter(self.path, self.manifest, codec)
        self.contacts = ContactChanges(self.path)
        self.next_index = 0
        self.last_step = self.final = None
        write(self.path / 'manifest.json', self.manifest)

    def capture(self, *, kind, phase, global_step, scored_step):
        if kind == 'inference_state':
            return
        if kind in ('initial', 'physics'):
            self.contacts.update(self.env.data, global_step)
        if kind == 'physics':
            self.manifest['integrated_physics_steps'] += 1
        self.final = (phase, global_step, scored_step)
        if kind == 'physics' and (phase != 'scored' or scored_step != scheduled_step(self.next_index)):
            return
        if kind in ('boundary', 'physics'):
            self.next_index += 1
        self.writer.add(kind, phase, global_step, scored_step, self.state.pack())
        self.last_step = global_step

    def close(self, *, finish_reason='returned', error=None):
        if self.closed:
            return
        if self.final and self.last_step != self.final[1]:
            self.writer.add('terminal', *self.final, self.state.pack())
        self._flush_arrays('inference')
        self._flush_arrays('control')
        self.manifest['contact_events'] = self.contacts.close()
        self.writer.seal()
        self.closed = True
        self.manifest.update(complete=error is None, finish_reason=finish_reason, error=error,
                             frames=self.writer.frames, replay_frames=self.writer.samples,
                             total_chunk_bytes=sum(x['bytes'] for x in self.manifest['chunks']))
        write(self.path / 'manifest.json', self.manifest)
