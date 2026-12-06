"""Acknowledged simulation pause; native transport stays alive without inference."""
import json
from pathlib import Path
import time

import numpy as np


class SimulationPauseControl:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=False)
        self.request_path = self.directory/'request.json'
        self.status_path = self.directory/'status.json'
        self.release_path = self.directory/'release.json'
        self.generation = 0
        self.paused_status = None
        self._write(False)

    def _write(self, paused):
        temporary = self.request_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(generation=self.generation, paused=bool(paused)))+'\n')
        temporary.replace(self.request_path)

    def read_status(self):
        try:
            value = json.loads(self.status_path.read_text())
        except FileNotFoundError:
            return None
        if not value.get('ready') or not value.get('enabled'):
            raise RuntimeError('Native SONIC pause gate is not enabled')
        return value

    def transition(self, paused, pump, timeout=5.):
        """Wait without stepping physics; resume needs a newly computed action."""
        if not paused and self.paused_status is None:
            raise RuntimeError('Cannot resume a native gate that has not acknowledged pause')
        self.generation += 1
        self._write(paused)
        deadline = time.monotonic()+timeout
        baseline = None if self.paused_status is None else self.paused_status['completed_control_ticks']
        while True:
            pump()
            status = self.read_status()
            if status and status.get('generation') == self.generation and status.get('paused') is paused:
                if not paused and status['completed_control_ticks'] > baseline+1:
                    raise RuntimeError('Native SONIC advanced beyond the first resume action')
                if paused or (status['completed_control_ticks'] == baseline+1 and status.get('resume_held') is True):
                    if paused:
                        self.paused_status = status
                    return status
            if time.monotonic() >= deadline:
                raise RuntimeError('Native SONIC did not acknowledge '+('pause' if paused else 'a fresh resume action'))
            time.sleep(.002)

    def commit_resume(self, expected):
        """Release the verified first action; never release a stale handshake."""
        current = self.read_status()
        if (current is None or expected.get('generation') != self.generation
                or expected.get('paused') is not False or expected.get('resume_held') is not True):
            raise RuntimeError('Missing held native resume acknowledgement')
        for key in ('generation','paused','resume_held','completed_control_ticks','history_index','body_q_target'):
            if current.get(key) != expected.get(key):
                raise RuntimeError('Native resume acknowledgement changed before commit: '+key)
        if (self.paused_status is None or expected['completed_control_ticks']
                != self.paused_status['completed_control_ticks']+1):
            raise RuntimeError('Native resume acknowledgement must contain exactly one new control tick')
        temporary = self.release_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(generation=self.generation))+'\n')
        temporary.replace(self.release_path)
        self.paused_status = None

    def verify_held(self):
        status = self.read_status()
        expected = self.paused_status
        if expected is None or status is None:
            raise RuntimeError('Missing native pause acknowledgement')
        for key in ('generation','paused','resume_held','completed_control_ticks','history_index','body_q_target'):
            if status.get(key) != expected.get(key):
                raise RuntimeError('Native SONIC changed while paused: '+key)
        return status


def fresh_resume_command(status, exchange, timeout=2.):
    """Discard pipeline replies until DDS contains the first resumed native target."""
    target = np.asarray(status.get('body_q_target'), dtype=np.float64)
    if target.shape != (29,) or not np.isfinite(target).all():
        raise RuntimeError('Native pause backend did not audit its resumed motor command')
    deadline = time.monotonic()+timeout
    while True:
        command = exchange()
        if np.array_equal(np.asarray(command)[:145:5], target):
            return command
        if time.monotonic() >= deadline:
            raise RuntimeError('DDS did not deliver the verified resumed SONIC command')
        time.sleep(.001)
