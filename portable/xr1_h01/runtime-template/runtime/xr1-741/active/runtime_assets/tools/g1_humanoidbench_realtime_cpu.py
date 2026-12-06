"""Temporarily keep the Linux teleop main thread on allowed fast CPU cores.

This does not change scheduling priority or any other thread's affinity.  A
frequency split must be observable within the calling thread's existing CPU
mask; incomplete sysfs evidence leaves that mask untouched.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import threading


class RealtimeCpuAffinity:
    """An optional, reusable main-thread affinity window with JSON evidence.

    ``begin()`` and ``end()`` are idempotent within a window.  A failed restore
    remains pending so a later ``end()`` on the main thread can retry.  All
    affinity API and sysfs failures are reported instead of escaping into the
    control loop.  Use a separate instance for a nested window.
    """

    def __init__(self) -> None:
        self._original: set[int] | None = None
        self._window_open = False
        self._active = False
        self._windows = 0
        self._state = self._new_state()

    def _new_state(self) -> dict:
        return {
            'policy': 'allowed_hybrid_cpuinfo_max_freq_v1',
            'scope': 'current_main_thread_only',
            'affinity_pid': 0,
            'fast_min_percent': 95,
            'slow_max_percent': 90,
            'frequency_source': '/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq',
            'windows': self._windows,
            'decision': 'not_started',
            'reason': 'not_started',
            'original_affinity': [],
            'target_affinity': [],
            'effective_affinity': [],
            'restored_affinity': [],
            'frequency_khz': {},
            'max_frequency_khz': None,
            'slow_cpus': [],
            'apply_attempted': False,
            'restore_attempted': False,
            'restore_set_succeeded': False,
            'restore_verified': False,
            'errors': [],
        }

    def snapshot(self) -> dict:
        """Return detached, JSON-serializable decision and restore evidence."""
        result = copy.deepcopy(self._state)
        result.update(active=self._active, window_open=self._window_open,
                      restoration_required=self._active)
        return result

    def _error(self, operation: str, error: Exception) -> None:
        self._state['errors'].append({
            'operation': operation,
            'type': type(error).__name__,
            'message': str(error),
        })

    def _skip(self, reason: str) -> dict:
        self._state.update(decision='skipped', reason=reason)
        return self.snapshot()

    @staticmethod
    def _is_main_thread() -> bool:
        return threading.current_thread() is threading.main_thread()

    def begin(self) -> dict:
        """Apply the allowed fast-core subset once, or record a safe no-op."""
        if self._window_open or self._active:
            return self.snapshot()
        self._windows += 1
        self._state = self._new_state()
        self._original = None
        self._window_open = True
        if not sys.platform.startswith('linux'):
            return self._skip('unsupported_platform')
        if not self._is_main_thread():
            return self._skip('not_main_thread')
        if not callable(getattr(os, 'sched_getaffinity', None)) or not callable(
                getattr(os, 'sched_setaffinity', None)):
            return self._skip('affinity_api_unavailable')
        try:
            allowed = set(os.sched_getaffinity(0))
            if not allowed or any(not isinstance(cpu, int) or cpu < 0 for cpu in allowed):
                return self._skip('invalid_allowed_affinity')
        except Exception as error:
            self._error('get_allowed_affinity', error)
            return self._skip('get_affinity_failed')
        self._original = allowed.copy()
        self._state['original_affinity'] = sorted(allowed)
        self._state['effective_affinity'] = sorted(allowed)
        frequencies = {}
        for cpu in sorted(allowed):
            path = Path(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq')
            try:
                frequency = int(path.read_text(encoding='ascii').strip())
                if frequency <= 0:
                    raise ValueError('cpuinfo_max_freq must be positive')
            except Exception as error:
                self._error(f'read_cpu{cpu}_max_frequency', error)
                return self._skip('incomplete_frequency_evidence')
            frequencies[cpu] = frequency
            self._state['frequency_khz'][str(cpu)] = frequency
        max_frequency = max(frequencies.values())
        fast = {cpu for cpu, frequency in frequencies.items()
                if frequency * 100 >= max_frequency * 95}
        slow = {cpu for cpu, frequency in frequencies.items()
                if frequency * 100 <= max_frequency * 90}
        self._state.update(max_frequency_khz=max_frequency,
                           target_affinity=sorted(fast), slow_cpus=sorted(slow))
        if not slow:
            return self._skip('no_hybrid_frequency_split')
        self._state['apply_attempted'] = True
        try:
            # Linux pid=0 selects this calling thread, never all process threads.
            os.sched_setaffinity(0, fast)
        except Exception as error:
            self._error('set_fast_affinity', error)
            return self._skip('apply_failed')
        self._active = True
        self._state.update(decision='applied', reason='allowed_hybrid_fast_group')
        try:
            effective = set(os.sched_getaffinity(0))
            self._state['effective_affinity'] = sorted(effective)
            if effective != fast:
                raise RuntimeError('fast affinity readback differs from requested mask')
        except Exception as error:
            self._error('verify_fast_affinity', error)
            # If a concurrent cpuset change prevented the requested subset, do
            # not leave an unverified restriction active without trying cleanup.
            self._restore('apply_verification_failed', close_window=False)
        return self.snapshot()

    def _restore(self, reason: str, *, close_window: bool = True) -> None:
        self._state['restore_attempted'] = True
        try:
            os.sched_setaffinity(0, self._original.copy())
        except Exception as error:
            self._error('restore_original_affinity', error)
            self._state.update(decision='restore_failed', reason=reason)
            return
        self._state['restore_set_succeeded'] = True
        try:
            restored = set(os.sched_getaffinity(0))
            self._state['restored_affinity'] = sorted(restored)
            self._state['effective_affinity'] = sorted(restored)
            if restored != self._original:
                self._error('verify_restore_affinity', RuntimeError(
                    'restored affinity differs from original mask; external cpuset may have changed'))
                self._state.update(decision='restore_failed', reason=reason)
                return
            self._state['restore_verified'] = True
        except Exception as error:
            # A successful set restores the requested mask even when readback
            # is unavailable.  Keep the lack of verification explicit.
            self._error('verify_restore_affinity', error)
        self._active = False
        self._window_open = not close_window
        self._state.update(decision='restored', reason=reason)

    def end(self) -> dict:
        """Restore the original mask; never apply cleanup on another thread."""
        if not self._active:
            self._window_open = False
            return self.snapshot()
        if not self._is_main_thread():
            self._state.update(decision='restore_pending', reason='not_main_thread')
            return self.snapshot()
        self._restore('window_ended')
        return self.snapshot()

    def __enter__(self) -> 'RealtimeCpuAffinity':
        self.begin()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.end()
        return False
