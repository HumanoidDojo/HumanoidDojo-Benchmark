"""Mock-only checks for optional main-thread fast CPU affinity windows."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from g1_humanoidbench_realtime_cpu import RealtimeCpuAffinity


MODULE = 'g1_humanoidbench_realtime_cpu'


class MockAffinity:
    """No test is permitted to call the real sched_setaffinity API."""

    def __init__(self, allowed, frequencies):
        self.affinity = set(allowed)
        self.frequencies = frequencies
        self.writes = []
        self.read_paths = []
        self.set_failures = []

    def get(self, pid):
        if pid != 0:
            raise AssertionError('affinity must target only the calling thread')
        return self.affinity.copy()

    def set(self, pid, cpus):
        if pid != 0:
            raise AssertionError('affinity must target only the calling thread')
        self.writes.append((pid, set(cpus)))
        if self.set_failures:
            failure = self.set_failures.pop(0)
            if failure is not None:
                raise failure
        self.affinity = set(cpus)

    def read(self, path, encoding):
        if encoding != 'ascii':
            raise AssertionError('unexpected frequency encoding')
        path = str(path)
        self.read_paths.append(path)
        cpu = int(Path(path).parents[1].name.removeprefix('cpu'))
        value = self.frequencies[cpu]
        if isinstance(value, Exception):
            raise value
        return str(value) + '\n'

    def patches(self, *, main=True, platform='linux'):
        stack = ExitStack()
        stack.enter_context(patch(f'{MODULE}.sys.platform', platform))
        stack.enter_context(patch.object(RealtimeCpuAffinity, '_is_main_thread', return_value=main))
        stack.enter_context(patch(f'{MODULE}.os.sched_getaffinity', side_effect=self.get, create=True))
        stack.enter_context(patch(f'{MODULE}.os.sched_setaffinity', side_effect=self.set, create=True))
        # Patching the class method also intercepts newly constructed Path values.
        stack.enter_context(patch(f'{MODULE}.Path.read_text', autospec=True, side_effect=self.read))
        return stack


class RealtimeCpuAffinityTests(unittest.TestCase):
    def test_hybrid_pin_and_restore_only_original_allowed_cpus(self):
        system = MockAffinity({2, 3, 7, 8}, {2: 5000000, 3: 4750000, 7: 4500000, 8: 4700000})
        with system.patches():
            guard = RealtimeCpuAffinity()
            begun = guard.begin()
            self.assertEqual(system.affinity, {2, 3})
            self.assertEqual(begun['slow_cpus'], [7])
            self.assertEqual(begun['decision'], 'applied')
            self.assertTrue(begun['active'])
            self.assertEqual(begun['frequency_khz'], {
                '2': 5000000, '3': 4750000, '7': 4500000, '8': 4700000})
            ended = guard.end()
        self.assertEqual(system.writes, [(0, {2, 3}), (0, {2, 3, 7, 8})])
        self.assertEqual(ended['decision'], 'restored')
        self.assertTrue(ended['restore_verified'])
        self.assertFalse(ended['active'])
        self.assertEqual(ended['restored_affinity'], [2, 3, 7, 8])
        self.assertEqual(len(system.read_paths), 4)
        json.dumps(ended, allow_nan=False)

    def test_homogeneous_or_only_one_allowed_group_is_noop(self):
        for frequencies in ({0: 5000, 1: 5000}, {0: 5000, 1: 4600}, {0: 3600, 1: 3600}):
            with self.subTest(frequencies=frequencies):
                system = MockAffinity({0, 1}, frequencies)
                with system.patches():
                    guard = RealtimeCpuAffinity()
                    self.assertEqual(guard.begin()['reason'], 'no_hybrid_frequency_split')
                    guard.end()
                self.assertEqual(system.writes, [])

    def test_no_read_outside_current_affinity(self):
        system = MockAffinity({5}, {5: 4000})
        with system.patches():
            state = RealtimeCpuAffinity().begin()
        self.assertEqual(state['reason'], 'no_hybrid_frequency_split')
        self.assertEqual(system.read_paths, ['/sys/devices/system/cpu/cpu5/cpufreq/cpuinfo_max_freq'])
        self.assertEqual(system.writes, [])

    def test_missing_invalid_and_nonpositive_sysfs_are_noop(self):
        for value in (FileNotFoundError('missing'), PermissionError('sysfs denied'), 'unknown', 0, -1):
            with self.subTest(value=repr(value)):
                system = MockAffinity({0, 1}, {0: 5000, 1: value})
                with system.patches():
                    state = RealtimeCpuAffinity().begin()
                self.assertEqual(state['reason'], 'incomplete_frequency_evidence')
                self.assertTrue(state['errors'])
                self.assertEqual(system.writes, [])
                self.assertFalse(state['active'])

    def test_unsupported_platform_or_worker_thread_do_not_read_or_write(self):
        for kwargs, reason in (({'platform': 'darwin'}, 'unsupported_platform'),
                               ({'main': False}, 'not_main_thread')):
            system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
            with system.patches(**kwargs):
                state = RealtimeCpuAffinity().begin()
            self.assertEqual(state['reason'], reason)
            self.assertEqual(system.read_paths, [])
            self.assertEqual(system.writes, [])

    def test_real_main_thread_identity_guard_without_pinning(self):
        import threading
        self.assertTrue(RealtimeCpuAffinity._is_main_thread())
        results = []
        worker = threading.Thread(target=lambda: results.append(RealtimeCpuAffinity._is_main_thread()))
        worker.start()
        worker.join()
        self.assertEqual(results, [False])

    def test_unavailable_affinity_api_is_noop(self):
        system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
        with system.patches(), patch(f'{MODULE}.os.sched_setaffinity', None):
            state = RealtimeCpuAffinity().begin()
        self.assertEqual(state['reason'], 'affinity_api_unavailable')
        self.assertEqual(system.writes, [])
        self.assertEqual(system.read_paths, [])

    def test_get_affinity_failure_is_noop(self):
        system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
        with system.patches(), patch(f'{MODULE}.os.sched_getaffinity', side_effect=PermissionError('denied')):
            state = RealtimeCpuAffinity().begin()
        self.assertEqual(state['reason'], 'get_affinity_failed')
        self.assertEqual(system.writes, [])

    def test_empty_affinity_is_noop(self):
        system = MockAffinity(set(), {})
        with system.patches():
            state = RealtimeCpuAffinity().begin()
        self.assertEqual(state['reason'], 'invalid_allowed_affinity')
        self.assertEqual(system.writes, [])

    def test_set_permission_failure_is_safe_noop(self):
        system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
        system.set_failures = [PermissionError('denied')]
        with system.patches():
            guard = RealtimeCpuAffinity()
            state = guard.begin()
            ended = guard.end()
        self.assertEqual(state['reason'], 'apply_failed')
        self.assertFalse(ended['active'])
        self.assertEqual(system.affinity, {0, 1})
        self.assertEqual(len(system.writes), 1)

    def test_duplicate_begin_end_and_reuse(self):
        system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
        with system.patches():
            guard = RealtimeCpuAffinity()
            self.assertEqual(guard.begin(), guard.begin())
            ended = guard.end()
            self.assertEqual(ended, guard.end())
            self.assertEqual(len(system.writes), 2)
            guard.begin()
            state = guard.end()
        self.assertEqual(state['windows'], 2)
        self.assertEqual(len(system.writes), 4)

    def test_noop_begin_is_idempotent_and_end_without_begin_is_safe(self):
        system = MockAffinity({0}, {0: 5000})
        with system.patches():
            guard = RealtimeCpuAffinity()
            self.assertEqual(guard.end(), guard.end())
            self.assertEqual(guard.begin(), guard.begin())
            ended = guard.end()
            self.assertEqual(ended, guard.end())
        self.assertEqual(len(system.read_paths), 1)
        self.assertEqual(system.writes, [])

    def test_context_exception_restores_and_propagates_body_error(self):
        system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
        with system.patches():
            guard = RealtimeCpuAffinity()
            with self.assertRaisesRegex(ValueError, 'control failed'):
                with guard:
                    self.assertEqual(system.affinity, {0})
                    raise ValueError('control failed')
            self.assertFalse(guard.snapshot()['active'])
        self.assertEqual(system.affinity, {0, 1})

    def test_inner_guard_cannot_restore_outer_original_mask(self):
        system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
        with system.patches():
            with RealtimeCpuAffinity() as outer:
                with RealtimeCpuAffinity() as inner:
                    self.assertFalse(inner.snapshot()['active'])
                self.assertEqual(system.affinity, {0})
                self.assertTrue(outer.snapshot()['active'])
        self.assertEqual(system.affinity, {0, 1})
        self.assertEqual(len(system.writes), 2)

    def test_restore_permission_failure_keeps_retryable_original_mask(self):
        system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
        with system.patches():
            guard = RealtimeCpuAffinity()
            guard.begin()
            system.set_failures = [PermissionError('restore denied')]
            failed = guard.end()
            self.assertEqual(failed['decision'], 'restore_failed')
            self.assertTrue(failed['restoration_required'])
            self.assertEqual(guard.begin(), failed)
            self.assertEqual(system.affinity, {0})
            state = guard.end()
        self.assertFalse(state['restoration_required'])
        self.assertEqual(system.affinity, {0, 1})

    def test_end_on_worker_thread_keeps_cleanup_pending_for_main(self):
        system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
        with system.patches():
            guard = RealtimeCpuAffinity()
            guard.begin()
            with patch.object(RealtimeCpuAffinity, '_is_main_thread', return_value=False):
                pending = guard.end()
            self.assertEqual(pending['decision'], 'restore_pending')
            self.assertTrue(pending['active'])
            self.assertEqual(len(system.writes), 1)
            guard.end()
        self.assertEqual(system.affinity, {0, 1})

    def test_apply_verification_failure_rolls_back(self):
        system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
        with system.patches(), patch(f'{MODULE}.os.sched_getaffinity', side_effect=[{0, 1}, {1}, {0, 1}]):
            guard = RealtimeCpuAffinity()
            state = guard.begin()
            self.assertEqual(guard.begin(), state)
            guard.end()
        self.assertEqual(state['reason'], 'apply_verification_failed')
        self.assertEqual(state['decision'], 'restored')
        self.assertFalse(state['active'])
        self.assertEqual(system.writes, [(0, {0}), (0, {0, 1})])

    def test_restore_readback_mismatch_is_pending_and_retryable(self):
        system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
        with system.patches():
            guard = RealtimeCpuAffinity()
            guard.begin()
            with patch(f'{MODULE}.os.sched_getaffinity', return_value={0}):
                state = guard.end()
            self.assertEqual(state['decision'], 'restore_failed')
            self.assertTrue(state['active'])
            self.assertFalse(state['restore_verified'])
            state = guard.end()
        self.assertEqual(state['decision'], 'restored')
        self.assertTrue(state['restore_verified'])

    def test_restore_readback_error_records_unverified_success(self):
        system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
        with system.patches():
            guard = RealtimeCpuAffinity()
            guard.begin()
            with patch(f'{MODULE}.os.sched_getaffinity', side_effect=PermissionError('readback denied')):
                state = guard.end()
        self.assertEqual(state['decision'], 'restored')
        self.assertFalse(state['restore_verified'])
        self.assertTrue(state['restore_set_succeeded'])
        self.assertFalse(state['active'])
        self.assertEqual(system.affinity, {0, 1})

    def test_snapshot_cannot_mutate_original_mask_or_evidence(self):
        system = MockAffinity({0, 1}, {0: 5000, 1: 3000})
        with system.patches():
            guard = RealtimeCpuAffinity()
            state = guard.begin()
            state['original_affinity'].clear()
            state['frequency_khz']['0'] = 1
            state['errors'].append('injected')
            guard.end()
            state = guard.snapshot()
        self.assertEqual(system.affinity, {0, 1})
        self.assertEqual(state['original_affinity'], [0, 1])
        self.assertEqual(state['frequency_khz']['0'], 5000)
        self.assertEqual(state['errors'], [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
