"""Check that cyclic GC never runs inside guarded real-time control windows."""
from __future__ import annotations

import gc
import json
import unittest
from unittest.mock import patch

from g1_realtime_gc import RealtimeGCGuard


class RealtimeGCGuardTests(unittest.TestCase):
    def setUp(self):
        self.original_enabled = gc.isenabled()
        self.original_thresholds = gc.get_threshold()
        gc.enable()

    def tearDown(self):
        gc.set_threshold(*self.original_thresholds)
        if self.original_enabled:
            gc.enable()
        else:
            gc.disable()

    def test_collect_after_control_and_restore(self):
        guard = RealtimeGCGuard()
        with patch('g1_realtime_gc.gc.collect', return_value=7) as collect:
            begun = guard.begin()
            self.assertFalse(gc.isenabled())
            self.assertTrue(begun['active'])
            collect.assert_not_called()
            finished = guard.finish()
        self.assertTrue(gc.isenabled())
        collect.assert_called_once_with()
        self.assertFalse(finished['active'])
        self.assertEqual(finished['collections'], 1)
        self.assertEqual(finished['collected_objects'], 7)
        self.assertGreaterEqual(finished['collection_wall_s'], 0.)
        json.dumps(finished, allow_nan=False)

    def test_originally_disabled_is_preserved(self):
        gc.disable()
        guard = RealtimeGCGuard()
        with patch('g1_realtime_gc.gc.collect') as collect:
            self.assertFalse(guard.begin()['owned_gc_disable'])
            guard.finish()
            collect.assert_not_called()
        self.assertFalse(gc.isenabled())

    def test_duplicate_begin_finish_and_reuse(self):
        guard = RealtimeGCGuard()
        with patch('g1_realtime_gc.gc.collect', return_value=2) as collect:
            self.assertEqual(guard.begin(), guard.begin())
            first = guard.finish()
            self.assertEqual(first, guard.finish())
            self.assertEqual(collect.call_count, 1)
            guard.begin()
            finished = guard.finish()
            self.assertEqual(collect.call_count, 2)
        self.assertEqual(finished['windows'], 2)
        self.assertEqual(finished['collections'], 2)
        self.assertEqual(finished['collected_objects'], 4)

    def test_nested_guard_does_not_collect_or_restore_outer_window(self):
        outer, inner = RealtimeGCGuard(), RealtimeGCGuard()
        with patch('g1_realtime_gc.gc.collect', return_value=0) as collect:
            with outer:
                with inner:
                    self.assertFalse(gc.isenabled())
                    self.assertFalse(inner.snapshot()['owned_gc_disable'])
                self.assertFalse(gc.isenabled())
                collect.assert_not_called()
            collect.assert_called_once_with()
        self.assertTrue(gc.isenabled())

    def test_context_body_exception_restores_gc(self):
        guard = RealtimeGCGuard()
        with patch('g1_realtime_gc.gc.collect', return_value=0) as collect:
            with self.assertRaisesRegex(ValueError, 'control failed'):
                with guard:
                    raise ValueError('control failed')
            collect.assert_called_once_with()
        self.assertTrue(gc.isenabled())
        self.assertFalse(guard.snapshot()['active'])

    def test_collection_exception_always_restores_gc(self):
        guard = RealtimeGCGuard()
        guard.begin()
        with patch('g1_realtime_gc.gc.collect', side_effect=RuntimeError('collection failed')) as collect:
            with self.assertRaisesRegex(RuntimeError, 'collection failed'):
                guard.finish()
            collect.assert_called_once_with()
        self.assertTrue(gc.isenabled())
        self.assertFalse(guard.snapshot()['active'])
        self.assertIn('RuntimeError', guard.snapshot()['last_collection_error'])
        # A repeated cleanup never collects again or rethrows the old error.
        guard.finish()

    def test_real_cycles_are_collected_only_after_control_stops(self):
        events = []

        def callback(phase, info):
            events.append((phase, info['generation']))

        # Callbacks are installed only by this test, never by the guard.
        gc.collect()
        gc.callbacks.append(callback)
        try:
            guard = RealtimeGCGuard()
            guard.begin()
            gc.set_threshold(1, 1, 1)
            garbage = []
            for _ in range(300):
                cycle = []
                cycle.append(cycle)
                garbage.append(cycle)
            del cycle, garbage
            self.assertEqual(events, [])
            stats = guard.finish()
            self.assertTrue(any(phase == 'start' for phase, _ in events))
            self.assertGreaterEqual(stats['last_collected_objects'], 300)
            self.assertTrue(gc.isenabled())
        finally:
            gc.callbacks.remove(callback)

    def test_snapshot_cannot_mutate_guard(self):
        guard = RealtimeGCGuard()
        guard.snapshot()['active'] = True
        self.assertFalse(guard.snapshot()['active'])
        self.assertTrue(gc.isenabled())


if __name__ == '__main__':
    unittest.main(verbosity=2)
