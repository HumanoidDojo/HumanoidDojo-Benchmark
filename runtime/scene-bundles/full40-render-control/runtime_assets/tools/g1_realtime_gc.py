"""Defer cyclic garbage collection until a real-time control window has ended.

Reference counting remains active. Call ``finish`` only after stopping the
controller; it may perform a full cyclic collection. Nested guards must end in
reverse order. No per-step work or GC callbacks are installed.
"""
from __future__ import annotations

import gc
import time


class RealtimeGCGuard:
    """Temporarily disable automatic cyclic GC while owning its restoration."""

    def __init__(self):
        self._active = False
        self._owns_disable = False
        self._stats = dict(
            policy='defer_cyclic_gc_until_control_stops',
            active=False, gc_enabled_before=None, owned_gc_disable=False,
            windows=0, collections=0, collected_objects=0,
            collection_wall_s=0., last_collection_wall_s=0.,
            last_collected_objects=None, last_collection_error=None,
            gc_enabled_after=None)

    def snapshot(self):
        """Return portable lifecycle/timing metadata without touching GC state."""
        return dict(self._stats)

    def begin(self):
        """Begin a control window; repeated calls during that window are no-ops."""
        if self._active:
            return self.snapshot()
        enabled = gc.isenabled()
        if enabled:
            gc.disable()
        self._owns_disable = enabled
        self._active = True
        self._stats.update(
            active=True, gc_enabled_before=enabled,
            owned_gc_disable=enabled, windows=self._stats['windows'] + 1,
            last_collection_wall_s=0., last_collected_objects=None,
            last_collection_error=None, gc_enabled_after=None)
        return self.snapshot()

    def finish(self):
        """After control stops, collect and restore GC only if this guard owns it.

        GC state is restored even when collection raises. A guard entered while
        GC was already disabled (including a nested guard) leaves it untouched.
        """
        if not self._active:
            return self.snapshot()
        owns_disable = self._owns_disable
        self._active = False
        self._owns_disable = False
        self._stats['active'] = False
        if not owns_disable:
            self._stats['gc_enabled_after'] = gc.isenabled()
            return self.snapshot()
        started = time.perf_counter()
        try:
            collected = int(gc.collect())
            self._stats['collections'] += 1
            self._stats['collected_objects'] += collected
            self._stats['last_collected_objects'] = collected
        except BaseException as exc:
            self._stats['last_collection_error'] = type(exc).__name__ + ': ' + str(exc)
            raise
        finally:
            # Never leave process-wide GC disabled after a failed collection.
            gc.enable()
            elapsed = time.perf_counter() - started
            self._stats['last_collection_wall_s'] = elapsed
            self._stats['collection_wall_s'] += elapsed
            self._stats['gc_enabled_after'] = gc.isenabled()
        return self.snapshot()

    def __enter__(self):
        self.begin()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.finish()
        return False
