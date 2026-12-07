"""Local capture diagnostics; no changes to the installed SONIC collector."""
from collections import deque
import math
import time


class TimingThresholdMonitor:
    """Count only failures in the rolling window, and rate-limit stale warnings."""
    def __init__(self, max_failures=3, reset_timeout_sec=5, time_delta=.1,
                 clock=time.monotonic, emit=print):
        self.max_failures = max_failures
        self.reset_timeout_sec = reset_timeout_sec
        self.time_delta = time_delta
        self.clock, self.emit = clock, emit
        self.failures = deque()
        self.last_log = -float('inf')

    def reset(self):
        self.failures.clear()
        self.last_log = -float('inf')

    @property
    def failure_count(self):
        cutoff = self.clock() - self.reset_timeout_sec
        while self.failures and self.failures[0] <= cutoff:
            self.failures.popleft()
        return len(self.failures)

    def is_threshold_exceeded(self):
        return self.failure_count >= self.max_failures

    def log_time_delta(self, time_delta_sec):
        now = self.clock()
        age = abs(time_delta_sec)
        if math.isfinite(age) and age <= self.time_delta:
            # Access the property even on a healthy sample to expire old failures.
            self.failure_count
            return
        self.failures.append(now)
        if self.is_threshold_exceeded() and now - self.last_log >= 2:
            self.emit(f'SONIC pose stale: age={age:.3f}s; '
                      f'{self.failure_count} failed checks in the last {self.reset_timeout_sec}s')
            self.last_log = now


class CaptureNotReady(Exception):
    """Reject a frame before it reaches the dataset writer."""
