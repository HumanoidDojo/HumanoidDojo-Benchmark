"""Official SONIC RTC timing, expressed on our 50 Hz simulation clock."""
from collections import deque

DEFAULT_REPLAN_FRAMES = 25  # 15 policy actions at 30 Hz = 25 control ticks at 50 Hz.
INITIAL_DELAY = 6
DELAY_BUFFER_SIZE = 6
RTC_PROFILE = 'official_sonic_rtc_20261204'


class RTCTiming:
    def __init__(self):
        self.delays = deque([INITIAL_DELAY], maxlen=DELAY_BUFFER_SIZE)

    @property
    def inference_delay(self):
        return max(self.delays)

    def observe(self, frame, source_frame, *, initial=False):
        if frame < source_frame:
            raise ValueError('Prediction comes from a future control frame')
        delay = (frame - source_frame) * 30 // 50
        if delay >= 64:
            raise TimeoutError('Policy chunk expired during inference')
        # The first chunk is computed before control starts. Like the official
        # controller, retain d_init until the first actual RTC replan finishes.
        if not initial:
            self.delays.append(delay)
        return delay
