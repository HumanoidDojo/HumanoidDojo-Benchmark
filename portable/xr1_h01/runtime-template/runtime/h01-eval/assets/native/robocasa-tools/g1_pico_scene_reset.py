"""Local scene-reset request from a deliberate PICO right-stick long press.

The existing SONIC/collector wire format and all upstream buttons are unchanged.
Each new sender must observe a release before it can request its first reset.
"""
import json
import math
import os
from pathlib import Path
import time


class ResetLongPress:
    def __init__(self, hold_s=1., *, clock=time.monotonic):
        if not math.isfinite(hold_s) or hold_s <= 0:
            raise ValueError('Reset hold duration must be positive and finite')
        self.hold_s, self.clock = hold_s, clock
        self.armed = False
        self.since = None
        self.latched = False

    def update(self, pressed):
        if not pressed:
            self.armed, self.since, self.latched = True, None, False
            return False
        if not self.armed or self.latched:
            return False
        now = self.clock()
        if self.since is None:
            self.since = now
        if now-self.since < self.hold_s-1e-9:
            return False
        self.latched = True
        return True


def install_scene_reset(manager, request_path, *, clock=time.monotonic):
    """Observe the unused right-axis click; leave the left-axis mode key intact."""
    request_path = Path(request_path)
    original = manager.get_axis_clicks
    button = ResetLongPress(clock=clock)

    def get_axis_clicks():
        clicks = original()
        if button.update(bool(clicks[1])):
            record = {'trigger': 'pico_right_stick_hold', 'hold_s': button.hold_s,
                      'sender_pid': os.getpid(), 'requested_mono_s': clock()}
            temporary = request_path.with_name(request_path.name+f'.{os.getpid()}.tmp')
            try:
                temporary.write_text(json.dumps(record, allow_nan=False)+'\n')
                temporary.replace(request_path)
                print('PICO 场景重置：右摇杆已长按 1 秒。', flush=True)
            except OSError as exc:
                print(f'PICO 场景重置请求失败：{exc}；可使用窗口 R 键重置。', flush=True)
        return clicks

    manager.get_axis_clicks = get_axis_clicks
    return button
