"""Model-independent timing and diagnostics for real-time action chunking.

The model adapter performs conditioned inference. This module only aligns
genuine previous actions, predicts latency, and preserves the frozen prefix.

The first request establishes an episode-local 50 Hz grid. Later request
origins are quantized down to this same grid (at most 20 ms before the actual
observation receipt); consecutive rows always have 20 ms stride. A previous
plan beginning at A and a request beginning at B are aligned by (B-A)*50
integer rows. Inference runs while the old plan keeps executing. The first
delay_steps rows of the new plan represent exactly those same absolute ticks
and stay immutable, even when inference returns before they have all run.
Elapsed latency includes the request-grid quantization, queueing and model
time. A result arriving after an unfrozen old tick has already been published
is rejected; that tick cannot be retroactively changed by the new prediction.
"""
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

from g1_policy_api import ActionChunk, RTCContext

ACTION_FIELDS = ("motion_token", "left_hand_joints", "right_hand_joints")
FREQUENCY_HZ = 50.0


@dataclass(frozen=True)
class RTCSettings:
    enabled: bool = False
    initial_latency_s: float = .16
    latency_margin_steps: int = 2
    latency_window: int = 20
    latency_quantile: float = .9
    max_prefix_steps: int | None = None
    prefix_attention_schedule: str = "exp"

    @classmethod
    def from_value(cls, value):
        if isinstance(value, bool):
            value = {"enabled": value}
        settings = cls(**(value or {}))
        if (not math.isfinite(settings.initial_latency_s) or settings.initial_latency_s < 0
                or settings.latency_margin_steps < 0 or settings.latency_window < 1
                or not 0 <= settings.latency_quantile <= 1
                or settings.prefix_attention_schedule != "exp"
                or (settings.max_prefix_steps is not None and settings.max_prefix_steps < 1)):
            raise ValueError("Invalid runtime.rtc timing configuration")
        return settings


def require_rtc_capability(policy, provenance):
    capabilities = (provenance or {}).get("capabilities", {})
    if (not isinstance(capabilities, dict) or capabilities.get("rtc") is not True
            or not callable(getattr(policy, "predict_rtc", None))):
        raise TypeError("runtime.rtc is enabled but this policy does not advertise and implement RTC conditioning")


def predict_with_context(policy, observation, context):
    if context is None:
        return policy.predict(observation).validated()
    context.validated()
    return policy.predict_rtc(observation, context).validated()


class RTCController:
    """One episode's action timeline; construct a fresh instance on reset."""
    def __init__(self, settings):
        self.settings = settings
        self.anchor = None
        self.latencies = []
        self.events = []
        self.recovery_pending = False

    def request_time(self, now):
        if self.anchor is None:
            self.anchor = float(now)
        # A shared grid avoids fractional drift when preserving an old prefix.
        tick = math.floor((now - self.anchor) * FREQUENCY_HZ + 1e-7)
        return self.anchor + tick / FREQUENCY_HZ

    def prepare(self, previous, previous_started, requested):
        prediction = (float(np.quantile(self.latencies[-self.settings.latency_window:],
                                       self.settings.latency_quantile))
                      if self.latencies else self.settings.initial_latency_s)
        delay = max(1, math.ceil(prediction * FREQUENCY_HZ - 1e-7)
                    + self.settings.latency_margin_steps)
        event = {"request_monotonic_s": requested, "mode": "ordinary",
                 "prediction_latency_s": prediction, "delay_steps": delay,
                 "remaining_steps": 0, "known_steps": 0, "conditioning_horizon_steps": 0,
                 "fallback_reason": None}
        context = None
        if self.recovery_pending:
            event["fallback_reason"] = "latency_overrun_recovery"
            self.recovery_pending = False
        elif previous is None:
            event["fallback_reason"] = "warmup_no_previous_chunk"
        else:
            previous = previous.validated()
            offset_float = (requested - previous_started) * FREQUENCY_HZ
            offset = int(round(offset_float))
            if not math.isclose(offset_float, offset, abs_tol=1e-5):
                raise ValueError("RTC action chunks must share the same 50 Hz timeline")
            remaining = len(previous.motion_token) - offset
            event.update(previous_chunk_offset_steps=offset, remaining_steps=max(0, remaining))
            if offset < 0:
                raise ValueError("A previous chunk cannot start after the new observation")
            if self.settings.max_prefix_steps is not None and delay > self.settings.max_prefix_steps:
                event["fallback_reason"] = "predicted_delay_exceeds_prefix_limit"
            elif remaining <= delay:
                event["fallback_reason"] = "insufficient_genuine_future_actions"
            else:
                aligned = ActionChunk(**{name: getattr(previous, name)[offset:].copy()
                                         for name in ACTION_FIELDS})
                for name in ACTION_FIELDS:
                    getattr(aligned, name).setflags(write=False)
                context = RTCContext(aligned, delay, requested, prediction, offset, remaining,
                                     self.settings.prefix_attention_schedule).validated()
                event["mode"] = "rtc"
                event.update(known_steps=delay, conditioning_horizon_steps=remaining)
        self.events.append(event)
        return context, event

    def complete(self, result, context, event, finished, installed, backend_info=None,
                 last_published_monotonic_s=None):
        latency = max(0., finished - event["request_monotonic_s"])
        self.latencies.append(latency)
        event.update(actual_latency_s=latency,
                     installation_latency_s=installed - event["request_monotonic_s"],
                     output_horizon_steps=len(result.motion_token),
                     backend_info=backend_info or {}, accepted=True)
        if context is None:
            return result
        # A late result cannot retroactively condition on actions already sent
        # beyond its frozen interval. Keep the old plan and explicitly recover.
        elapsed_steps = math.floor((installed - context.request_monotonic_s) * FREQUENCY_HZ + 1e-7)
        published_steps = (math.floor((last_published_monotonic_s - context.request_monotonic_s)
                                      * FREQUENCY_HZ + 1e-7)
                           if last_published_monotonic_s is not None else -1)
        event.update(elapsed_steps_at_installation=elapsed_steps,
                     last_previous_step_published=published_steps)
        if elapsed_steps > context.delay_steps or published_steps >= context.delay_steps:
            event.update(accepted=False, rejection_reason="frozen_prefix_latency_overrun")
            self.recovery_pending = True
            return None
        if len(result.motion_token) <= context.delay_steps:
            raise ValueError("RTC output leaves no generated suffix beyond its frozen prefix")
        # Native conditioned samplers can change frozen values slightly during
        # decoding. Exact restoration here guarantees the live prefix contract.
        fields = {name: getattr(result, name).copy() for name in ACTION_FIELDS}
        prefix_errors = {}
        for name in ACTION_FIELDS:
            expected = getattr(context.previous_actions, name)[:context.delay_steps]
            prefix_errors[name] = float(np.max(np.abs(fields[name][:context.delay_steps] - expected)))
            fields[name][:context.delay_steps] = expected
        event["decoded_prefix_max_error"] = prefix_errors
        return ActionChunk(**fields).validated()

    def record_splice(self, event, old, old_started, new, new_started, now):
        if old is None:
            return
        old_index = min(max(0, int((now - old_started) * FREQUENCY_HZ + 1e-7)),
                        len(old.motion_token) - 1)
        new_index = min(max(0, int((now - new_started) * FREQUENCY_HZ + 1e-7)),
                        len(new.motion_token) - 1)
        event["splice"] = {"old_index": old_index, "new_index": new_index,
                           "delta_l2": {name: float(np.linalg.norm(getattr(new, name)[new_index]
                                                  - getattr(old, name)[old_index]))
                                        for name in ACTION_FIELDS}}

    def report(self):
        fallbacks = Counter(event["fallback_reason"] for event in self.events if event["fallback_reason"])
        return {"enabled": self.settings.enabled, "requests": len(self.events),
                "conditioned_requests": sum(event["mode"] == "rtc" for event in self.events),
                "accepted_conditioned_chunks": sum(event["mode"] == "rtc" and event.get("accepted", False)
                                                   for event in self.events),
                "latency_overruns": sum(event.get("rejection_reason") == "frozen_prefix_latency_overrun"
                                        for event in self.events),
                "fallback_reasons": dict(fallbacks), "events": self.events}
