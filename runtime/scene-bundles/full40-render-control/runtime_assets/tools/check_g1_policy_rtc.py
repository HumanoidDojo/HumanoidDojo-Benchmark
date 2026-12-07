"""CPU checks for asynchronous RTC timing, coverage and policy capability."""
import unittest

import numpy as np

from g1_policy_api import ActionChunk
from g1_policy_rtc import (ACTION_FIELDS, RTCController, RTCSettings,
                           predict_with_context, require_rtc_capability)


def chunk(length=40, offset=0.):
    values = np.arange(length, dtype=np.float32)[:, None] / 100 + offset
    return ActionChunk(np.repeat(values, 64, axis=1),
                       np.repeat(values, 7, axis=1), np.repeat(values, 7, axis=1)).validated()


class RTCContractTests(unittest.TestCase):
    def controller(self):
        controller = RTCController(RTCSettings.from_value({"enabled": True}))
        self.assertEqual(controller.request_time(100.), 100.)
        return controller

    def test_shared_grid_preserves_every_unexecuted_frozen_action(self):
        controller = self.controller()
        previous = chunk()
        requested = controller.request_time(100.339)
        context, event = controller.prepare(previous, 100., requested)
        self.assertAlmostEqual(requested, 100.32)
        self.assertEqual(context.previous_chunk_offset_steps, 16)
        self.assertEqual(len(context.previous_actions.motion_token), 24)
        self.assertEqual(context.delay_steps, 10)
        result = controller.complete(chunk(offset=.5), context, event, 100.46, 100.48)
        self.assertIsNotNone(result)
        for name in ACTION_FIELDS:
            np.testing.assert_array_equal(getattr(result, name)[:10], getattr(previous, name)[16:26])
            np.testing.assert_array_equal(getattr(result, name)[10:], getattr(chunk(offset=.5), name)[10:])
        # Every frozen output is on the same absolute tick as the old plan,
        # including actions not yet executed when inference finishes early.
        for relative_tick in range(context.delay_steps):
            now = requested + relative_tick / 50
            old_index = int((now - 100.) * 50 + 1e-7)
            new_index = int((now - requested) * 50 + 1e-7)
            np.testing.assert_array_equal(result.motion_token[new_index], previous.motion_token[old_index])
        controller.record_splice(event, previous, 100., result, requested, 100.48)
        self.assertEqual(event["splice"]["delta_l2"]["motion_token"], 0.)

    def test_insufficient_future_is_not_repeated_or_padded(self):
        controller = self.controller()
        context, event = controller.prepare(chunk(), 100., controller.request_time(100.62))
        self.assertIsNone(context)
        self.assertEqual(event["remaining_steps"], 9)
        self.assertEqual(event["fallback_reason"], "insufficient_genuine_future_actions")

    def test_latency_overrun_keeps_previous_plan_and_explicitly_recovers(self):
        controller = self.controller()
        previous = chunk()
        context, event = controller.prepare(previous, 100., controller.request_time(100.32))
        result = controller.complete(chunk(offset=.5), context, event, 100.53, 100.54)
        self.assertIsNone(result)
        self.assertFalse(event["accepted"])
        self.assertEqual(controller.report()["latency_overruns"], 1)
        context, recovery = controller.prepare(previous, 100., controller.request_time(100.54))
        self.assertIsNone(context)
        self.assertEqual(recovery["fallback_reason"], "latency_overrun_recovery")
        self.assertGreater(recovery["prediction_latency_s"], .2)
        np.testing.assert_array_equal(previous.motion_token, chunk().motion_token)

    def test_installation_delay_counts_even_when_model_finished_in_time(self):
        controller = self.controller()
        context, event = controller.prepare(chunk(), 100., controller.request_time(100.32))
        self.assertIsNone(controller.complete(chunk(), context, event, 100.45, 100.55))

    def test_first_suffix_tick_can_arrive_on_time_but_cannot_rewrite_published_tick(self):
        controller = self.controller()
        context, event = controller.prepare(chunk(), 100., controller.request_time(100.32))
        self.assertIsNotNone(controller.complete(chunk(), context, event, 100.51, 100.525,
                                               last_published_monotonic_s=100.50))
        controller = self.controller()
        context, event = controller.prepare(chunk(), 100., 100.32)
        # The old, unfrozen row 10 has now really been sent; the same predicted
        # installation tick cannot claim to condition on that unknown action.
        self.assertIsNone(controller.complete(chunk(), context, event, 100.51, 100.525,
                                            last_published_monotonic_s=100.52))

    def test_async_conditioning_cannot_mutate_the_live_old_plan(self):
        controller = self.controller()
        previous = chunk()
        context, _ = controller.prepare(previous, 100., 100.2)
        with self.assertRaises(ValueError):
            context.previous_actions.motion_token[:] = .75
        np.testing.assert_array_equal(previous.motion_token, chunk().motion_token)

    def test_runtime_settings_accept_the_documented_schedule(self):
        self.assertEqual(RTCSettings.from_value({"enabled": True,
                                                "prefix_attention_schedule": "exp"}).prefix_attention_schedule, "exp")
        with self.assertRaises(ValueError):
            RTCSettings.from_value({"enabled": True, "prefix_attention_schedule": "unknown"})

    def test_first_request_and_episode_reset_have_no_invented_history(self):
        controller = self.controller()
        context, event = controller.prepare(None, 0., 100.)
        self.assertIsNone(context)
        self.assertEqual(event["fallback_reason"], "warmup_no_previous_chunk")
        reset = RTCController(controller.settings)
        self.assertEqual(reset.report()["requests"], 0)
        self.assertEqual(reset.request_time(200.), 200.)
        self.assertEqual(reset.latencies, [])

    def test_prefix_limit_rejects_instead_of_shortening_a_latency_constraint(self):
        controller = RTCController(RTCSettings(enabled=True, max_prefix_steps=5))
        controller.request_time(100.)
        context, event = controller.prepare(chunk(), 100., 100.2)
        self.assertIsNone(context)
        self.assertEqual(event["fallback_reason"], "predicted_delay_exceeds_prefix_limit")

    def test_incompatible_time_grid_rejected(self):
        controller = self.controller()
        with self.assertRaises(ValueError):
            controller.prepare(chunk(), 99.999, 100.2)

    def test_optional_policy_extension_is_real_conditioned_dispatch(self):
        class Policy:
            def predict(self, observation):
                return chunk(offset=.1)

            def predict_rtc(self, observation, context):
                # A model fixture uses the supplied previous actions as input.
                return chunk(offset=float(context.previous_actions.motion_token[0, 0]))

        policy = Policy()
        require_rtc_capability(policy, {"capabilities": {"rtc": True}})
        with self.assertRaises(TypeError):
            require_rtc_capability(policy, {})
        with self.assertRaises(TypeError):
            require_rtc_capability(object(), {"capabilities": {"rtc": True}})
        controller = self.controller()
        context, _ = controller.prepare(chunk(), 100., 100.2)
        np.testing.assert_allclose(predict_with_context(policy, None, None).motion_token[0], .1)
        np.testing.assert_allclose(predict_with_context(policy, None, context).motion_token[0], .1)
        context, _ = controller.prepare(chunk(offset=.3), 100., 100.2)
        np.testing.assert_allclose(predict_with_context(policy, None, context).motion_token[0], .4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
