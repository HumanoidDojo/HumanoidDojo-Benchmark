"""GR00T N1.7 server adapter; only this module knows GR00T observation names."""
import numpy as np
from scipy.spatial.transform import Rotation

from g1_policy_api import API_VERSION, ACTION_SPACE, ActionChunk


def to_groot_observation(observation):
    state = observation.state
    body = state["body_q"]
    gravity = Rotation.from_quat(state["base_quat"], scalar_first=True).inv().apply([0, 0, -1])
    groups = dict(left_leg=body[:6], right_leg=body[6:12], waist=body[12:15],
                  left_arm=body[15:22], right_arm=body[22:29], left_hand=state["left_hand_q"],
                  right_hand=state["right_hand_q"], projected_gravity=gravity)
    return {"video": {"ego_view": observation.images["ego_view"][None, None]},
            "state": {key: np.asarray(value, np.float32)[None, None] for key, value in groups.items()},
            "language": {"annotation.human.task_description": [[observation.episode.instruction]]}}


class GrootSonicPolicy:
    def __init__(self, parameters):
        from gr00t.policy.server_client import PolicyClient
        self.parameters = parameters
        self.last_predict_info = {}
        if self.rtc.get("enabled") and not parameters.get("require_model_info"):
            raise ValueError("RTC requires a verified model-info endpoint")
        self.client = PolicyClient(parameters.get("host", "127.0.0.1"),
                                   int(parameters.get("port", 16650)), timeout_ms=15000)

    @property
    def rtc(self):
        return self.parameters.get("rtc", {"enabled": False})

    def reset(self, episode):
        if not self.client.ping():
            raise ConnectionError("GR00T server is not ready")
        model_info = None
        if self.parameters.get("require_model_info", False):
            from g1_policy_checkpoint_identity import verify_model_identity
            try:
                model_info = self.client.call_endpoint("get_model_info", requires_input=False)
            except Exception as error:
                raise RuntimeError("This evaluation requires the GR00T server's get_model_info "
                                   "endpoint; start serve_benchmark_policy.py for the selected "
                                   "checkpoint") from error
            verify_model_identity(model_info, self.parameters)
        self.client.reset()
        return {"api_version": API_VERSION, "action_space": ACTION_SPACE,
                "model": "GR00T N1.7 + SONIC", "checkpoint_declared": self.parameters.get("checkpoint"),
                "checkpoint_verified": model_info is not None, "server_model_info": model_info,
                "endpoint": f"{self.client.host}:{self.client.port}",
                "model_rng_seeded": False, "capabilities": {"rtc": bool(self.rtc.get("enabled"))},
                "rtc": model_info.get("rtc", {"enabled": False}) if model_info else {"enabled": False},
                "note": "Scene seed is fixed; server RNG is not reset by its API"}

    def predict(self, observation):
        actions, info = self.client.get_action(to_groot_observation(observation))
        self.last_predict_info = {**info, "rtc": {"enabled": bool(self.rtc.get("enabled")),
                                                  "applied": False, "reason": "no_previous_chunk"}}
        return ActionChunk(**{key: np.asarray(actions[key])[0] for key in
                              ("motion_token", "left_hand_joints", "right_hand_joints")})

    def predict_rtc(self, observation, context):
        if not self.rtc.get("enabled"):
            raise RuntimeError("RTC was not enabled in the selected policy configuration")
        previous = context.previous_actions.validated()
        wire_context = {"previous_actions": {key: getattr(previous, key) for key in
                                            ("motion_token", "left_hand_joints", "right_hand_joints")},
                        **{key: getattr(context, key) for key in
                           ("delay_steps", "request_monotonic_s", "prediction_latency_s",
                            "previous_chunk_offset_steps", "execution_horizon", "prefix_attention_schedule")}}
        actions, info = self.client.call_endpoint("get_action_rtc", {
            "observation": to_groot_observation(observation), "context": wire_context})
        if info.get("rtc", {}).get("applied") is not True:
            raise RuntimeError("GR00T RTC endpoint did not confirm native conditional sampling")
        self.last_predict_info = info
        return ActionChunk(**{key: np.asarray(actions[key])[0] for key in
                              ("motion_token", "left_hand_joints", "right_hand_joints")})

    def close(self):
        self.client.close()


def create(parameters):
    return GrootSonicPolicy(parameters)
