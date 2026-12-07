"""Contract and scoring classification checks; no simulation or robot control."""
import copy
import unittest

import numpy as np

from g1_policy_api import ActionChunk, Episode, load_policy, observation_from_state
from policy_adapters.groot_sonic import to_groot_observation
from g1_humanoidbench_eval import _scored_outcome, summarize


class AlternativePolicy:
    """Synthetic plugin only: not a trained or standing policy."""
    def reset(self, episode):
        self.episode = episode
        return {"model": "synthetic contract fixture"}

    def predict(self, observation):
        return ActionChunk(np.zeros((20, 64)), np.zeros((20, 7)), np.zeros((20, 7)))

    def close(self):
        pass


def create_fixture(parameters):
    return AlternativePolicy()


class PolicyContractTests(unittest.TestCase):
    def setUp(self):
        self.episode = Episode("test", "reference_apartment", "H01", "lift the box", 17)
        self.rgb = np.full((12, 16, 3), [10, 20, 30], dtype=np.uint8)
        self.state = {"body_q": np.arange(29), "left_hand_q": np.arange(7) + 100,
                      "right_hand_q": np.arange(7) + 200, "base_quat": [1, 0, 0, 0]}

    def observation(self):
        return observation_from_state(self.rgb, self.state, self.episode, 100, 5)

    def test_groot_joint_mapping_and_rgb(self):
        result = to_groot_observation(self.observation())
        np.testing.assert_array_equal(result["video"]["ego_view"][0, 0], self.rgb)
        np.testing.assert_array_equal(result["state"]["left_arm"][0, 0], np.arange(15, 22))
        np.testing.assert_array_equal(result["state"]["right_arm"][0, 0], np.arange(22, 29))
        np.testing.assert_array_equal(result["state"]["left_hand"][0, 0], np.arange(7) + 100)
        np.testing.assert_array_equal(result["state"]["projected_gravity"][0, 0], [0, 0, -1])
        self.assertEqual(result["language"]["annotation.human.task_description"], [["lift the box"]])

    def test_quaternion_wxyz_convention(self):
        self.state["base_quat"] = [np.sqrt(.5), 0, np.sqrt(.5), 0]
        gravity = to_groot_observation(self.observation())["state"]["projected_gravity"][0, 0]
        np.testing.assert_allclose(gravity, [1, 0, 0], atol=1e-6)

    def test_invalid_observation_rejected(self):
        for key, value in [("body_q", [0] * 28), ("base_quat", [0] * 4),
                           ("right_hand_q", [float("nan")] * 7)]:
            state = dict(self.state, **{key: value})
            with self.assertRaises(ValueError):
                observation_from_state(self.rgb, state, self.episode, 100, 5)

    def test_different_model_factory_and_chunk_length(self):
        policy = load_policy({"factory": "check_g1_policy_api:create_fixture"})
        policy.reset(self.episode)
        chunk = policy.predict(self.observation()).validated()
        self.assertEqual(chunk.motion_token.shape, (20, 64))
        policy.close()

    def test_incompatible_actions_rejected(self):
        args = dict(motion_token=np.zeros((40, 64)), left_hand_joints=np.zeros((40, 7)),
                    right_hand_joints=np.zeros((40, 7)))
        for patch in [dict(action_space="joint_targets"), dict(frequency_hz=25),
                      dict(motion_token=np.zeros((40, 29))), dict(left_hand_joints=np.zeros((39, 7))),
                      dict(motion_token=np.full((40, 64), np.inf)),
                      dict(motion_token=np.full((40, 64), 1.26))]:
            with self.assertRaises(ValueError):
                ActionChunk(**dict(args, **patch)).validated()


class ScoreClassificationTests(unittest.TestCase):
    def test_success_does_not_require_fabricating_missing_score(self):
        score = dict(valid=True, status="success_pending_quality", terminal=True, constraints_ok=True,
                     phases=[{"complete": True}], official_score=None)
        self.assertEqual(_scored_outcome(score), ("PASS", True))
        self.assertIsNone(score["official_score"])
        score["phases"] = []
        self.assertEqual(_scored_outcome(score), ("FAIL", False))

    def test_physical_failure_and_system_error_differ(self):
        self.assertEqual(_scored_outcome({"valid": True, "status": "failed"}), ("FAIL", False))
        self.assertEqual(_scored_outcome({"valid": False, "status": "invalid"}), ("INVALID", None))

    def test_all_attempts_retained_and_missing_scores_stay_missing(self):
        rows = [dict(status="PASS", task_success=True, task_id="H01", sim_seconds=10,
                     scoring={"official_score": 80, "difficulty": "低",
                              "motion_quality": {"metric_details": {"smoothness": {"value": 90}}},
                              "phases": [{"id": "H01-01", "complete": True}]},
                     policy_diagnostics={"client": {"latency_seconds": [.05, .1]}}),
                dict(status="FAIL", task_success=False, task_id="H01", sim_seconds=60,
                     scoring={"official_score": 0, "difficulty": "低"}),
                dict(status="ERROR", task_success=None, task_id="H01", scoring={"official_score": None})]
        summary = summarize(rows, initialize_only=False, planned_attempts=4)
        self.assertEqual(summary["attempts"], 3)
        self.assertEqual(summary["success_rate"], .5)
        self.assertEqual(summary["success_rate_all_attempts"], 1/3)
        self.assertEqual(summary["invalid_rate"], 1/3)
        self.assertEqual(summary["mean_official_score_all_valid"], 40)
        self.assertEqual(summary["phase_completion"]["H01-01"]["completed"], 1)
        self.assertEqual(summary["available_quality_metrics"]["smoothness"]["mean"], 90)
        self.assertAlmostEqual(summary["policy_latency_ms"]["mean"], 75)
        self.assertIsNone(summary["benchmark_40_task_score"])
        self.assertFalse(summary['run_complete'])
        missing = copy.deepcopy(rows)
        missing[0]["scoring"]["official_score"] = None
        summary = summarize(missing, initialize_only=False)
        self.assertIsNone(summary["mean_official_score_all_valid"])
        self.assertEqual(summary["score_pending_count"], 1)

    def test_incomplete_planned_run_has_no_current_benchmark_score(self):
        from g1_task_scoring import load_rubric
        rows = [dict(status="PASS", task_success=True, task_id=task['id'], sim_seconds=1,
                     scoring={"official_score": 80, "difficulty": task['difficulty']})
                for task in load_rubric()['tasks']]
        count = len(rows)
        self.assertIsNone(summarize(rows, initialize_only=False, planned_attempts=2*count)['benchmark_task_score'])
        complete = summarize(rows, initialize_only=False, planned_attempts=count)
        self.assertEqual(complete['benchmark_task_count'], count)
        self.assertEqual(complete['benchmark_task_score'], 80)
        self.assertEqual(complete['difficulty']['困难']['valid_attempts'], 1)
        self.assertEqual(complete['difficulty']['困难']['success_rate'], 1.)
        self.assertIsNone(complete['benchmark_40_task_score'])


if __name__ == "__main__":
    unittest.main(verbosity=2)
