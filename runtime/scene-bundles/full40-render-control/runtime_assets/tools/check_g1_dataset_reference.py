"""CPU-only checks for explicit dataset trajectory reference policy."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from g1_dataset_reference import (EfficiencyAccumulator, build_dataset_reference_bank,
                                 replay_efficiency)
from g1_motion_quality import MotionQualityAccumulator, load_config, replay_quality_trace


SUCCESS = dict(success=True, execution_valid=True, terminal=True,
               constraints_ok=True, terminated=False, status="success")


def sample(time, *, x=0., active=True, complete=False, hold=False, attempt=0,
           startup=False):
    return dict(sim_time=time, task_id="H01", epoch="test-epoch", robot={},
        objects={}, contacts={}, unavailable=[],
        quality_exclusion=dict(active=startup), phases=[dict(
            phase_id="H01-01", active=active, monitor=True, complete=complete,
            attempt=attempt, legal_hold=hold, available=True,
            effective_progress=x > 0,
            task_points={"left": {"position": [x, 0, 0]},
                         "right": {"position": [0, 2 * x, 0]}})])


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, allow_nan=False))


def make_dataset(root, *, bad_hash=False, invalid=False, gap=False):
    config = load_config()
    folder = root / "meta/motion_quality/episodes/000000"
    folder.mkdir(parents=True)
    records = [dict(type="header", task_id="H01", mode="teleop", config=config,
                    source_sha256={"g1_motion_quality.py": "historical-engine"})]
    times = [0., .01, .02, .03, .04]
    if gap:
        times[-1] = .2
    # A longer active clock passes native reference minimum_duration_s.
    config["reference"]["minimum_duration_s"] = .01
    for index, time in enumerate(times):
        records.append(dict(type="sample", value=sample(time, x=index * .02,
            complete=index == len(times) - 1)))
    outcome = dict(SUCCESS, execution_valid=not invalid)
    records.append(dict(type="final", value={"outcome": outcome}))
    trace = folder / "trace.jsonl"
    trace.write_text("".join(json.dumps(r) + "\n" for r in records))
    trace_hash = hashlib.sha256(trace.read_bytes()).hexdigest()
    result = dict(task_id="H01", mode="teleop", outcome=outcome,
        trace=dict(complete=True, sha256=trace_hash, records_written=len(records)))
    write_json(folder / "result.json", result)
    binding = dict(episode_index=0, epoch="test-epoch", discarded=False,
        source={"sealed": True}, frame_count=5, native_frame_count=5, parquet_rows=5,
        trace_sha256="broken" if bad_hash else trace_hash,
        result_sha256=hashlib.sha256((folder / "result.json").read_bytes()).hexdigest(),
        clip_start=.02, clip_end=.04, reference_eligible=False, collection_complete=False)
    write_json(folder / "binding.json", binding)
    # These flags deliberately remain false; the selected policy has a different scope.
    write_json(folder / "reference.json", {"eligible": False})
    write_json(root / "meta/info.json", dict(total_episodes=1, chunks_size=1000,
        data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"))
    (root / "meta/episodes.jsonl").write_text(json.dumps(dict(episode_index=0, length=5)) + "\n")
    parquet = root / "data/chunk-000/episode_000000.parquet"
    parquet.parent.mkdir(parents=True)
    pq.write_table(pa.table({"frame_index": list(range(5))}), parquet)
    return config, trace


class EfficiencyChecks(unittest.TestCase):
    def test_native_path_time_equivalence_with_boundaries_holds_and_startup(self):
        config = load_config()
        full = MotionQualityAccumulator("H01", config=config, mode="teleop")
        fast = EfficiencyAccumulator("H01", config=config, mode="teleop")
        events = [sample(0, startup=True), sample(.01, x=.1, startup=True),
            sample(.02, x=.2), sample(.03, x=.3), sample(.04, x=.4, hold=True),
            sample(.05, x=.5), sample(.06, x=.6, attempt=1),
            sample(.07, x=.7, attempt=1), sample(.08, x=.8, attempt=1, complete=True)]
        for value in events:
            full.add_sample(deepcopy(value))
            fast.add_sample(deepcopy(value))
        expected = full.close()["phase_quality"]["H01-01"]["phase_stats"]
        self.assertEqual(fast.efficiency_snapshot()["H01-01"], expected)

    def test_separate_completion_context_and_sampling_gap_preserve_native_values(self):
        full = MotionQualityAccumulator("H01", mode="teleop")
        fast = EfficiencyAccumulator("H01", mode="teleop")
        for value in [sample(0), sample(.01, x=.1), sample(.2, x=.5), sample(.21, x=.6)]:
            full.add_sample(deepcopy(value))
            fast.add_sample(deepcopy(value))
        context = sample(.21, complete=True)
        full.set_phase_context(context)
        fast.set_phase_context(context)
        expected = full.close()["phase_quality"]["H01-01"]["phase_stats"]
        self.assertEqual(fast.efficiency_snapshot()["H01-01"], expected)
        self.assertEqual(fast.gap_count, 1)

    def test_saved_clip_ineligibility_does_not_discard_complete_scoring_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            config, trace = make_dataset(root)
            reference = root / "meta/motion_quality/episodes/000000/reference.json"
            before = reference.read_bytes()
            bank = build_dataset_reference_bank(root, config, cache_dir=Path(directory) / "cache")
            self.assertEqual(len(bank), 1)
            self.assertEqual(bank[0]["reference_count"], 1)
            self.assertEqual(bank[0]["scope"], "full_scoring_episode_linked_to_saved_demo")
            self.assertGreater(bank[0]["phases"]["H01-01"]["path_m"], 0)
            self.assertEqual(reference.read_bytes(), before)
            self.assertEqual(bank[0]["audit"]["episodes"][0]["source_engine_sha256"], "historical-engine")

    def test_cache_avoids_replay_and_input_change_invalidates_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root, cache = Path(directory) / "dataset", Path(directory) / "cache"
            config, trace = make_dataset(root)
            expected = build_dataset_reference_bank(root, config, cache_dir=cache)
            with patch("g1_dataset_reference._episode", side_effect=AssertionError("must use cache")):
                self.assertEqual(build_dataset_reference_bank(root, config, cache_dir=cache), expected)
            trace.write_text(trace.read_text() + "\n")
            with patch("g1_dataset_reference._episode", side_effect=ValueError("input changed")) as replay:
                self.assertEqual(build_dataset_reference_bank(root, config, cache_dir=cache), [])
                replay.assert_called_once()

    def test_corrupted_hash_unsuccessful_outcome_or_gapped_trace_is_excluded(self):
        for parameters in [dict(bad_hash=True), dict(invalid=True), dict(gap=True)]:
            with self.subTest(**parameters), tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / "dataset"
                config, _ = make_dataset(root, **parameters)
                self.assertEqual(build_dataset_reference_bank(root, config,
                    cache_dir=Path(directory) / "cache"), [])

    def test_parquet_row_mismatch_is_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            config, _ = make_dataset(root)
            pq.write_table(pa.table({"frame_index": [0]}), root / "data/chunk-000/episode_000000.parquet")
            self.assertEqual(build_dataset_reference_bank(root, config,
                cache_dir=Path(directory) / "cache"), [])

    def test_trace_replay_matches_full_native_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            config, trace = make_dataset(Path(directory) / "dataset")
            full = replay_quality_trace(trace, config=config, mode="teleop")
            fast = replay_efficiency(trace, config)
            for pid, actual in fast["phases"].items():
                self.assertEqual(actual, full["phase_quality"][pid]["phase_stats"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
