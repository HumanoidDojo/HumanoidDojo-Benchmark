"""Audited efficiency references from saved demonstrations' sealed scoring traces.

The native training clip may begin after the scoring episode.  This explicit
policy uses the complete scoring trace stored alongside that saved clip; it
never relabels the collector's stricter clip-bound reference as eligible.
Only CPU/numpy/Parquet metadata are used, without simulator or model imports.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import uuid

from g1_motion_quality import ENGINE_SHA256, MotionQualityAccumulator, _config, _digest

SCHEMA_VERSION = "g1-dataset-trajectory-reference-v1"
POLICY = "dataset_trajectories"
SCOPE = "full_scoring_episode_linked_to_saved_demo"
BUILDER_VERSION = 1


class _NoEvents:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class EfficiencyAccumulator(MotionQualityAccumulator):
    """Reuse native context/sample/motion integration, omitting unrelated work.

    SPARC, balance, contacts and recoverable-event bookkeeping do not feed
    ``p.path_channels`` or ``p.duration``.  Their omission is checked against
    full replay by check_g1_dataset_reference.py.  All actual path/time logic,
    phase resets, legal-hold and teleop startup exclusions remain inherited.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recoverable = _NoEvents()

    def _prepare_contacts(self, *args, **kwargs):
        return {}

    def _balance(self, *args, **kwargs):
        pass

    def _object_relation(self, *args, **kwargs):
        pass

    def _contact(self, *args, **kwargs):
        pass

    def _event(self, *args, **kwargs):
        pass

    def _segment(self, *args, **kwargs):
        return None

    def efficiency_snapshot(self):
        return {pid: dict(start_sim_time=p.start, end_sim_time=p.end,
                         complete=p.complete, path_m=p.path, duration_s=p.duration,
                         attempts=p.context.get("attempt", 0))
                for pid, p in self.phases.items()}


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                        allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path):
    return json.loads(Path(path).read_text(), parse_constant=_reject_constant)


def _reject_constant(value):
    raise ValueError("Non-finite JSON number: " + value)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inside(root, path):
    path = Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Dataset artifact escapes source directory: " + str(path))
    return path


def _stat(path):
    s = path.stat()
    return dict(size=s.st_size, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns,
                device=s.st_dev, inode=s.st_ino)


def _success(outcome):
    return (all(outcome.get(key) is True for key in
                ("success", "execution_valid", "terminal", "constraints_ok"))
            and not outcome.get("terminated")
            and outcome.get("status") not in
            ("failed", "invalid", "record_review", "no_execution"))


def replay_efficiency(trace_path, config, *, expected_epoch=None):
    """Stream a sealed trace through current native path/time integration.

    Memory is bounded by one JSON record and the accumulator's motion buffers.
    The digest is computed over the exact bytes in the same pass as replay.
    """
    digest = hashlib.sha256()
    header = final = accumulator = None
    epochs = set()
    records = 0
    with Path(trace_path).open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            record = json.loads(raw, parse_constant=_reject_constant)
            records += 1
            if final is not None:
                raise ValueError("Quality trace contains records after final seal")
            kind = record.get("type")
            if header is None:
                if kind != "header":
                    raise ValueError("Quality trace is missing its first header")
                header = record
                if header.get("mode") != "teleop":
                    raise ValueError("Reference trace is not a teleoperation demonstration")
                accumulator = EfficiencyAccumulator(header["task_id"], mode="teleop",
                    config=config, initial_state=header.get("initial_state"))
            elif kind == "sample":
                sample = record["value"]
                if sample.get("task_id") != header["task_id"]:
                    raise ValueError("Trace sample task does not match header")
                epochs.add(sample.get("epoch"))
                accumulator.add_sample(sample, copy_context=False)
            elif kind == "context":
                accumulator.set_phase_context(record["value"], copy_context=False)
            elif kind == "final":
                final = record["value"]
            else:
                raise ValueError("Unknown quality trace record: " + str(kind))
    if header is None or final is None or accumulator.sample_count < 2:
        raise ValueError("Quality trace is incomplete or has no sampled trajectory")
    if len(epochs) != 1 or expected_epoch is not None and epochs != {expected_epoch}:
        raise ValueError("Reference trace crosses epochs or differs from saved binding")
    if accumulator.gap_count or accumulator.duplicates:
        raise ValueError("Complete scoring trace has sampling gaps or duplicate timestamps")
    if not _success(final.get("outcome", final)):
        raise ValueError("Sealed trace outcome is not a valid successful demonstration")
    return dict(task_id=header["task_id"], epoch=next(iter(epochs)),
        trace_sha256=digest.hexdigest(), records=records,
        source_engine_sha256=header.get("source_sha256", {}).get("g1_motion_quality.py"),
        source_config_sha256=header.get("config", {}).get("config_sha256"),
        phases=accumulator.efficiency_snapshot(),
        coverage=dict(sample_count=accumulator.sample_count,
                      sample_gaps=accumulator.gap_count,
                      duplicate_sample_times=accumulator.duplicates,
                      first_sim_time=accumulator.first_time,
                      last_sim_time=accumulator.last_time))


def _episode(root, folder, metadata, info, config):
    import pyarrow.parquet as pq

    index = int(folder.name)
    binding_path = folder / "binding.json"
    result_path = folder / "result.json"
    trace_path = folder / "trace.jsonl"
    binding, result = _read_json(binding_path), _read_json(result_path)
    if binding.get("discarded") or not binding.get("source", {}).get("sealed"):
        raise ValueError("Saved episode was discarded or has unsealed producer evidence")
    if binding.get("episode_index") != index or binding.get("cross_epoch"):
        raise ValueError("Saved binding episode/epoch association is invalid")
    if result.get("mode") != "teleop" or not _success(result.get("outcome", {})):
        raise ValueError("Recorded result is not a valid successful teleop episode")
    source_trace = result.get("trace", {})
    if source_trace.get("complete") is not True or source_trace.get("error"):
        raise ValueError("Recorded trace writer did not seal complete evidence")
    parquet = _inside(root, root / info["data_path"].format(
        episode_chunk=index // int(info.get("chunks_size", 1000)), episode_index=index))
    rows = pq.read_metadata(parquet).num_rows
    expected_rows = (metadata.get("length"), binding.get("frame_count"),
                     binding.get("native_frame_count"), binding.get("parquet_rows"))
    if rows < 2 or any(value is None or int(value) != rows for value in expected_rows):
        raise ValueError("Parquet row count differs from saved episode/binding metadata")
    if binding.get("result_sha256") != _sha(result_path):
        raise ValueError("Bound result hash differs from saved result bytes")
    replay = replay_efficiency(trace_path, config, expected_epoch=binding.get("epoch"))
    if replay["task_id"] != result.get("task_id"):
        raise ValueError("Result and trace task identities differ")
    if not (replay["trace_sha256"] == binding.get("trace_sha256") == source_trace.get("sha256")):
        raise ValueError("Trace hash differs from saved binding/result")
    if source_trace.get("records_written") != replay["records"]:
        raise ValueError("Trace record count differs from sealed writer record count")
    replay.update(episode_index=index, parquet_rows=rows,
        artifact_paths=dict(binding=str(binding_path.relative_to(root)),
            result=str(result_path.relative_to(root)), trace=str(trace_path.relative_to(root)),
            parquet=str(parquet.relative_to(root))),
        source_hashes=dict(binding=_sha(binding_path), result=_sha(result_path),
            trace=replay["trace_sha256"], parquet=_sha(parquet)),
        saved_clip=dict(start_sim_time=binding.get("clip_start"),
            end_sim_time=binding.get("clip_end"),
            collection_complete=binding.get("collection_complete"),
            maximum_frame_gap_s=binding.get("max_frame_gap_s"),
            original_clip_reference_eligible=binding.get("reference_eligible")),
        measurement_engine_sha256=ENGINE_SHA256,
        measurement_config_sha256=config["config_sha256"])
    return replay


def build_dataset_reference_bank(dataset_path, config, cache_dir=None, progress=None):
    """Build or load median same-task/phase references from the chosen dataset.

    Invalid episodes are excluded with reasons in each returned reference's
    ``audit``.  Original collection eligibility flags and all source artifacts
    remain untouched.  The cache signature includes engine/config/builder and
    file identity, size, nanosecond modification/change times for all inputs.
    """
    root = Path(dataset_path).expanduser().resolve()
    info_path, episodes_path = root / "meta/info.json", root / "meta/episodes.jsonl"
    info = _read_json(info_path)
    episodes = {}
    for line in episodes_path.read_text().splitlines():
        value = json.loads(line, parse_constant=_reject_constant)
        index = int(value["episode_index"])
        if index in episodes:
            raise ValueError("Duplicate episode index in dataset metadata")
        episodes[index] = value
    if len(episodes) != int(info["total_episodes"]):
        raise ValueError("Dataset episode count differs from metadata")
    config = _config(config)
    artifacts = [info_path, episodes_path]
    folders = []
    unavailable = []
    for index in sorted(episodes):
        folder = _inside(root, root / f"meta/motion_quality/episodes/{index:06d}")
        paths = [folder / name for name in ("binding.json", "result.json", "trace.jsonl")]
        paths.append(_inside(root, root / info["data_path"].format(
            episode_chunk=index // int(info.get("chunks_size", 1000)), episode_index=index)))
        if all(path.is_file() for path in paths):
            folders.append(folder)
            artifacts.extend(paths)
        else:
            unavailable.append(dict(episode_index=index, reason="Missing bound trace/result/Parquet artifact"))
    fingerprint = dict(builder_version=BUILDER_VERSION,
        builder_sha256=_sha(Path(__file__)), source_dataset=str(root),
        engine_sha256=ENGINE_SHA256, config_sha256=config["config_sha256"],
        files={str(path.relative_to(root)): _stat(path) for path in artifacts},
        unavailable=unavailable)
    key = _digest(fingerprint)
    cache_root = (Path(cache_dir).expanduser().resolve() if cache_dir is not None
                  else Path(__file__).resolve().parent / "policy-reference-banks")
    if cache_root.is_relative_to(root):
        raise ValueError("Reference cache must be outside the original dataset")
    cache_path = cache_root / f"{root.name}_{key}.json"
    if cache_path.is_file():
        payload = _read_json(cache_path)
        bank = payload["references"]
        if payload.get("fingerprint_sha256") != key:
            raise ValueError("Reference cache fingerprint mismatch")
        for ref in bank:
            value = deepcopy(ref)
            expected = value.pop("reference_sha256", None)
            if not expected or _digest(value) != expected:
                raise ValueError("Reference cache content hash mismatch")
        if progress:
            progress(f"已读取示范轨迹参考缓存：{sum(r['reference_count'] for r in bank)} 条，{cache_path}")
        return bank
    start = time.monotonic()
    accepted, rejected = [], list(unavailable)
    for number, folder in enumerate(folders, 1):
        if progress:
            progress(f"构建示范轨迹参考 {number}/{len(folders)}：episode_{int(folder.name):06d}")
        try:
            accepted.append(_episode(root, folder, episodes[int(folder.name)], info, config))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            rejected.append(dict(episode_index=int(folder.name), reason=f"{type(exc).__name__}: {exc}"))
    tasks = defaultdict(list)
    for record in accepted:
        tasks[record["task_id"]].append(record)
    bank = []
    for task_id, records in sorted(tasks.items()):
        values = defaultdict(list)
        excluded_phases = []
        for record in records:
            for pid, stats in record["phases"].items():
                na = config.get("na_by_task_phase", {}).get(task_id, {}).get(pid, [])
                if "pathEconomy" in na and "timeEfficiency" in na:
                    excluded_phases.append(dict(episode_index=record["episode_index"],
                        phase_id=pid, reason="fixed phase applicability excludes both efficiency metrics"))
                    continue
                valid = (stats.get("complete") is True
                    and stats.get("start_sim_time") is not None and stats.get("end_sim_time") is not None
                    and all(isinstance(stats.get(k), (int, float)) and math.isfinite(stats[k])
                            for k in ("path_m", "duration_s"))
                    and stats["path_m"] >= config["reference"]["minimum_path_m"]
                    and stats["duration_s"] >= config["reference"]["minimum_duration_s"])
                if valid:
                    values[pid].append((record["episode_index"], stats))
                else:
                    excluded_phases.append(dict(episode_index=record["episode_index"],
                        phase_id=pid, reason="phase incomplete or insufficient path/duration"))
        phases = {pid: dict(path_m=statistics.median(s["path_m"] for _, s in items),
                           duration_s=statistics.median(s["duration_s"] for _, s in items),
                           complete=True, reference_count=len(items),
                           episode_indices=[index for index, _ in items])
                  for pid, items in sorted(values.items())}
        if not phases:
            continue
        ref = dict(schema_version=SCHEMA_VERSION, policy=POLICY, scope=SCOPE,
            eligible=True, task_id=task_id, source_dataset=str(root),
            engine_sha256=ENGINE_SHA256, config_sha256=config["config_sha256"],
            aggregation="median", reference_count=len(records),
            episode_indices=[r["episode_index"] for r in records], phases=phases,
            audit=dict(builder_version=BUILDER_VERSION, builder_sha256=fingerprint["builder_sha256"],
                fingerprint_sha256=key, input_fingerprint=fingerprint,
                dataset_metadata_sha256=dict(info=_sha(info_path), episodes=_sha(episodes_path)),
                source_episode_count=len(episodes), accepted_episode_count=len(records),
                excluded_episodes=rejected, excluded_phases=excluded_phases,
                episodes=records,
                measurement="Current native path/time integration replayed over the full sealed scoring episode; legal holds and teleop startup exclusion retained",
                comparison="Same-task phase medians over the selected dataset; independent of pose matching",
                clip_policy="Training clip bounds do not truncate the linked complete scoring trace; original clip eligibility remains unchanged"))
        ref["reference_sha256"] = _digest(ref)
        bank.append(ref)
    payload = dict(schema_version="g1-dataset-reference-cache-v1", fingerprint_sha256=key,
        build_elapsed_s=time.monotonic() - start, references=bank, excluded_episodes=rejected)
    _atomic_json(cache_path, payload)
    if progress:
        progress(f"示范轨迹参考完成：{len(accepted)}/{len(episodes)} 条，缓存 {cache_path}")
    return bank
