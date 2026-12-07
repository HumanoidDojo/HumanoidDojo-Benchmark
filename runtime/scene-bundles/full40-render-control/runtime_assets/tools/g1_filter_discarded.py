"""Make a renderable, immutable-source subset of a closed deferred recording.

Only explicit discarded_episode_indices are removed. Capture snapshots and
source manifests stay byte-identical; dataset row indices are derived metadata.
Already rendered datasets need a different publication migration and are refused.
An optional keep_last selects the tail of retained episodes without relabelling
other retained episodes as discarded.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import time


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(root):
    result = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink():
            raise ValueError(f"数据集内有符号链接，拒绝隐式复制外部文件：{path}")
        if path.is_file():
            result[str(path.relative_to(root))] = {"size": path.stat().st_size, "sha256": sha256(path)}
    return result


def data_path(root, info, episode):
    relative = info["data_path"].format(episode_chunk=episode // int(info["chunks_size"]), episode_index=episode)
    result = (Path(root) / relative).resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError("数据路径超出数据集目录")
    return result


def index_stats(start, count, *, constant=False):
    """LeRobot scalar statistics use a one-element array, population std."""
    end = start if constant else start + count - 1
    return {"min": [start], "max": [end], "mean": [(start + end) / 2.0],
            "std": [0.0 if constant else math.sqrt((count * count - 1) / 12.0)], "count": [count]}


def _check_closed(source, meta):
    from g1_deferred_autorender import process_identity
    if meta.get("sealed") is not True:
        raise ValueError("数据集尚未封存，请先结束该目录的采集")
    owner = read_json(source / "meta/scene_recording/source_link.json").get("collector", {})
    if owner.get("pid") is not None:
        current = process_identity(owner["pid"])
        if current is not None and (owner.get("proc_start_ticks") is None or str(current) == str(owner["proc_start_ticks"])):
            raise ValueError("该数据集的采集进程仍在运行，请结束该目录的采集后再清理")


def _inspect(source):
    info = read_json(source / "meta/info.json")
    meta = read_json(source / "meta/deferred_render.json")
    if info.get("codebase_version") != "v2.1" or meta.get("camera_mode") != "deferred":
        raise ValueError("当前清理入口只支持 LeRobot v2.1 deferred 状态数据集")
    if (source / "meta/stats.json").exists():
        raise ValueError("存在额外全局 stats.json，需要重算其聚合统计后才能导出；当前入口不支持该格式")
    _check_closed(source, meta)
    if (info.get("total_videos", 0) or meta.get("rgb_available") or meta.get("rendered_episode_indices")
            or any(f.get("dtype") in ("video", "image") for f in info.get("features", {}).values())
            or any(source.rglob("*.mp4"))):
        raise ValueError("该目录已包含 RGB 发布结果，请使用未渲染的原始状态目录清理")
    for path in (source / "meta/episode_render").glob("episode_*.json"):
        if read_json(path).get("status") == "complete":
            raise ValueError("存在已发布的 RGB 回合，不能仅重排原始状态编号")
    total = info["total_episodes"]
    if type(total) is not int or total <= 0 or int(info["chunks_size"]) <= 0:
        raise ValueError("无效回合数量或分块大小")
    if info.get("splits") != {"train": f"0:{total}"}:
        raise ValueError("当前入口只支持完整 train 分割，拒绝隐式合并其它数据分割")
    discarded = info.get("discarded_episode_indices", [])
    if (not isinstance(discarded, list) or any(type(e) is not int or not 0 <= e < total for e in discarded)
            or len(set(discarded)) != len(discarded)):
        raise ValueError("无效 discarded_episode_indices")
    seals = meta.get("episodes", {})
    if set(seals) != {str(i) for i in range(total)}:
        raise ValueError("回合封存索引不完整")
    for episode in range(total):
        seal = seals[str(episode)]
        if seal.get("episode_index") != episode or seal.get("discarded") is not (episode in discarded):
            raise ValueError(f"回合 {episode} 的封存编号或丢弃标记不一致")
    rows = read_rows(source / "meta/episodes.jsonl")
    stats = read_rows(source / "meta/episodes_stats.jsonl")
    for name, items in (("episodes", rows), ("episodes_stats", stats)):
        if len(items) != total or sorted(row["episode_index"] for row in items) != list(range(total)):
            raise ValueError(f"{name} 回合索引重复或缺失")
    if sum(row["length"] for row in rows) != info["total_frames"]:
        raise ValueError("总帧数与回合元数据不一致")
    kept = [i for i in range(total) if i not in discarded]
    if not kept:
        raise ValueError("所有回合均被丢弃，没有可导出的数据")
    return info, meta, rows, stats, sorted(discarded), kept


def run(source: Path, destination: Path | None = None, dry_run: bool = False, *, keep_last: int | None = None) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from g1_deferred_autorender import render_job_lock
    from g1_deferred_episode import validate_saved_episode
    from g1_scene_recording import load_manifest

    source = Path(source).expanduser().resolve()
    destination = Path(destination).expanduser().resolve() if destination is not None else source.with_name(source.name + "_clean")
    if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("输出目录必须与原目录分离，不能互相包含")
    if destination.exists() and not dry_run:
        raise ValueError(f"输出目录已存在，拒绝覆盖：{destination}")
    if not destination.parent.is_dir():
        raise ValueError("输出父目录不存在")
    with render_job_lock(source), render_job_lock(destination):
        original = inventory(source)
        info, meta, rows, stats, discarded, kept = _inspect(source)
        all_retained = kept[:]
        if keep_last is not None:
            if type(keep_last) is not int or not 1 <= keep_last <= len(kept):
                raise ValueError(f'keep_last 必须介于 1 和保留回合数 {len(kept)} 之间')
            kept = kept[-keep_last:]
        by_episode = {row["episode_index"]: row for row in rows}
        stats_by_episode = {row["episode_index"]: row for row in stats}
        mapping = {old: new for new, old in enumerate(kept)}
        result = {"schema_version": 1, "source": str(source), "destination": str(destination),
                  "dry_run": bool(dry_run), "selection_rule": "remove_explicit_discarded_episode_indices_only",
                  "discarded_episode_indices": discarded, "kept_episode_indices": kept,
                  "episode_mapping": {str(old): new for old, new in mapping.items()},
                  "total_episodes": len(kept), "total_frames": sum(by_episode[i]["length"] for i in kept),
                  "manifest_sha256": meta["manifest_sha256"], "created_unix_s": time.time()}
        if keep_last is not None:
            result.update(selection_rule='remove_explicit_discards_then_keep_last_retained', keep_last=keep_last,
                          unselected_retained_episode_indices=[i for i in all_retained if i not in kept])
        # Raw cleanup can precede migration to the exact captured render environment.
        # Manifest and every snapshot binding are still strictly checked below.
        try:
            load_manifest(source / "meta/scene_recording/source.json", expected_sha256=meta["manifest_sha256"], verify_files=True)
            result["source_files_match"] = True
        except (OSError, ValueError) as exc:
            result["source_files_match"] = False
            result["render_environment_warning"] = str(exc)
        validated = {}
        original_offset = 0
        for episode in range(info["total_episodes"]):
            saved = validate_saved_episode(source, episode, verify_sources=False)
            count = saved["frame_count"]
            indices = pq.read_table(saved["parquet_path"], columns=["index", "episode_index"])
            if (indices["index"].to_pylist() != list(range(original_offset, original_offset + count))
                    or indices["episode_index"].to_pylist() != [episode] * count):
                raise ValueError(f"原始回合 {episode} 的 Parquet 索引不连续")
            original_offset += count
            validated[episode] = saved
        if dry_run:
            if inventory(source) != original:
                raise ValueError("检查期间原数据发生变化，请结束采集/渲染后重试")
            return result
        stage = Path(tempfile.mkdtemp(prefix="." + destination.name + ".tmp-", dir=destination.parent))
        try:
            # Original metadata is evidence, never loaded as active dataset indices.
            shutil.copytree(source / "meta", stage / "provenance/source_meta")
            if (source / "latency_annotations").exists():
                shutil.copytree(source / "latency_annotations", stage / "provenance/source_latency_annotations")
            (stage / "meta/scene_recording").mkdir(parents=True)
            (stage / "scene_state").mkdir()
            for filename in ("source.json", "source_link.json"):
                shutil.copy2(source / "meta/scene_recording" / filename, stage / "meta/scene_recording" / filename)
            shutil.copy2(source / "meta/tasks.jsonl", stage / "meta/tasks.jsonl")
            new_info = copy.deepcopy(info)
            new_info.update(total_episodes=len(kept), total_frames=result["total_frames"], total_videos=0,
                            total_chunks=math.ceil(len(kept) / int(info["chunks_size"])),
                            splits={"train": f"0:{len(kept)}"}, discarded_episode_indices=[])
            write_json(stage / "meta/info.json", new_info)
            new_rows, new_stats, evidence = [], [], []
            offset = 0
            for old, new in mapping.items():
                count = by_episode[old]["length"]
                table = pq.read_table(data_path(source, info, old))
                for key, values in (("episode_index", [new] * count), ("index", range(offset, offset + count))):
                    field = table.schema.field(key)
                    table = table.set_column(table.schema.get_field_index(key), field, pa.array(values, type=field.type))
                target = data_path(stage, new_info, new)
                target.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(table, target)
                sidecar = stage / "scene_state" / f"episode_{new:06d}.jsonl"
                shutil.copy2(validated[old]["sidecar_path"], sidecar)
                row = copy.deepcopy(by_episode[old]); row["episode_index"] = new; new_rows.append(row)
                stat = copy.deepcopy(stats_by_episode[old]); stat["episode_index"] = new
                stat["stats"]["episode_index"] = index_stats(new, count, constant=True)
                stat["stats"]["index"] = index_stats(offset, count)
                new_stats.append(stat)
                evidence.append({"source_episode_index": old, "episode_index": new, "frame_count": count,
                                 "source_parquet_sha256": validated[old]["parquet_sha256"],
                                 "parquet_sha256": sha256(target), "sidecar_sha256": sha256(sidecar),
                                 "ordered_state_hashes_sha256": validated[old]["ordered_state_hashes_sha256"]})
                offset += count
            write_rows(stage / "meta/episodes.jsonl", new_rows)
            write_rows(stage / "meta/episodes_stats.jsonl", new_stats)
            new_meta = copy.deepcopy(meta)
            new_meta["episodes"] = {}
            for old, new in mapping.items():
                seal = copy.deepcopy(meta["episodes"][str(old)])
                seal["episode_index"] = new
                new_meta["episodes"][str(new)] = seal
            new_meta["sampling_gaps"] = {str(mapping[int(old)]): value for old, value in meta.get("sampling_gaps", {}).items() if int(old) in mapping}
            new_meta["quality_complete"] = all(s.get("quality_complete") is True for s in new_meta["episodes"].values())
            new_meta.update(status="pending", rgb_status="pending", rgb_available=False,
                            rendered_episode_indices=[], pending_episode_indices=list(range(len(kept))))
            new_meta["subset_provenance_path"] = "meta/subset_provenance.json"
            write_json(stage / "meta/deferred_render.json", new_meta)
            from g1_dataset_subset_metadata import copy_subset_metadata
            result["metadata_audit"] = copy_subset_metadata(source, stage, mapping)
            result["episodes"] = evidence
            result["source_inventory"] = original
            result["capture_evidence_note"] = ("Scene snapshots, source manifest and reference trajectories retain original capture identities. "
                                                "Only dataset row indices and their derived bindings were remapped. "
                                                "Original metadata is archived in provenance/source_meta; not training episodes.")
            write_json(stage / "meta/subset_provenance.json", result)
            for old, new in mapping.items():
                saved = validate_saved_episode(stage, new, verify_sources=False)
                if (saved["sidecar_sha256"] != validated[old]["sidecar_sha256"]
                        or saved["ordered_state_hashes_sha256"] != validated[old]["ordered_state_hashes_sha256"]):
                    raise ValueError(f"回合 {old} 的场景状态证据发生变化")
            _check_closed(source, read_json(source / "meta/deferred_render.json"))
            if inventory(source) != original:
                raise ValueError("清理期间原数据发生变化，未发布副本")
            if destination.exists():
                raise ValueError("输出目录被其他程序创建，拒绝覆盖")
            stage.rename(destination)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return result


def main():
    parser = argparse.ArgumentParser(description="移除明确标记丢弃的 deferred 回合，生成可继续离线渲染的独立副本；原目录不变。")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output-dir", type=Path, help="默认：原目录名后加 _clean；必须不存在")
    parser.add_argument("--dry-run", action="store_true", help="校验并列出丢弃清单，不生成副本")
    parser.add_argument("--keep-last", type=int, help="仅选取未丢弃回合中的最后 N 条（按原编号顺序）")
    args = parser.parse_args()
    try:
        report = run(args.dataset, args.output_dir, args.dry_run, keep_last=args.keep_last)
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"清理未完成：{exc}\n")
    print(f"{'检查完成' if args.dry_run else '清理完成'}：丢弃 {len(report['discarded_episode_indices'])} 条，保留 {report['total_episodes']} 条 / {report['total_frames']} 帧")
    print("原回合丢弃编号：" + ", ".join(map(str, report["discarded_episode_indices"])))
    if not args.dry_run:
        print("输出目录：" + report["destination"])
        print("原目录未修改；原编号对应关系：meta/subset_provenance.json")
    if not report["source_files_match"]:
        print("渲染环境仍需匹配采集源码/资产：" + report["render_environment_warning"])


if __name__ == "__main__":
    main()
