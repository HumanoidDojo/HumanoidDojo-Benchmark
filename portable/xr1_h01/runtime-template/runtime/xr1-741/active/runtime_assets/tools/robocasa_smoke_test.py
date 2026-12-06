#!/usr/bin/env python3
"""Verify a RoboCasa task with EGL rendering and save reproducible evidence."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", default="robocasa/PickPlaceCounterToCabinet")
    parser.add_argument("--split", choices=("pretrain", "target", "all"), default="pretrain")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--obj-registries", nargs="+", help="Optional object registries for a partial-install preflight")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "smoke_test_report.json"
    report = {
        "status": "failed",
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "task": args.task,
        "split": args.split,
        "seed": args.seed,
        "steps_requested": args.steps,
        "object_registries": args.obj_registries or "environment defaults",
        "steps_completed": 0,
        "camera_resolution": [128, 128],
        "render_backend": {
            name: os.environ.get(name)
            for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "CUDA_VISIBLE_DEVICES")
        },
        "package_versions": {},
    }
    for name in (
        "robocasa", "robosuite", "mujoco", "numpy", "numba", "scipy",
        "gymnasium", "Pillow", "torch", "torchvision", "torchcodec", "lerobot",
    ):
        try:
            report["package_versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["package_versions"][name] = None

    started = time.monotonic()
    env = None
    try:
        import gymnasium as gym
        import numpy as np
        from PIL import Image
        import robocasa  # Registers the gym environments.

        report["robocasa_path"] = robocasa.__file__
        create_started = time.monotonic()
        extra = {"obj_registries": tuple(args.obj_registries)} if args.obj_registries else {}
        env = gym.make(
            args.task,
            split=args.split,
            seed=args.seed,
            camera_widths=128,
            camera_heights=128,
            **extra,
        )
        report["construction_seconds"] = time.monotonic() - create_started
        # The wrapper also resets in __init__, but the public Gymnasium API
        # requires reset before step and does not expose that initial observation.
        reset_started = time.monotonic()
        obs, info = env.reset(seed=args.seed)
        report["reset_seconds"] = time.monotonic() - reset_started
        report["action_shapes"] = {
            key: list(space.shape) for key, space in env.action_space.spaces.items()
        }
        action = {
            key: np.zeros(space.shape, dtype=space.dtype)
            for key, space in env.action_space.spaces.items()
        }
        assert env.action_space.contains(action), "Zero action is outside action space"
        rewards = []
        step_started = time.monotonic()
        for step in range(args.steps):
            obs, reward, terminated, truncated, info = env.step(action)
            assert np.isfinite(reward), f"Nonfinite reward at step {step + 1}"
            rewards.append(float(reward))
            report["steps_completed"] = step + 1
            if terminated or truncated:
                raise RuntimeError(f"Unexpected episode end at step {step + 1}")
        report["step_seconds"] = time.monotonic() - step_started
        report["rewards"] = rewards
        report["success"] = bool(info.get("success", False))
        report["task_description"] = obs.get("annotation.human.task_description", "")
        report["images"] = {}
        for key, value in obs.items():
            if not key.startswith("video.") or key.endswith("_depth"):
                continue
            frame = np.asarray(value)
            assert frame.shape == (128, 128, 3), f"Unexpected {key} shape: {frame.shape}"
            assert frame.dtype == np.uint8, f"Unexpected {key} dtype: {frame.dtype}"
            stats = {
                "shape": list(frame.shape),
                "dtype": str(frame.dtype),
                "min": int(frame.min()),
                "max": int(frame.max()),
                "mean": float(frame.mean()),
                "std": float(frame.std()),
                "nonzero_fraction": float(np.count_nonzero(frame) / frame.size),
                "unique_colors": int(np.unique(frame.reshape(-1, 3), axis=0).shape[0]),
            }
            filename = key.replace(".", "_") + ".png"
            image_path = output_dir / filename
            Image.fromarray(frame).save(image_path)
            stats["path"] = str(image_path)
            report["images"][key] = stats
            assert stats["std"] > 1.0 and stats["unique_colors"] > 16, (
                f"Possible blank or invalid render for {key}: {stats}"
            )
        assert report["images"], "No RGB camera observations received"
        for key, value in obs.items():
            if key.startswith("state."):
                assert np.isfinite(value).all(), f"Nonfinite state observation: {key}"
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if env is not None:
            try:
                env.close()
                report["environment_closed"] = True
            except Exception as exc:
                report["status"] = "failed"
                report["close_error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
        report["elapsed_seconds"] = time.monotonic() - started
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({"status": report["status"], "report": str(report_path)}), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
