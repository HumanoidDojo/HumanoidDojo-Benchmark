#!/usr/bin/env python3
"""Compile all G1 variants and exercise G1 in a rendered RoboCasa kitchen."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="G1FloatingBody",
                        choices=("G1FloatingBody", "G1FixedLowerBody", "G1ArmsOnly"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "g1-smoke-test")
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/robocasa-numba")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"status": "failed", "robot": args.robot, "variants": {}, "phases": {}}
    env = None
    started = time.monotonic()
    try:
        import numpy as np
        from PIL import Image
        from robosuite.robots import ROBOT_CLASS_MAPPING
        from robosuite.controllers import load_composite_controller_config
        from robocasa.utils.env_utils import create_env

        for name in ("G1", "G1FixedLowerBody", "G1FloatingBody", "G1ArmsOnly"):
            robot = ROBOT_CLASS_MAPPING[name](
                robot_type=name,
                composite_controller_config=load_composite_controller_config(robot=name),
            )
            robot.load_model()
            model = robot.robot_model.get_model()
            report["variants"][name] = {
                "nq": model.nq, "nv": model.nv, "nu": model.nu,
                "arm_joints": len(robot.robot_model.arm_joints),
                "grippers": {arm: type(grip).__name__ for arm, grip in robot.gripper.items()},
            }
            print(f"Compiled {name}: nq={model.nq}, nu={model.nu}", flush=True)

        cameras = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
        env = create_env(
            env_name="PickPlaceCounterToCabinet", robots=args.robot,
            layout_ids=1, style_ids=1, seed=0,
            camera_names=cameras, camera_widths=128, camera_heights=128,
            initialization_noise=None,
        )
        obs = env.reset()
        robot = env.robots[0]
        splits = robot.composite_controller._action_split_indexes
        report["action_dim"] = int(env.action_dim)
        report["action_splits"] = dict(splits)
        report["controller"] = robot.composite_controller_config["type"]
        report["task"] = "PickPlaceCounterToCabinet"
        report["layout"] = int(env.layout_id)
        report["style"] = int(env.style_id)
        phases = [("hold", None), ("right_arm", "right"),
                  ("left_arm", "left"), ("right_hand", "right_gripper"),
                  ("left_hand", "left_gripper")]
        if "base" in splits:
            phases.append(("base", "base"))
        for phase, part in phases:
            action = np.zeros(env.action_dim)
            if part is not None:
                begin, end = splits[part]
                if part.endswith("gripper"):
                    action[begin:end] = 0.5
                else:
                    action[begin] = 0.2
                if part == "base":
                    action[-1] = 1.0  # HYBRID_MOBILE_BASE: enable base motion.
            before = env.sim.data.qpos.copy()
            tracked_qpos = None
            if part is not None:
                joint_ids = robot._ref_joints_indexes_dict[part]
                tracked_qpos = env.sim.model._model.jnt_qposadr[joint_ids]
            for _ in range(20):
                obs, reward, done, info = env.step(action)
                assert np.isfinite(env.sim.data.qpos).all()
                assert np.isfinite(env.sim.data.qvel).all()
                assert np.isfinite(reward)
                assert not done
            difference = env.sim.data.qpos - before
            if tracked_qpos is not None:
                difference = difference[tracked_qpos]
            delta = float(np.linalg.norm(difference))
            report["phases"][phase] = {"steps": 20, "qpos_delta_norm": delta}
            if part is not None:
                assert delta > 1e-5, f"No motion during {phase}"

        report["images"] = {}
        for camera in cameras:
            frame = obs[camera + "_image"]
            assert frame.shape == (128, 128, 3)
            assert np.std(frame) > 1
            path = args.output_dir / (camera + ".png")
            # RoboSuite's default OpenGL observation convention is bottom-up.
            Image.fromarray(frame[::-1]).save(path)
            report["images"][camera] = str(path.resolve())
        warnings = env.sim.data._data.warning.number
        assert not np.any(warnings), f"MuJoCo warnings: {warnings}"
        report["mujoco_warnings"] = warnings.tolist()
        report["steps_completed"] = sum(p["steps"] for p in report["phases"].values())
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if env is not None:
            env.close()
        report["elapsed_seconds"] = time.monotonic() - started
        path = args.output_dir / "report.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"status": report["status"], "report": str(path)}), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
