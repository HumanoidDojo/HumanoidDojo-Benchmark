"""Keyboard control and reproducible validation of the G1 AMO simulation."""

import argparse
import json
import os
from pathlib import Path
import threading
import time

import numpy as np


class KeyboardCommands:
    """Viewer callbacks queue commands; only the physics thread applies them."""

    def __init__(self):
        self.lock = threading.Lock()
        self.values = np.array([0., 0., 0., 0.75, 0., 0., 0.])
        self.reset_requested = False
        self.quit_requested = False
        self.wall_toggle = False

    def on_key(self, key):
        with self.lock:
            directions = {
                ord("W"): (0, 0.25), ord("S"): (0, -0.2),
                ord("A"): (1, 0.18), ord("D"): (1, -0.18),
                ord("Q"): (2, 0.3), ord("E"): (2, -0.3),
            }
            if key in directions:
                self.values[:3] = 0
                axis, value = directions[key]
                self.values[axis] = value
            elif key == ord(" "):
                self.values[:3] = 0
            elif key in (ord("X"), ord("Z")):
                self.values[:3] = 0
                self.values[3] = 0.55 if key == ord("X") else 0.75
            elif key == ord("R"):
                self.reset_requested = True
                self.values[:] = [0, 0, 0, 0.75, 0, 0, 0]
            elif key == ord("H"):
                self.wall_toggle = True
            elif key == 256:  # GLFW_KEY_ESCAPE
                self.quit_requested = True
            else:
                return
            print(f"速度 vx={self.values[0]:+.2f} vy={self.values[1]:+.2f} m/s，"
                  f"转向={self.values[2]:+.2f} rad/s，目标高度={self.values[3]:.2f} m", flush=True)

    def consume(self):
        with self.lock:
            result = (self.values.copy(), self.reset_requested,
                      self.quit_requested, self.wall_toggle)
            self.reset_requested = False
            self.wall_toggle = False
            return result


def configure_camera(camera, controller, metadata):
    camera.lookat[:] = controller.data.xpos[controller.root]
    camera.distance = 2.1
    camera.elevation = -25
    camera.azimuth = np.rad2deg(metadata.get("yaw", 0.)) + 45


def wall_geoms(model, metadata):
    return np.array([
        i for i in range(model.ngeom)
        if any((model.geom(i).name or "").startswith(name) for name in metadata.get("walls", []))
    ], dtype=int)


def run_interactive(model, data, controller, metadata, duration):
    import mujoco
    import mujoco.viewer

    keyboard = KeyboardCommands()
    initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
    walls = wall_geoms(model, metadata)
    original_alpha = model.geom_rgba[walls, 3].copy()
    hidden = True
    model.geom_rgba[walls, 3] = 0.08
    print("G1 全身控制：W/S 前进/后退，A/D 左/右侧移，Q/E 左/右转，"
          "空格停止，X 下蹲，Z 站起，R 重置，H 墙体透明，Esc 退出。\n"
          "方向键位为点按后持续执行；按空格停止行走。鼠标可调整观察视角。", flush=True)
    paused = False
    started = time.monotonic()
    with mujoco.viewer.launch_passive(model, data, key_callback=keyboard.on_key) as viewer:
        configure_camera(viewer.cam, controller, metadata)
        viewer.opt.geomgroup[0] = 0  # hide collision-only geometry
        while viewer.is_running():
            tick = time.monotonic()
            values, reset, quit_requested, toggle_walls = keyboard.consume()
            if quit_requested or (duration is not None and tick - started > duration):
                break
            if reset:
                mujoco.mj_resetData(model, data)
                data.qpos[:] = initial_qpos
                data.qvel[:] = initial_qvel
                mujoco.mj_forward(model, data)
                controller.reset()
                paused = False
            if toggle_walls:
                hidden = not hidden
                with viewer.lock():
                    model.geom_rgba[walls, 3] = 0.08 if hidden else original_alpha
            controller.set_command(*values)
            if not paused:
                for _ in range(round(controller.dt / model.opt.timestep)):
                    controller.step()
                state = controller.state()
                if (state["position"][2] < 0.3
                        or np.max(np.abs(state["rpy"][:2])) > 0.9
                        or not np.isfinite(data.qpos).all()):
                    paused = True
                    print("机器人失稳，仿真已暂停。按 R 重置。", flush=True)
            with viewer.lock():
                viewer.cam.lookat[:] = data.xpos[controller.root]
            viewer.sync()
            time.sleep(max(0, controller.dt - (time.monotonic() - tick)))


def validate(model, data, controller, metadata, output_dir, video=False):
    import mujoco
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"status": "failed", "metadata": metadata, "model": "G1 29-DOF",
              "policy": "OpenTeleVision/AMO", "device": controller.device,
              "physics_hz": round(1 / model.opt.timestep), "policy_hz": 50,
              "free_root": True, "root_actuators": 0, "phases": {}}
    # The root is uncontrolled: locomotion must arise from leg torques/contact.
    assert not np.any(model.actuator_trnid[:, 0] == controller.free_id)
    robot_bodies = [controller.root]
    for body_id in range(controller.root + 1, model.nbody):
        if model.body_parentid[body_id] in robot_bodies:
            robot_bodies.append(body_id)
    assert not np.any(model.body_mocapid[robot_bodies] >= 0)
    phases = [
        ("stand", 3, {}),
        ("walk_back", 3, {"vx": -0.2}),
        ("stop_back", 1, {}),
        ("walk_forward", 3, {"vx": 0.25}),
        ("stop_forward", 1, {}),
        ("turn", 2, {"yaw_rate": 0.3}),
        ("stop_turn", 1, {}),
        ("squat", 4, {"height": 0.55}),
        ("stand_up", 4, {}),
    ]
    renderer = mujoco.Renderer(model, height=480, width=640)
    camera = mujoco.MjvCamera()
    configure_camera(camera, controller, metadata)
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    walls = wall_geoms(model, metadata)
    model.geom_rgba[walls, 3] = 0.05
    feet = [model.body(controller.prefix + s + "_ankle_roll_link").id for s in ("left", "right")]
    writer = None
    if video:
        import imageio.v2 as imageio
        writer = imageio.get_writer(output_dir / "walking_and_squat.mp4", fps=20, macro_block_size=16)
    try:
        for name, seconds, command in phases:
            controller.set_command(**command)
            before = controller.state()
            samples, foot_heights, contacts = [], [], []
            for step in range(round(seconds / model.opt.timestep)):
                controller.step()
                if step % 10 == 0:
                    state = controller.state()
                    samples.append(np.r_[state["position"], state["rpy"]])
                    foot_heights.append(data.xpos[feet, 2].copy())
                    foot_contact = [False, False]
                    for contact in data.contact:
                        if contact.dist > 0:
                            continue
                        bids = model.geom_bodyid[[contact.geom1, contact.geom2]]
                        for i, body_id in enumerate(feet):
                            if body_id in bids:
                                foot_contact[i] = True
                    contacts.append(foot_contact)
                    assert np.isfinite(data.qpos).all(), "Nonfinite position"
                    assert state["position"][2] > 0.35, f"Fall during {name}"
                    assert np.max(np.abs(state["rpy"][:2])) < 0.65, f"Excessive tilt during {name}"
                if writer is not None and step % 25 == 0:
                    camera.lookat[:] = data.xpos[controller.root]
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    writer.append_data(renderer.render())
            after = controller.state()
            samples = np.asarray(samples)
            foot_heights = np.asarray(foot_heights)
            contacts = np.asarray(contacts, dtype=int)
            phase = {
                "seconds": seconds, "command": command,
                "start_position": before["position"].tolist(),
                "end_position": after["position"].tolist(),
                "distance_xy": float(np.linalg.norm(after["position"][:2] - before["position"][:2])),
                "yaw_change": float((after["rpy"][2] - before["rpy"][2] + np.pi) % (2 * np.pi) - np.pi),
                "final_height": float(after["position"][2]),
                "max_abs_roll_pitch": float(np.max(np.abs(samples[:, 3:5]))),
                "foot_vertical_excursion": np.ptp(foot_heights, axis=0).tolist(),
                "foot_contact_transitions": np.sum(np.abs(np.diff(contacts, axis=0)), axis=0).tolist(),
            }
            report["phases"][name] = phase
            camera.lookat[:] = data.xpos[controller.root]
            renderer.update_scene(data, camera=camera, scene_option=options)
            frame = renderer.render()
            assert float(np.std(frame)) > 5, f"Camera produced a blank frame during {name}"
            Image.fromarray(frame).save(output_dir / f"{name}.png")
            print(name, json.dumps(phase, ensure_ascii=False), flush=True)
        for name in ("walk_back", "walk_forward"):
            p = report["phases"][name]
            assert p["distance_xy"] > 0.15, f"Insufficient displacement: {name}"
            assert min(p["foot_vertical_excursion"]) > 0.015, f"Feet did not lift: {name}"
            assert min(p["foot_contact_transitions"]) >= 2, f"No alternating foot contact: {name}"
        assert abs(report["phases"]["turn"]["yaw_change"]) > 0.25
        standing_height = report["phases"]["stand"]["final_height"]
        squat_height = report["phases"]["squat"]["final_height"]
        assert standing_height - squat_height > 0.12, "Squat did not lower pelvis"
        assert abs(report["phases"]["stand_up"]["final_height"] - standing_height) < 0.05
        report["mujoco_warnings"] = data.warning.number.tolist()
        assert not np.any(data.warning.number), "MuJoCo numerical warnings"
        report["simulated_seconds"] = float(data.time)
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        renderer.close()
        if writer is not None:
            writer.close()
        (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def legacy_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat", action="store_true", help="Use a flat test floor instead of RoboCasa")
    parser.add_argument("--layout", type=int, default=1)
    parser.add_argument("--style", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--validate", action="store_true", help="Run the headless walk / turn / squat test")
    parser.add_argument("--video", action="store_true", help="Save a video during validation")
    parser.add_argument("--duration", type=float, help="Close the interactive viewer after this many seconds")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent / "g1-locomotion-test")
    args = parser.parse_args(argv)
    os.environ["MUJOCO_GL"] = "egl" if args.validate else "glfw"
    if args.validate:
        os.environ["PYOPENGL_PLATFORM"] = "egl"
    else:
        os.environ.pop("PYOPENGL_PLATFORM", None)
    from .controller import AMOController
    from .scene import build_scene
    model, data, prefix, metadata = build_scene(not args.flat, args.layout, args.style, args.seed)
    controller = AMOController(model, data, prefix=prefix, device=args.device)
    if args.validate:
        report = validate(model, data, controller, metadata, args.output_dir, video=args.video)
        print(f"Validation {report['status']}: {args.output_dir / 'report.json'}")
    else:
        run_interactive(model, data, controller, metadata, args.duration)


def main():
    import sys

    args = sys.argv[1:]
    if "--legacy" in args:
        args.remove("--legacy")
        legacy_main(args)
    else:
        # Keep the user's existing launch command, but use the articulated
        # Dex3-1 hands and native RoboCasa controller by default.
        from g1_dex3_demo import main as dex3_main

        dex3_main(args)


if __name__ == "__main__":
    main()
