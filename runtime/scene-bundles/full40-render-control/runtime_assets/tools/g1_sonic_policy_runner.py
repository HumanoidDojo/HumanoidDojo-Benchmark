"""EvaluationContext plugin: Isaac sensors -> model plugin -> production SONIC.

Only this trusted runtime accesses the environment. The model process receives
RGB and robot sensors and cannot supply success labels or alter scoring.
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from g1_policy_api import API_VERSION, Episode
from g1_spatial_case_io import atomic_json

HERE = Path(__file__).resolve().parent


def _stop(process, timeout=5):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run(context):
    from g1_humanoidbench_bridge import ControlCadence, validate_exports
    from g1_humanoidbench_eval import EvaluationFinished
    from g1_humanoidbench_teleop import DataPublisher, RenderProcess, parser
    from g1_sonic_demo import SonicProcess, SceneReset, TeleopStopped

    config = context.policy_config
    if config.get("api_version") != API_VERSION:
        raise ValueError(f"policy config must declare api_version={API_VERSION}")
    runtime = config["runtime"]
    prompts = config.get("task_prompts", {})
    task = context.task["id"]
    if task not in prompts:
        raise ValueError(f"No explicit policy prompt configured for task {task}")
    args = parser().parse_args(["--task", task, "--scene", context.env.scene,
                                "--teleop-source", "external", "--camera-mode", "live",
                                "--no-camera-preview", "--no-capture-wrist-cameras"])
    args.humanoidbench_root = Path(runtime["humanoidbench_root"])
    args.sonic_root = Path(runtime["sonic_root"])
    args.isaac_python = Path(runtime["isaac_python"])
    args.headless = not runtime.get("visualize", False)
    args.appearance_profile = context.env.scene_appearance["profile"]
    args.output_dir = context.output_dir / "runtime"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.capture_camera_fps = int(runtime.get("camera_fps", 10))
    args.capture_exo_camera = bool(runtime.get("capture_exo_camera", False))
    args.render_hz = float(runtime.get("render_hz", 30))
    ports = runtime["ports"]
    if len(set(ports.values())) != 4 or any(not 1024 <= int(p) <= 65535 for p in ports.values()):
        raise ValueError("Four distinct runtime ports in [1024,65535] are required")
    args.zmq_port, args.feedback_port = ports["action"], ports["state"]
    args.capture_camera_port, args.tactile_port = ports["camera"], ports["tactile"]
    validate_exports(args.humanoidbench_root, args.scene)
    episode = Episode(context.scoring.episode_id, args.scene, task, str(prompts[task]),
                      int(context.case["episode_seed"]))
    episode_path, config_path = args.output_dir / "episode.json", args.output_dir / "policy_config.json"
    atomic_json(episode_path, asdict(episode))
    atomic_json(config_path, config)
    model_env = dict(os.environ, SONIC_ROOT=str(args.sonic_root),
                     PYTHONPATH=os.pathsep.join([str(HERE), *runtime.get("python_paths", []),
                                                os.environ.get("PYTHONPATH", "")]),
                     OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", NO_ALBUMENTATIONS_UPDATE="1")
    model_python = str(runtime["policy_python"])
    completion = context.scoring.output_dir / "scoring/episodes" / (episode.episode_id + ".json")
    client = recorder = sonic = data = renderer = ui = None
    logs = []
    sequence = 0
    status = "waiting"
    max_lag = 0.
    failure = None
    context.scoring.defer_sealing = True

    def pump(new_status=None):
        nonlocal status, sequence
        if new_status:
            status = new_status
        if client is not None and client.poll() is not None and not context.scoring.finished:
            raise RuntimeError(f"Policy client exited ({client.returncode}); see {args.output_dir/'client.log'}")
        if renderer:
            renderer.poll(status)
            renderer.send(context.env, episode.episode_id, status, sequence)
        if data:
            data.sample(episode.episode_id, status, True, sequence=sequence)
        if ui:
            try:
                ui.sync(episode.episode_id, status, None, sonic)
            except (SceneReset, TeleopStopped):
                context.mark_takeover("评测窗口被人工重置或停止")
        sequence += 1

    try:
        print('正在连接模型服务…', flush=True)
        stream_log = (args.output_dir / "client.log").open("w")
        logs.append(stream_log)
        client = subprocess.Popen([model_python, "-u", str(HERE / "g1_policy_stream.py"),
                                   "--config", str(config_path), "--episode", str(episode_path),
                                   "--output-dir", str(args.output_dir), "--completion-file", str(completion)],
                                  env=model_env, stdout=stream_log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 45
        while not (args.output_dir / "policy_provenance.json").exists():
            if client.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Policy adapter startup failed; see {args.output_dir/'client.log'}")
            time.sleep(.1)
        if not args.headless:
            print('模型已连接，正在打开仿真窗口…', flush=True)
            from g1_humanoidbench_display import IsolatedTeleopViewer
            ui = IsolatedTeleopViewer(context.env, args)
        print('正在启动 Isaac RTX 相机，等待首帧；通常需要几十秒…', flush=True)
        data = DataPublisher(context.env, args)
        renderer = RenderProcess(args, data.camera_sock.fileno())
        data.camera_sock.close()
        # The recorder is optional; scoring never depends on successful video I/O.
        recording = runtime.get("recorder_script")
        if recording:
            log = (args.output_dir / "video.log").open("w")
            logs.append(log)
            recorder = subprocess.Popen([model_python, str(recording), "--output-dir",
                                         str(context.output_dir / "video"), "--port", str(ports["camera"]),
                                         "--fps", str(runtime.get("video_fps", 12))],
                                        env=model_env, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 180
        while not renderer.ready:
            if time.monotonic() > deadline:
                raise TimeoutError("Isaac startup exceeded 180s")
            pump()
            time.sleep(.02)
        expected_exo = runtime.get("expected_exo_camera")
        if expected_exo:
            actual_exo = json.loads((args.output_dir / "capture_cameras.json").read_text()).get("exo_view", {})
            for key, expected in expected_exo.items():
                actual = actual_exo.get(key)
                if actual is None or not np.allclose(actual, expected, rtol=0., atol=1e-6):
                    raise RuntimeError(f"EXO camera {key} differs from the requested recording pose: {actual}")
            if actual_exo.get("policy_input") is not False:
                raise RuntimeError("EXO camera must be recording-only")
            print('EXO 机位已核对，使用指定的完整活动范围视角。', flush=True)
        print('Isaac 相机已就绪，正在启动 SONIC 控制器…', flush=True)
        sonic = SonicProcess(args.sonic_root, args.output_dir / "sonic", input_type="zmq_manager",
                             teleop=True, pico=False, zmq_host="127.0.0.1", zmq_port=ports["action"],
                             feedback_port=ports["state"], inference_backend="cpu", pipeline_dds=True)
        sonic.activate(context.adapter, on_wait=pump, timeout=45)
        print('SONIC 已激活，开始执行本回合。', flush=True)
        status = "running"
        cadence = ControlCadence()
        command = None
        remainder = 0.
        try:
            while not context.scoring.finished:
                pump()
                remainder += .02
                steps = int((remainder + 1e-12) / context.env.model.opt.timestep)
                remainder -= steps * context.env.model.opt.timestep
                for _ in range(steps):
                    if cadence.due(context.env.data.time):
                        command = context.adapter.exchange()
                    context.step(command)
                lag = time.monotonic() - (sonic.wall_anchor + context.env.data.time - sonic.sim_anchor)
                max_lag = max(max_lag, lag)
                if lag > .25:
                    raise RuntimeError(f"Physics lag {lag:.3f}s exceeds 250ms realtime limit")
        except EvaluationFinished:
            pass
        context.scoring.mark_execution_frozen()
        pump("benchmark_finished")
    except BaseException as error:
        failure = repr(error)
        raise
    finally:
        if sonic:
            sonic.close()
        context.adapter.transport = None
        _stop(client)
        if renderer:
            renderer.close()
        if data:
            data.close()
        if ui:
            ui.close()
        _stop(recorder)
        for log in logs:
            log.close()
        context.scoring.defer_sealing = False
        if context.scoring.finished:
            context.scoring.finalize()
        diagnostics = {"api_version": API_VERSION, "runtime_error": failure,
                       "max_physics_lag_s": max_lag, "video_dir": str(context.output_dir / "video"),
                       "capture_exo_camera": args.capture_exo_camera,
                       "camera_metadata_path": str(args.output_dir / "capture_cameras.json")}
        for name, filename in (("client", "client_report.json"), ("model", "policy_provenance.json")):
            path = args.output_dir / filename
            if path.exists():
                diagnostics[name] = json.loads(path.read_text())
        if recorder:
            diagnostics["recorder_exit_code"] = recorder.returncode
        latencies = diagnostics.get("client", {}).get("latency_seconds", [])
        if latencies:
            diagnostics["inference_latency_ms"] = {
                "mean": float(np.mean(latencies) * 1000), "p95": float(np.percentile(latencies, 95) * 1000),
                "max": float(max(latencies) * 1000), "count": len(latencies)}
        context.policy_diagnostics = diagnostics
        atomic_json(context.output_dir / "policy_diagnostics.json", diagnostics)
    return {"stopped_by": "benchmark_observer", "diagnostics": context.policy_diagnostics}
