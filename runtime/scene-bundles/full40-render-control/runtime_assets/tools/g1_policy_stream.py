"""Model-independent live sensor/SONIC transport for g1_policy_api plugins."""
import argparse
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time

import cv2
import msgpack
import numpy as np
import zmq

from g1_policy_api import Episode, load_policy, observation_from_state
from g1_policy_rtc import (RTCController, RTCSettings, predict_with_context,
                           require_rtc_capability)

SONIC = Path(os.environ["SONIC_ROOT"])
sys.path.insert(0, str(SONIC))
from gear_sonic.utils.inference.initial_poses import LATENT_INITIAL_MOTION_TOKEN
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message



def action_packet(token, left, right, frame_index):
    return pack_pose_message({
        "token_state": np.asarray(token, dtype=np.float32)[None],
        "frame_index": np.array([frame_index], dtype=np.int64),
        "left_hand_joints": np.asarray(left, dtype=np.float32)[None],
        "right_hand_joints": np.asarray(right, dtype=np.float32)[None],
    }, version=4)


def inference_worker(requests, responses, stopped, spec, episode, ready, rtc_enabled=False):
    policy = None
    try:
        policy = load_policy(spec)
        provenance = policy.reset(episode)
        if rtc_enabled:
            require_rtc_capability(policy, provenance)
        ready.put((provenance, None))
        while not stopped.is_set():
            try:
                observation, started, rtc_context = requests.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                result = predict_with_context(policy, observation, rtc_context)
                responses.put((result, started, time.monotonic(), None,
                               getattr(policy, "last_predict_info", {})))
            except Exception as error:
                responses.put((None, started, time.monotonic(), repr(error), {}))
    except Exception as error:
        ready.put((None, repr(error)))
    finally:
        if policy is not None:
            policy.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--camera-port", type=int, default=16655)
    parser.add_argument("--action-port", type=int, default=16656)
    parser.add_argument("--state-port", type=int, default=16657)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--completion-file", type=Path,
                        help="This run's scoring JSON; stop when its lifecycle becomes finished")
    parser.add_argument("--inference-rate", type=float, default=3.3)
    parser.add_argument("--startup-timeout", type=float, default=300)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    episode = Episode(**json.loads(args.episode.read_text()))
    runtime = config.get("runtime", {})
    rtc_settings = RTCSettings.from_value(runtime.get("rtc", False))
    rtc = RTCController(rtc_settings)
    args.inference_rate = runtime.get("inference_rate_hz", args.inference_rate)
    for name, value in runtime.get("ports", {}).items():
        if name in ("camera", "action", "state"):
            setattr(args, name + "_port", int(value))
    if args.inference_rate <= 0:
        parser.error("--inference-rate must be positive")
    ports = [args.camera_port, args.action_port, args.state_port]
    if len(set(ports)) != 3 or any(p < 1024 or p > 65535 for p in ports):
        parser.error("Ports must be distinct unprivileged TCP ports")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    context = zmq.Context()
    camera, state_sub, config_sub, action_pub = [context.socket(kind) for kind in (zmq.SUB, zmq.SUB, zmq.SUB, zmq.PUB)]
    for sock in (camera, state_sub, config_sub, action_pub):
        sock.setsockopt(zmq.LINGER, 0)
    for sock, topic, port in ((camera, b"", args.camera_port), (state_sub, b"g1_debug", args.state_port),
                             (config_sub, b"robot_config", args.state_port)):
        sock.setsockopt(zmq.SUBSCRIBE, topic)
        sock.setsockopt(zmq.CONFLATE, 1)
        sock.connect(f"tcp://127.0.0.1:{port}")
    action_pub.setsockopt(zmq.SNDHWM, 4)
    action_pub.bind(f"tcp://127.0.0.1:{args.action_port}")
    requests, responses = queue.Queue(maxsize=1), queue.Queue()
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    ready = queue.Queue()
    thread = threading.Thread(target=inference_worker,
                              args=(requests, responses, stopped, config["policy"], episode, ready,
                                    rtc_settings.enabled), daemon=True)
    thread.start()
    provenance, startup_error = ready.get(timeout=30)
    if startup_error:
        raise RuntimeError("Policy initialization failed: " + startup_error)
    (args.output_dir / "policy_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    created = time.monotonic()
    started_control = None
    config_received = None
    last_state = last_camera = None
    state_received = camera_timestamp = -float("inf")
    last_request = last_command = last_log = -float("inf")
    pending = False
    pending_context = pending_event = None
    last_action_time = None
    chunk = None
    chunk_started = 0.
    frame_index = 0
    inferred = published = 0
    latencies = []
    horizon_hold_frames = 0
    max_chunk_age = 0.
    failure = None
    completion = None
    next_tick = time.monotonic()
    print(json.dumps({"status": "waiting_for_simulation", "ports": ports, "prompt": episode.instruction}), flush=True)
    try:
        while not stopped.is_set():
            now = time.monotonic()
            if args.completion_file is not None:
                try:
                    scoring = json.loads(args.completion_file.read_text())
                except (FileNotFoundError, json.JSONDecodeError):
                    scoring = {}
                if scoring.get("lifecycle") == "finished":
                    completion = {key: scoring.get(key) for key in
                                  ("status", "finish_reason", "elapsed_s", "execution_valid")}
                    print(json.dumps({"status": "simulation_finished", "scoring": completion}), flush=True)
                    break
            try:
                config_sub.recv(zmq.NOBLOCK)
                if config_received is None:
                    config_received = now
            except zmq.Again:
                pass
            try:
                raw = state_sub.recv(zmq.NOBLOCK)
                last_state = msgpack.unpackb(raw[len(b"g1_debug"):], raw=False)
                state_received = now
            except zmq.Again:
                pass
            try:
                message = msgpack.unpackb(camera.recv(zmq.NOBLOCK), raw=False)
                jpeg = message["images"]["ego_view"]
                decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if decoded is None:
                    raise ValueError("Cannot decode live ego camera JPEG")
                last_camera = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
                camera_timestamp = float(message["timestamps"]["ego_view"])
            except zmq.Again:
                pass
            if last_state is None:
                if now - created > args.startup_timeout:
                    raise TimeoutError("No simulation state arrived before startup timeout")
                # g1_debug is only emitted in CONTROL. Bootstrap from robot_config,
                # which the C++ process publishes while waiting for start.
                if config_received is not None:
                    action_pub.send(action_packet(LATENT_INITIAL_MOTION_TOKEN,
                                                  np.zeros(7), np.zeros(7), frame_index))
                    frame_index += 1
                    published += 1
                    if now - config_received >= .2 and now - last_command > .5:
                        action_pub.send(build_command_message(start=True, stop=False, planner=False))
                        last_command = now
                stopped.wait(.02)
                continue
            if now - state_received > 1.0:
                raise RuntimeError("Simulation state stream stopped")
            if started_control is None:
                started_control = now
            if now - last_command > .5 and chunk is None:
                action_pub.send(build_command_message(start=True, stop=False, planner=False))
                last_command = now
            try:
                result, request_time, finished_time, error, backend_info = responses.get_nowait()
                pending = False
                if error:
                    raise RuntimeError("Policy inference failed: " + error)
                latency = finished_time - request_time
                horizon_s = len(result.motion_token) / 50
                if latency >= horizon_s:
                    raise RuntimeError(f"Inference latency {latency:.3f}s exceeds action horizon {horizon_s:.3f}s")
                inferred += 1
                latencies.append(latency)
                if rtc_settings.enabled:
                    now = time.monotonic()
                    result = rtc.complete(result, pending_context, pending_event,
                                          finished_time, now, backend_info,
                                          last_published_monotonic_s=last_action_time)
                    if result is not None:
                        rtc.record_splice(pending_event, chunk, chunk_started,
                                          result, request_time, now)
                    else:
                        # A rejected response may leave little genuine future
                        # in the old plan. Recover now, bypassing the rate gate.
                        last_request = -float("inf")
                if result is not None:
                    chunk, chunk_started = result, request_time
            except queue.Empty:
                pass
            camera_fresh = last_camera is not None and 0 <= time.time() - camera_timestamp < .5
            if not pending and camera_fresh and now - last_request >= 1.0 / args.inference_rate:
                request_time = rtc.request_time(now) if rtc_settings.enabled else now
                pending_context, pending_event = (rtc.prepare(chunk, chunk_started, request_time)
                                                  if rtc_settings.enabled else (None, None))
                requests.put_nowait((observation_from_state(last_camera, last_state, episode,
                                                           camera_timestamp, now), request_time, pending_context))
                pending = True
                last_request = now
            if chunk is None:
                if now - started_control > 15:
                    raise RuntimeError("No policy output within 15s after starting control; inspect live Isaac camera logs")
                token = LATENT_INITIAL_MOTION_TOKEN
                left = np.zeros(7, dtype=np.float32)
                right = np.zeros(7, dtype=np.float32)
            else:
                if not camera_fresh:
                    raise RuntimeError("Ego camera frames are stale by more than 500ms")
                chunk_age = now - chunk_started
                max_chunk_age = max(max_chunk_age, chunk_age)
                horizon_s = len(chunk.motion_token) / 50
                if chunk_age >= horizon_s + .2:
                    raise RuntimeError("Action horizon plus 200ms exhausted; stopping control")
                # Match SONIC's upstream hold-last-action behavior, but bound it
                # to 200ms beyond the declared chunk horizon and record every hold.
                index = min(int(chunk_age * 50 + 1e-7), len(chunk.motion_token) - 1)
                horizon_hold_frames += int(chunk_age >= horizon_s)
                token = chunk.motion_token[index]
                left = chunk.left_hand_joints[index]
                right = chunk.right_hand_joints[index]
            action_pub.send(action_packet(token, left, right, frame_index))
            last_action_time = now
            published += 1
            frame_index += 1
            if now - last_log >= 2:
                print(json.dumps({"status": "inference" if chunk is not None else "initial_standing_pose",
                                  "published_frames": published, "inferences": inferred,
                                  "rtc_conditioned_requests": rtc.report()["conditioned_requests"] if rtc_settings.enabled else 0,
                                  "last_latency_s": latencies[-1] if latencies else None}), flush=True)
                last_log = now
            next_tick += .02
            if next_tick < now:
                next_tick = now + .02
            stopped.wait(max(0., next_tick - time.monotonic()))
    except Exception as error:
        failure = repr(error)
        raise
    finally:
        stopped.set()
        for _ in range(3):
            action_pub.send(build_command_message(start=False, stop=True, planner=False))
            time.sleep(.02)
        for sock in (camera, state_sub, config_sub, action_pub):
            sock.close()
        context.term()
        result = {"status": "failed" if failure else ("completed" if completion else "stopped"),
                  "error": failure, "simulation_completion": completion,
                  "episode_id": episode.episode_id, "prompt": episode.instruction, "inferences": inferred, "published_frames": published,
                  "horizon_hold_frames": horizon_hold_frames, "max_chunk_age_seconds": max_chunk_age,
                  "rtc": rtc.report(),
                  "latency_seconds": latencies, "duration_seconds": time.monotonic() - created}
        (args.output_dir / "client_report.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
