"""Optional RoboCasa sensor publisher; isolated from the SONIC control/DDS bridge."""
import argparse
import json
from pathlib import Path
import queue
import socket
import struct
import subprocess
import threading
import time
import uuid

HERE = Path(__file__).resolve().parent


def unpack_images(packet, payload):
    """Private socket protocol: one metadata header followed by named JPEGs."""
    images = {}; offset = 0
    for name, size in packet.get('image_sizes', {}).items():
        if name not in ('ego_view', 'left_wrist', 'right_wrist', 'exo_view') or not isinstance(size, int) or size <= 0:
            raise ValueError('Invalid camera name or JPEG size')
        images[name] = payload[offset:offset + size]
        offset += size
    if offset != len(payload):
        raise ValueError('Camera JPEG payload length does not match metadata')
    return images


def recv_exact(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise EOFError
        data.extend(chunk)
    return bytes(data)


class CaptureStream:
    def __init__(self, model, data, sonic_root, output_dir, tactile_port=15558,
                 camera_port=15555, camera='robot0_head', camera_fps=50, wrist_cameras=True,
                 teleop_required=False):
        from g1_tactile import SimTactile
        self.tactile = SimTactile(model, data)
        self.data, self.camera, self.camera_fps = data, camera, camera_fps
        self.camera_views = {'ego_view': camera}
        if wrist_cameras:
            self.camera_views.update(left_wrist='robot0_left_eye_in_hand', right_wrist='robot0_eye_in_hand')
        self.camera_metadata = {}
        self.renderer = None; self.process = None; self.thread = None
        self.sock = None; self.log = None
        self.pending = queue.Queue(maxsize=2)
        self.dropped = 0; self.error = None; self.last_image = -1e9
        self.camera_frames = 0; self.camera_budget_skips = 0
        self.camera_recovery_frames = 0; self.camera_max_interval_sim_s = 0.
        self.latest_images = {}  # Immutable RGB snapshots shared with local preview windows.
        self.cv2 = None
        self.simulation_epoch = uuid.uuid4().hex
        self.simulation_state = 'waiting'
        self.benchmark_provider = None
        self.teleop_required = teleop_required
        self.last_announcement = -1e9
        try:
            if camera_fps:
                import mujoco
                import cv2
                self.cv2 = cv2
                for view, name in self.camera_views.items():
                    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
                    if cid < 0:
                        raise ValueError(f'Unknown capture camera: {name}')
                    self.camera_metadata[view] = {
                        'mujoco_camera': name,
                        'parent_body': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.cam_bodyid[cid])),
                        'position_in_parent_m': model.cam_pos[cid].tolist(),
                        'quaternion_wxyz': model.cam_quat[cid].tolist(),
                        'fovy_deg': float(model.cam_fovy[cid]), 'resolution': [640, 480],
                        'requested_fps': camera_fps,
                    }
                    if view in ('left_wrist', 'right_wrist'):
                        side = view.split('_')[0]
                        mount = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'robot0_{side}_xr_d405_mount')
                        reference = HERE.parent / 'robosuite/robosuite/models/assets/robots/g1_dex3/camera_mounts/wrist_cameras.json'
                        if mount >= 0 and reference.is_file():
                            spec = json.loads(reference.read_text())
                            if name == 'robot0_' + spec['sides'][side]['camera']['name']:
                                self.camera_metadata[view]['hardware_reference'] = {
                                    'profile': spec['profile'], 'device': spec['device'],
                                    'source_document': spec['documentation_url'],
                                    'calibration': 'nominal CAD/photo alignment, not measured hand-eye calibration',
                                    'intrinsic_model': spec['intrinsic_model'],
                                }
                self.renderer = mujoco.Renderer(model, height=480, width=640)
                self.scene_option = mujoco.MjvOption()
                self.scene_option.geomgroup[0] = 0  # Hide collision meshes, matching the GUI.
                # Warm up before activating SONIC; GL initialization can be slow.
                # Import and initialize the JPEG encoder before the controller
                # starts its wall clock, not on the first live physics step.
                for view, name in self.camera_views.items():
                    self.renderer.update_scene(data, camera=name, scene_option=self.scene_option)
                    rgb = self.renderer.render()
                    self._jpeg(rgb)
                    self.latest_images[view] = rgb
                (output_dir / 'capture_cameras.json').write_text(json.dumps(self.camera_metadata, indent=2))
            self.log = open(output_dir / 'capture_stream.log', 'w')
            self.sock, peer = socket.socketpair()
            self.sock.settimeout(5)
            try:
                self.process = subprocess.Popen([
                    str(sonic_root / '.venv_data_collection/bin/python'), '-u', __file__,
                    '--fd', str(peer.fileno()), '--tactile-port', str(tactile_port),
                    '--camera-port', str(camera_port)], pass_fds=(peer.fileno(),),
                    stdout=self.log, stderr=subprocess.STDOUT)
            finally:
                peer.close()
            if recv_exact(self.sock, 5) != b'READY':
                raise RuntimeError('Capture worker handshake failed')
            self.thread = threading.Thread(target=self._send, daemon=True)
            self.thread.start()
        except BaseException:
            self.close()
            raise

    def _send(self):
        try:
            while True:
                item = self.pending.get()
                if item is None:
                    return
                metadata, images = item
                # Encode immutable RGB snapshots off the physics thread. GL
                # rendering still stays on its owning thread; no live MuJoCo
                # state is accessed here. The bounded queue limits latency/RAM.
                jpegs = {view: self._jpeg(rgb) for view, rgb in images.items()}
                if jpegs:
                    metadata['image_sizes'] = {key: len(value) for key, value in jpegs.items()}
                raw = json.dumps(metadata, allow_nan=False).encode()
                payload = b''.join(jpegs.values())
                self.sock.sendall(struct.pack('!II', len(raw), len(payload)) + raw + payload)
        except Exception as exc:
            self.error = str(exc)

    def _jpeg(self, rgb):
        ok, encoded = self.cv2.imencode('.jpg', rgb[:, :, ::-1],
                                       [self.cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError('Capture image encoding failed')
        return encoded.tobytes()

    def sample(self, *, allow_camera=True):
        """Sample tactile and due cameras; return whether a new RGB group was drawn."""
        if self.error or self.process.poll() is not None:
            raise RuntimeError(f'Capture worker failed: {self.error}; see capture_stream.log')
        packet = self.tactile.sample()
        packet.update(simulation_epoch=self.simulation_epoch, simulation_state=self.simulation_state,
                      teleop_required=self.teleop_required)
        if self.benchmark_provider is not None:
            packet['benchmark'] = self.benchmark_provider()
        images = {}
        if self.renderer and self.data.time - self.last_image >= 1. / self.camera_fps - 1e-8:
            if allow_camera:
                # Physics does not advance between these draws. All three
                # images describe the same simulation state and timestamp.
                for view, camera in self.camera_views.items():
                    self.renderer.update_scene(self.data, camera=camera, scene_option=self.scene_option)
                    # render() without an out argument allocates a new array.
                    images[view] = self.renderer.render()
                if self.camera_frames:
                    self.camera_max_interval_sim_s = max(self.camera_max_interval_sim_s,
                                                         float(self.data.time-self.last_image))
                self.last_image = self.data.time
                self.latest_images = images
                packet['image_unix_s'] = packet['source_unix_s']
                packet['camera_metadata'] = self.camera_metadata
                self.camera_frames += 1
            else:
                self.camera_budget_skips += 1
        try:
            self.pending.put_nowait((packet, images))
        except queue.Full:
            self.dropped += 1  # Never block the policy's real-time control loop.
        return bool(images)

    def diagnostics(self):
        """Rendering counts, not delivery counts; safe to save at task end."""
        return dict(requested_fps=self.camera_fps, rendered_groups=self.camera_frames,
                    budget_skips=self.camera_budget_skips, recovery_groups=self.camera_recovery_frames,
                    queue_drops=self.dropped, max_interval_sim_s=self.camera_max_interval_sim_s,
                    latest_image_age_sim_s=(max(0.,float(self.data.time-self.last_image))
                                            if self.camera_frames else None))

    def announce(self, state, *, force=False):
        """Publish session boundaries; every later sample repeats the epoch ID.

        Called outside live physics for start/reset, or at 10 Hz while waiting.
        The repeated ID lets the collector detect a reset even if it missed the
        final message from the old PUB socket during reconnection.
        """
        now=time.monotonic()
        if not force and state==self.simulation_state and now-self.last_announcement<.1:
            return
        if self.error or self.process.poll() is not None:
            raise RuntimeError(f'Capture worker failed: {self.error}; see capture_stream.log')
        self.simulation_state=state;self.last_announcement=now
        packet={'source':'mujoco_contact','kind':'simulation_state',
                'source_unix_s':time.time(),'simulation_epoch':self.simulation_epoch,
                'simulation_state':state,'teleop_required':self.teleop_required}
        if self.benchmark_provider is not None:
            packet['benchmark'] = self.benchmark_provider()
        self.pending.put((packet,{}),timeout=1)

    def close(self):
        if self.thread:
            try:
                self.pending.put(None, timeout=.2)
            except queue.Full:
                pass
            self.thread.join(timeout=1)
        if self.sock:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.sock.close()
        if self.process:
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.terminate(); self.process.wait(timeout=2)
        if self.renderer:
            # Main, close-up and capture own different GL contexts. Free this
            # renderer's objects with its own context current, like the preview.
            self.renderer._gl_context.make_current()
            self.renderer.close()
        if self.log:
            self.log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fd', type=int, required=True)
    parser.add_argument('--tactile-port', type=int, default=15558)
    parser.add_argument('--camera-port', type=int, default=15555)
    args = parser.parse_args()
    import msgpack
    import zmq
    context = zmq.Context()
    tactile, camera = context.socket(zmq.PUB), context.socket(zmq.PUB)
    sock = socket.socket(fileno=args.fd)
    try:
        for pub, port in ((tactile, args.tactile_port), (camera, args.camera_port)):
            pub.setsockopt(zmq.SNDHWM, 4); pub.setsockopt(zmq.LINGER, 0)
            pub.bind(f'tcp://127.0.0.1:{port}')
        sock.sendall(b'READY')
        while True:
            n_meta, n_jpeg = struct.unpack('!II', recv_exact(sock, 8))
            if n_meta > 1_000_000 or n_jpeg > 12_000_000:
                raise ValueError('Capture packet exceeds size limit')
            raw = recv_exact(sock, n_meta)
            jpeg = recv_exact(sock, n_jpeg)
            packet = json.loads(raw)
            images = unpack_images(packet, jpeg)
            tactile.send(b'dex3_tactile ' + raw)
            if images:
                camera.send(msgpack.packb({
                    'timestamps': {view: packet['image_unix_s'] for view in images},
                    'images': images}, use_bin_type=True))
    except EOFError:
        pass
    finally:
        sock.close(); tactile.close(); camera.close(); context.term()


if __name__ == '__main__':
    main()
