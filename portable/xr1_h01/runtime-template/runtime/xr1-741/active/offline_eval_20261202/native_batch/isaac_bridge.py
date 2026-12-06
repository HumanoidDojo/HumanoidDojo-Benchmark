"""Synchronous Isaac RTX observations for the unchanged MuJoCo evaluator."""
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from isaac_transport import receive, send

# SpatialRandomizer may change model poses as well as qpos. Mirror both.
MODEL_FIELDS = ('body_pos', 'body_quat', 'geom_pos', 'geom_quat', 'geom_rgba',
                'geom_size', 'site_pos', 'site_quat', 'site_size', 'site_rgba',
                'mat_rgba', 'light_pos', 'light_dir')
DATA_FIELDS = ('qpos', 'qvel', 'act', 'mocap_pos', 'mocap_quat', 'eq_active')

class IsaacObservation:
    def __init__(self, env, config, output):
        import mujoco
        self.env, self.config = env, config
        self.output = Path(output) / 'isaac'
        self.output.mkdir(parents=True, exist_ok=False)
        self.sequence = 0
        self.child = self.socket = self.log = None
        self.closed = False
        self.started = time.monotonic()
        self.report = dict(renderer='Isaac Sim RTX', mode='synchronous_policy_observation',
                           geometry='exact compiled MuJoCo model via MuJoCo USDExporter',
                           physics='MuJoCo', physx_steps=0, frames=0, status='prepared')
        model_path = self.output / 'model.mjb'
        mujoco.mj_saveModel(env.model, str(model_path))
        settings = dict(config, camera_id=int(env.camera_id), resolution=[640, 480])
        (self.output / 'settings.json').write_text(json.dumps(settings, indent=2))
        parent, child = socket.socketpair()
        self.socket = parent
        parent.settimeout(config['startup_timeout_s'])
        self.log = (self.output / 'isaac.log').open('w')
        child_env = dict(os.environ, OMNI_KIT_ACCEPT_EULA='YES', PYTHONUNBUFFERED='1')
        for key in ('PYTHONPATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'PYOPENGL_PLATFORM'):
            child_env.pop(key, None)
        child_env['MUJOCO_GL'] = 'disable'
        try:
            self.child = subprocess.Popen([
                config['python'], '-B', '-u', str(Path(__file__).with_name('isaac_worker.py')),
                '--socket-fd', str(child.fileno()), '--model', str(model_path),
                '--output', str(self.output),
            ], pass_fds=(child.fileno(),), env=child_env, stdout=self.log, stderr=subprocess.STDOUT)
            child.close()
            ready = receive(parent)
            if str(ready.get('status')) != 'READY':
                raise RuntimeError(f'Isaac startup failed: {ready}; inspect {self.output}/isaac.log')
            parent.settimeout(config['request_timeout_s'])
            self.report['status'] = 'ready'
        except BaseException:
            child.close()
            self.close()
            raise

    def rgb(self):
        import mujoco
        import numpy as np
        if self.closed:
            raise RuntimeError('Renderer already closed')
        mujoco.mj_forward(self.env.model, self.env.data)
        sequence = self.sequence
        sim_time = float(self.env.data.time)
        tick = time.monotonic()
        self.socket.settimeout(self.config['startup_timeout_s'] if sequence == 0
                               else self.config['request_timeout_s'])
        arrays = {'model_' + key: getattr(self.env.model, key) for key in MODEL_FIELDS}
        arrays.update({'data_' + key: getattr(self.env.data, key) for key in DATA_FIELDS})
        arrays.update(sequence=sequence, sim_time=sim_time,
                      geomgroup=self.env.options.geomgroup, sitegroup=self.env.options.sitegroup)
        send(self.socket, **arrays)
        reply = receive(self.socket)
        if 'error' in reply:
            raise RuntimeError(str(reply['error']))
        if int(reply['sequence']) != sequence or float(reply['sim_time']) != sim_time:
            raise ValueError('Stale Isaac frame rejected')
        rgb = reply['rgb']
        if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
            raise ValueError(f'Invalid Isaac RGB observation: {rgb.shape}, {rgb.dtype}')
        if float(self.env.data.time) != sim_time:
            raise ValueError('Physics advanced while waiting for rendering')
        self.sequence += 1
        self.report.update(frames=self.sequence, status='rendering', last_sim_time=sim_time)
        with (self.output / 'frames.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(sequence=sequence, sim_time=sim_time,
                wall_seconds=time.monotonic()-tick, renderer='Isaac Sim RTX')) + '\n')
        if self.config.get('save_observations'):
            from PIL import Image
            Image.fromarray(rgb).save(self.output / f'ego-{sequence:07d}.png')
        return rgb

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.socket:
            self.socket.close()
        if self.child:
            try:
                self.child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.child.terminate()
                try:
                    self.child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.child.kill()
                    self.child.wait()
            self.report['worker_exit_code'] = self.child.returncode
        if self.log:
            self.log.close()
        self.report.update(status='closed', wall_seconds=time.monotonic()-self.started)
        (self.output / 'bridge_report.json').write_text(json.dumps(self.report, indent=2))

