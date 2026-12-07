"""Keep desktop rendering off the SONIC feedback/physics process."""
import multiprocessing as mp
import queue
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

from g1_sonic_demo import SceneReset, TeleopStopped

PHASES = ('waiting', 'running', 'tracking_wait', 'pose_paused', 'resetting', 'stopped', 'failed', 'benchmark_finished')
CAMERAS = ('ego_view', 'left_wrist', 'right_wrist')
IMAGE_SHAPE = (2, 3, 480, 640, 3)


def _display_main(args, env, dimensions, shared, viewer_type=None):
    ui = None
    try:
        sys.path.insert(0, str(args.humanoidbench_root))
        from g1_humanoidbench_viewer import MuJoCoTeleopViewer
        import mujoco

        # spawn pickles MuJoCo's model/data into this process. This is a private
        # display copy of the exact compiled physics model, with no asset reread
        # or dependency on a later edit to the source environment.
        m, d = env.model, env.data
        actual = (m.nq, m.nv, m.nu, m.ngeom, len(env.whiteboard.erased))
        if tuple(dimensions) != actual:
            raise RuntimeError('Display model differs from physics model; restart after asset updates')
        ui = (viewer_type or MuJoCoTeleopViewer)(env, args)
        state = np.frombuffer(shared['state'], dtype=np.float64)
        pixels = np.frombuffer(shared['images'], dtype=np.uint8).reshape(IMAGE_SHAPE)
        image_meta = np.frombuffer(shared['image_meta'], dtype=np.float64).reshape(2, 4)
        images = [{}, {}]
        stamps = [None, None]
        image_epoch = ''
        last_state = last_images = -1
        epoch, phase = '', 'waiting'

        def key(value):
            try:
                shared['keys'].put_nowait(value)
            except queue.Full:
                pass  # Held movement keys are repeated by the local viewer.

        sonic = SimpleNamespace(teleop=args.teleop_source != 'keyboard', wall_anchor=None,
                                sim_anchor=None, key=key)

        class Images:
            def __init__(self, backend):
                self.backend = backend
            def images_for(self, current_epoch):
                return images[self.backend] if image_epoch == current_epoch else {}
            def age_for(self, current_epoch):
                stamp = stamps[self.backend]
                return time.time()-stamp if image_epoch == current_epoch and stamp is not None else None

        shared['ready'].set()
        parent = mp.parent_process()
        while not shared['shutdown'].is_set():
            if parent is not None and not parent.is_alive():
                break
            started = time.monotonic()
            if shared['state_lock'].acquire(False):
                try:
                    sequence = shared['state_seq'].value
                    snapshot = state.copy() if sequence != last_state else None
                    if snapshot is not None:
                        last_state = sequence
                        epoch = shared['epoch'].value.decode()
                finally:
                    shared['state_lock'].release()
                if snapshot is not None:
                    phase = PHASES[int(snapshot[0])]
                    d.time = float(snapshot[1])
                    sonic.wall_anchor = None if np.isnan(snapshot[2]) else float(snapshot[2])
                    sonic.sim_anchor = None if np.isnan(snapshot[3]) else float(snapshot[3])
                    offset = 4
                    for target in (d.qpos, d.qvel, d.ctrl, d.qacc_warmstart, m.geom_rgba):
                        count = target.size
                        target[:] = snapshot[offset:offset+count].reshape(target.shape)
                        offset += count
                    env.whiteboard.erased[:] = snapshot[offset:].astype(bool)
                    mujoco.mj_forward(m, d)
            if shared['image_lock'].acquire(False):
                try:
                    sequence = shared['image_seq'].value
                    if sequence != last_images:
                        last_images = sequence
                        image_epoch = shared['image_epoch'].value.decode()
                        for backend in range(2):
                            images[backend] = {name: pixels[backend, index].copy()
                                               for index, name in enumerate(CAMERAS)
                                               if image_meta[backend, index+1]}
                            stamps[backend] = None if np.isnan(image_meta[backend, 0]) else float(image_meta[backend, 0])
                finally:
                    shared['image_lock'].release()
            try:
                ui.sync(epoch, phase, Images(1), sonic, mujoco_images=Images(0))
            except SceneReset:
                shared['reset'].set()
            except TeleopStopped:
                shared['stop'].set()
                break
            shared['draws'].value = ui.draws
            time.sleep(max(0., .02-(time.monotonic()-started)))
    except BaseException:
        try:
            shared['errors'].put(traceback.format_exc())
        except Exception:
            pass
        shared['stop'].set()
    finally:
        if ui is not None:
            ui.close()
        if env is not None:
            env.close()


class IsolatedTeleopViewer:
    """Nonblocking state/image publication; GLFW belongs to a child process."""
    def __init__(self, env, args, *, viewer_type=None):
        self.env = env
        self.last_images = -float('inf')
        self.image_period = 1/max(1, min(25, args.capture_camera_fps))
        self.next_images = None
        context = mp.get_context('spawn')
        m = env.model
        dimensions = (m.nq, m.nv, m.nu, m.ngeom, len(env.whiteboard.erased))
        count = 4+m.nq+2*m.nv+m.nu+4*m.ngeom+dimensions[-1]
        self.shared = {
            'state': context.RawArray('d', count), 'state_lock': context.Lock(),
            'state_seq': context.RawValue('q', 0), 'epoch': context.RawArray('c', 64),
            'images': context.RawArray('B', int(np.prod(IMAGE_SHAPE))), 'image_lock': context.Lock(),
            'image_meta': context.RawArray('d', 8), 'image_seq': context.RawValue('q', 0),
            'image_epoch': context.RawArray('c', 64), 'draws': context.RawValue('q', 0),
            'ready': context.Event(), 'shutdown': context.Event(), 'stop': context.Event(),
            'reset': context.Event(), 'keys': context.Queue(maxsize=64), 'errors': context.Queue(maxsize=1),
        }
        self.state = np.frombuffer(self.shared['state'], dtype=np.float64)
        self.state[0], self.state[2:4] = 0, np.nan
        offset = 4
        for source in (env.data.qpos, env.data.qvel, env.data.ctrl, env.data.qacc_warmstart,
                       m.geom_rgba, env.whiteboard.erased):
            self.state[offset:offset+source.size] = np.asarray(source).reshape(-1)
            offset += source.size
        self.pixels = np.frombuffer(self.shared['images'], dtype=np.uint8).reshape(IMAGE_SHAPE)
        self.image_meta = np.frombuffer(self.shared['image_meta'], dtype=np.float64).reshape(2, 4)
        self.image_meta[:, 0] = np.nan
        self.process = context.Process(target=_display_main, args=(args, env, dimensions, self.shared, viewer_type),
                                       name='humanoidbench-display')
        try:
            self.process.start()
            deadline = time.monotonic()+90
            while not self.shared['ready'].wait(.05):
                if not self.process.is_alive() or time.monotonic() > deadline:
                    self._check_error()
                    raise RuntimeError('MuJoCo display did not initialize within 90 seconds')
        except BaseException:
            self.close()
            raise

    @property
    def draws(self):
        return int(self.shared['draws'].value)

    def _check_error(self):
        try:
            error = self.shared['errors'].get_nowait()
        except queue.Empty:
            return
        raise RuntimeError('MuJoCo display failed:\n'+error)

    def sync(self, epoch, status, returned_images=None, sonic=None, *, mujoco_images=None):
        self._check_error()
        if self.shared['stop'].is_set() or not self.process.is_alive():
            self._check_error()
            raise TeleopStopped('MuJoCo control window closed')
        if self.shared['reset'].is_set():
            self.shared['reset'].clear()
            raise SceneReset()
        while True:
            try:
                value = self.shared['keys'].get_nowait()
            except queue.Empty:
                break
            if sonic is not None:
                sonic.key(value)
        if self.shared['state_lock'].acquire(False):
            try:
                self.state[:4] = [PHASES.index(status), self.env.data.time,
                                  sonic.wall_anchor if sonic is not None and sonic.wall_anchor is not None else np.nan,
                                  sonic.sim_anchor if sonic is not None and sonic.sim_anchor is not None else np.nan]
                offset = 4
                for source in (self.env.data.qpos, self.env.data.qvel, self.env.data.ctrl,
                               self.env.data.qacc_warmstart, self.env.model.geom_rgba, self.env.whiteboard.erased):
                    self.state[offset:offset+source.size] = np.asarray(source).reshape(-1)
                    offset += source.size
                self.shared['epoch'].value = epoch.encode()
                self.shared['state_seq'].value += 1
            finally:
                self.shared['state_lock'].release()
        # Camera capture/publication retains its original rate. Desktop RGB
        # follows that rate up to the viewer's 25 Hz through shared memory.
        now = time.monotonic()
        if (self.next_images is None or now >= self.next_images) and self.shared['image_lock'].acquire(False):
            try:
                self.last_images = now
                if self.next_images is None:
                    self.next_images = now+self.image_period
                else:
                    self.next_images += max(1, int((now-self.next_images)/self.image_period)+1)*self.image_period
                for backend, receiver in enumerate((mujoco_images, returned_images)):
                    images = receiver.images_for(epoch) if receiver is not None else {}
                    age = receiver.age_for(epoch) if receiver is not None else None
                    self.image_meta[backend, 0] = time.time()-age if age is not None else np.nan
                    for index, name in enumerate(CAMERAS):
                        rgb = images.get(name)
                        valid = rgb is not None and rgb.shape == IMAGE_SHAPE[2:]
                        self.image_meta[backend, index+1] = valid
                        if valid:
                            self.pixels[backend, index] = rgb
                self.shared['image_epoch'].value = epoch.encode()
                self.shared['image_seq'].value += 1
            finally:
                self.shared['image_lock'].release()

    def close(self):
        self.shared['shutdown'].set()
        if self.process.pid is not None:
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=3)
        for name in ('keys', 'errors'):
            self.shared[name].close()
            self.shared[name].cancel_join_thread()
