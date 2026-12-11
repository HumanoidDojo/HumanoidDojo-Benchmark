"""Read-only solved-contact transport. Construct the observer before binding queries.

Never call mj_forward on the detached data: captured solver forces are authoritative.
"""
from types import SimpleNamespace
import numpy as np
import mujoco

FIELDS = ('qpos', 'qvel', 'xpos', 'xmat', 'xipos', 'geom_xpos', 'geom_xmat', 'cvel', 'subtree_com')

def capture(model, data, geometry_indices=None):
    forces = np.zeros((data.ncon, 6))
    for index, contact in enumerate(data.contact):
        if contact.efc_address >= 0:
            mujoco.mj_contactForce(model, data, index, forces[index])
    arrays = tuple(getattr(data, k)[geometry_indices] if geometry_indices is not None and k.startswith('geom_')
                   else getattr(data, k).copy() for k in FIELDS)
    return dict(time=float(data.time), arrays=arrays, geometry_indices=geometry_indices,
        contacts={k: getattr(data.contact, k).copy() for k in ('geom', 'efc_address', 'dist', 'frame', 'pos')},
        forces=forces)

class QueryAdapter:
    def __getattr__(self, name):
        return getattr(mujoco, name)

    def mj_contactForce(self, model, data, index, output):
        output[:] = data.forces[index]

    def mj_objectVelocity(self, model, data, kind, index, output, local):
        mujoco.mj_objectVelocity(model, data.native, kind, index, output, local)

    def mj_geomDistance(self, model, data, a, b, limit, output):
        return mujoco.mj_geomDistance(model, data.native, a, b, limit, output)

class DetachedData:
    def __init__(self, model):
        self.native = mujoco.MjData(model)

    def __getattr__(self, name):
        return getattr(self.native, name)

    def apply(self, packet):
        self.native.time = packet['time']
        for key, array in zip(FIELDS, packet['arrays']):
            if key.startswith('geom_') and packet.get('geometry_indices') is not None:
                getattr(self.native, key)[packet['geometry_indices']] = array
            else:
                getattr(self.native, key)[:] = array
        values = packet['contacts']
        self.contact = [SimpleNamespace(**{k: v[i] for k, v in values.items()})
                        for i in range(len(packet['forces']))]
        self.forces = packet['forces']

def bind_observer_queries(runtime, model, data):
    import importlib, sys
    shim = QueryAdapter()
    for name, module in list(sys.modules.items()):
        if name.startswith(('g1_grill_', 'g1_sweep_', 'g1_coffee_', 'g1_oden_', 'g1_s02_', 'g1_s03_')) and hasattr(module, 'mujoco'):
            module.mujoco = shim
    observer_module = importlib.import_module(type(runtime.observer).__module__)
    if getattr(observer_module, 'mujoco', None) is not shim:
        raise RuntimeError('Physical observer has no solved-contact query adapter')
    error = 0.
    if len(data.forces):
        index = int(np.argmax(np.linalg.norm(data.forces, axis=1)))
        actual = np.zeros(6)
        observer_module.mujoco.mj_contactForce(model, data, index, actual)
        error = float(np.max(np.abs(actual-data.forces[index])))
        if error != 0.:raise RuntimeError('Physical observer changed captured contact forces')
    return dict(version='post-observer-import-v1',observer_module=observer_module.__name__,bound=True,
                query_force_max_error=error,initial_contacts=len(data.forces))


def create_detached_runtime(env, output_dir, initial_packet, runtime_class=None, **kwargs):
    """Create a runtime safely in a fresh worker; call data.apply(packet) per physics step."""
    if runtime_class is None:
        from g1_stage_runtime import StageRuntime
        runtime_class = StageRuntime
    data = DetachedData(env.model)
    data.apply(initial_packet)
    observed = SimpleNamespace(model=env.model, data=data, task=env.task)
    runtime = runtime_class(observed, output_dir, **kwargs)
    runtime.contact_query_adapter = bind_observer_queries(runtime, env.model, data)
    return runtime, data
