"""Startup throughput check; no DDS, headset, or robot task execution."""
import time
import numpy as np


def measure_physics(env, adapter, spawn=None):
    """Measure the actual SceneEnv + SONIC motor PD path, then restore startup state.

    This checks CPU headroom only. It cannot guarantee performance during every
    contact configuration or replace the live 250 ms lag guard.
    """
    env.reset()
    adapter.initialize(spawn)
    dt = float(env.model.opt.timestep)
    steps = round(.02 / dt)
    if steps < 1 or not np.isclose(steps * dt, .02):
        raise ValueError('Physics timestep must divide the 20 ms control cycle')
    command = np.zeros(219)
    motors = command[:215].reshape(43, 5)
    motors[:, 0] = env.data.qpos[adapter.qa]
    motors[:29, 2] = [150,150,150,200,40,40]*2+[250]*3+[100,100,40,40,20,20,20]*2
    motors[:29, 3] = [2,2,2,4,2,2]*2+[5]*3+[5,5,2,2,2,2,2]*2
    cycles = []
    warnings = 0
    try:
        for cycle in range(17):
            start = time.perf_counter()
            for _ in range(steps):
                adapter.apply_command(command)
                env.step()
            elapsed = time.perf_counter() - start
            warnings = sum(w.number for w in env.data.warning)
            if warnings or not np.isfinite(env.data.qpos).all():
                raise RuntimeError('Physics preflight found numerical instability')
            if cycle >= 2:  # Exclude initial allocations/cache warmup.
                cycles.append(elapsed)
        mean = float(np.mean(cycles))
        p95 = float(np.percentile(cycles, 95))
        result = {'scope': 'CPU physics and motor PD only; no DDS, render load or task success claim',
                'physics_timestep_s': dt, 'steps_per_20ms': steps,
                'mean_cycle_ms': mean*1000, 'p95_cycle_ms': p95*1000,
                'max_cycle_ms': max(cycles)*1000,
                'physics_duty_fraction': mean/.02, 'warnings': warnings,
                'cycle_budget_ms': 20.0}
        result.update(classify_realtime(result))
        return result
    finally:
        env.reset()
        adapter.initialize(spawn)
        adapter.last_command = None


def classify_realtime(result):
    """Reserve is advisory; sustained compute beyond the cycle budget is fatal.

    p95 detects transient jitter and reduces confidence, but does not by itself
    imply accumulated lag. The running loop remains responsible for that guard.
    """
    mean = float(result['mean_cycle_ms'])
    p95 = float(result['p95_cycle_ms'])
    if not np.isfinite([mean, p95]).all() or min(mean, p95) < 0 or result.get('warnings', 0):
        return {'passed': False, 'headroom_ok': False, 'status': 'unstable'}
    if mean >= 20.0:
        return {'passed': False, 'headroom_ok': False, 'status': 'over_budget'}
    reserve = mean <= 16.0 and p95 <= 20.0
    return {'passed': True, 'headroom_ok': reserve,
            'status': 'ready' if reserve else 'limited_headroom'}


def require_realtime(result):
    assessment = classify_realtime(result)
    result.update(assessment)
    if not assessment['passed']:
        raise RuntimeError('Physics preflight failed ('+assessment['status']+'): '
                           f"mean {result['mean_cycle_ms']:.1f} ms, p95 {result['p95_cycle_ms']:.1f} ms "
                           'per 20 ms simulation cycle. Optimize the scene or reduce system load; '
                           'SONIC was not activated. The 250 ms live lag guard is unchanged.')
    if not assessment['headroom_ok']:
        print('Physics preflight: limited CPU headroom; continuing startup. '
              'DDS, rendering and changing contacts can add load. '
              'The 250 ms live lag guard remains active.', flush=True)
