"""Cheaper factory carry-task background-box contacts; target and robot support stay precise."""
import mujoco
import numpy as np


def configure_background_contacts(env):
    task = env.task or {}
    profile = task.get('physics_profile', {})
    task_id = task.get('id')
    if (env.scene != 'factory' or task_id not in ('I04', 'I05')
            or profile.get('factory_background_physics') != 'task_selective'):
        return None
    m = env.model
    targets = set(task['objects'])
    stock_prefixes = ('STOCK_F02_',) if task_id == 'I04' else ('STOCK_F04_', 'STOCK_S23_')
    background = []
    for name in profile.get('active_props', []):
        if name in targets or not (name == 'F10' or name.startswith(stock_prefixes)):
            continue
        b = m.body(name).id
        j = int(m.body_jntadr[b])
        geoms = np.flatnonzero((m.geom_bodyid == b)
                              & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))
        if (j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
                or not len(geoms) or np.any(m.geom_type[geoms] != mujoco.mjtGeom.mjGEOM_BOX)):
            continue
        background.append((name, geoms))
    if not background:
        return None
    # Priority is needed: equal-priority contacts otherwise use MAX(condim),
    # so simply setting the boxes to 3 still produces 6D contacts with shelves.
    # Preserve the task/hand ordering: hand > target > background > structure.
    # I05's F04 rack supports the background stock too. Its own priority
    # stays at structure level; the carried F10 sets target contact parameters.
    priority_targets = targets - {'F04'} if task_id == 'I05' else targets
    protected = set()
    for b in range(1, m.nbody):
        if m.body(b).name in priority_targets or int(m.body_parentid[b]) in protected:
            protected.add(b)
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) in protected:
            m.geom_priority[g] = max(2, int(m.geom_priority[g]))
        body = m.body(int(m.geom_bodyid[g])).name
        # SONIC hand override has already set priority=2 and solref=.004.
        if body.startswith('g1_') and m.geom_priority[g] == 2:
            m.geom_priority[g] = 3
    for _, geoms in background:
        m.geom_condim[geoms] = 3  # normal + sliding friction; omit torsion/rolling
        m.geom_priority[geoms] = 1
        m.geom_solref[geoms] = [.02, 1.]
        m.geom_solimp[geoms] = [.9, .95, .001, .5, 2.]
    result = dict(version=f'{task_id.lower()}-background-box-contacts-v1',
                  bodies=[name for name, _ in background], condim=3,
                  solref=[.02, 1.], solimp=[.9, .95, .001, .5, 2.],
                  scope='Non-target shelf boxes only; keep free joints and collision shapes',
                  protected_task_bodies=sorted(targets), global_solver_unchanged=True)
    profile['background_contacts'] = result
    return result
