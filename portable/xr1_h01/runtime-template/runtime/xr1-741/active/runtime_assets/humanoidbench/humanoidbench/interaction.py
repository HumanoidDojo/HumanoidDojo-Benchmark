"""Paused scene inspection controls; edits are not robot actions."""
import numpy as np
import mujoco

class Interaction:
    def __init__(self, env):
        self.env = env
        self.groups = {'doors': [], 'objects': []}
        m = env.model
        for item in env.catalog.get('openable', []):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, item['joint'])
            if j >= 0 and m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE) and m.jnt_limited[j]:
                self.groups['doors'].append((item['id'], j, int(m.jnt_bodyid[j])))
        for item in env.catalog.get('movable', []):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, item.get('body', item['id']))
            if b < 0: continue
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    self.groups['objects'].append((item['id'], j, b))
                    break
        self.mode = 'doors'
        self.index = 0
        self.undo = []

    @property
    def selected(self):
        entries = self.groups[self.mode]
        return entries[self.index % len(entries)] if entries else None

    def cycle(self, direction=1):
        self.index = (self.index + direction) % max(1, len(self.groups[self.mode]))

    def toggle(self):
        self.mode = 'objects' if self.mode == 'doors' else 'doors'
        self.index = 0

    def edit(self, key):
        item = self.selected
        if not item: return False
        m, d = self.env.model, self.env.data
        _, j, _ = item
        q, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        before = (d.qpos.copy(), d.qvel.copy())
        if self.mode == 'doors':
            if key not in ('O', 'P', '=', '-'):
                return False
            low, high = m.jnt_range[j]
            closed = np.clip(0., low, high)
            opened = high if abs(high - closed) >= abs(low - closed) else low
            if key == 'O': d.qpos[q] = opened
            elif key == 'P': d.qpos[q] = closed
            else:
                step = .02 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else np.deg2rad(5)
                d.qpos[q] = np.clip(d.qpos[q] + step * (1 if key == '=' else -1), low, high)
            d.qvel[v] = 0
        else:
            moves = {'J': (0,-.02), 'L': (0,.02), 'I': (1,.02), 'K': (1,-.02), 'U': (2,.02), 'N': (2,-.02)}
            if key in moves:
                axis, delta = moves[key]; d.qpos[q+axis] += delta
            elif key in ('Q', 'E'):
                angle = np.deg2rad(5) * (1 if key == 'Q' else -1)
                rot = np.array([np.cos(angle/2), 0., 0., np.sin(angle/2)])
                out = np.empty(4)
                mujoco.mju_mulQuat(out, rot, d.qpos[q+3:q+7].copy())
                d.qpos[q+3:q+7] = out / np.linalg.norm(out)
            else: return False
            d.qvel[v:v+6] = 0
        self.undo.append(before)
        self.undo = self.undo[-50:]
        mujoco.mj_forward(m, d)
        return True

    def revert(self):
        if not self.undo: return False
        qpos, qvel = self.undo.pop()
        self.env.data.qpos[:] = qpos
        self.env.data.qvel[:] = qvel
        mujoco.mj_forward(self.env.model, self.env.data)
        return True
