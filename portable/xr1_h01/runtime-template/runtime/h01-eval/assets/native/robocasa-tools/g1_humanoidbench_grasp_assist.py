"""Optional, explicitly labelled contact-triggered cup grasp assistance.

An inactive MuJoCo weld captures the current wrist/cup transform after grasp
contact. It never teleports the cup. Opening the hand releases the constraint.
"""
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def configuration(task):
    value = (task or {}).get('grasp_assist', {})
    if not value.get('enabled', False):
        return None
    result = dict(object=value['object'], close_threshold_rad=.35,
                  open_threshold_rad=.12, contact_dwell_s=.04,
                  release_cooldown_s=.25)
    result.update(value)
    result.setdefault('open_finger_threshold_rad', max(.20, result['open_threshold_rad']))
    for key in ('close_threshold_rad', 'open_threshold_rad', 'contact_dwell_s', 'release_cooldown_s', 'open_finger_threshold_rad'):
        if not np.isfinite(result[key]) or result[key] < 0:
            raise ValueError('Invalid grasp assist parameter: '+key)
    if max(result['open_threshold_rad'], result['open_finger_threshold_rad']) >= result['close_threshold_rad']:
        raise ValueError('Grasp assist requires distinct opening/closing thresholds')
    return result


def add_constraints(root, task):
    config = configuration(task)
    if config is None:
        return
    target = config['object']
    if root.find(f'.//body[@name="{target}"]') is None:
        raise ValueError('Missing grasp assist object: '+target)
    equality = root.find('equality')
    if equality is None:
        equality = ET.SubElement(root, 'equality')
    for side in ('left', 'right'):
        wrist = f'g1_{side}_wrist_yaw_link'
        if root.find(f'.//body[@name="{wrist}"]') is None:
            raise ValueError('Missing grasp assist wrist: '+wrist)
        ET.SubElement(equality, 'weld', name=f'hb_grasp_assist_{side}',
                      body1=wrist, body2=target, active='false',
                      relpose='0 0 0 1 0 0 0', solref='.004 1',
                      solimp='.99 .999 .001', torquescale='.1')


class GraspAssist:
    def __init__(self, env):
        self.env, self.model, self.data = env, env.model, env.data
        self.config = configuration(env.task)
        self.enabled = self.config is not None
        self.owner = None
        self.pending = [0., 0.]
        self.last_time = float(self.data.time)
        self.ready_at = -float('inf')
        self.attachments = self.releases = 0
        self.events = []
        if not self.enabled:
            return
        m = self.model
        self.target = m.body(self.config['object']).id
        self.wrists = [m.body(f'g1_{side}_wrist_yaw_link').id for side in ('left', 'right')]
        self.welds = [m.equality(f'hb_grasp_assist_{side}').id for side in ('left', 'right')]
        self.contact_parts = {}
        for g in range(m.ngeom):
            body = m.body(int(m.geom_bodyid[g])).name
            mesh = m.mesh(int(m.geom_dataid[g])).name if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else ''
            for side, label in enumerate(('left', 'right')):
                match = re.match(f'g1_{label}_hand_(thumb|index|middle)_', body)
                if match:
                    self.contact_parts[g] = (side, match.group(1))
                elif body == f'g1_{label}_wrist_yaw_link' and '_hand_palm_' in mesh:
                    self.contact_parts[g] = (side, 'palm')
        self.reset()

    def reset(self):
        if self.enabled:
            self.data.eq_active[self.welds] = False
        self.owner = None
        self.pending = [0., 0.]
        self.last_time = float(self.data.time)
        self.ready_at = -float('inf')

    def _event(self, kind, side, reason):
        self.events.append(dict(event=kind, hand=('left', 'right')[side],
                                sim_time_s=float(self.data.time), reason=reason))
        self.events = self.events[-32:]

    def _attach(self, side):
        m, d = self.model, self.data
        wrist, eq = self.wrists[side], self.welds[side]
        inverse = d.xquat[wrist].copy()
        inverse[1:] *= -1
        relative = np.empty(4)
        mujoco.mju_mulQuat(relative, inverse, d.xquat[self.target])
        # Body2 anchor is its origin; capture body2 pose in body1's frame.
        m.eq_data[eq, :3] = 0
        m.eq_data[eq, 3:6] = d.xmat[wrist].reshape(3, 3).T @ (d.xpos[self.target]-d.xpos[wrist])
        m.eq_data[eq, 6:10] = relative
        d.eq_active[self.welds] = False
        d.eq_active[eq] = True
        self.owner = side
        self.pending = [0., 0.]
        self.attachments += 1
        self._event('attach', side, 'closed hand and sustained multi-part contact')

    def _release(self, reason):
        side = self.owner
        self.data.eq_active[self.welds] = False
        self.owner = None
        self.pending = [0., 0.]
        self.ready_at = float(self.data.time)+self.config['release_cooldown_s']
        self.releases += 1
        self._event('release', side, reason)

    def update(self, hand_targets, hand_ages):
        if not self.enabled:
            return
        d, m = self.data, self.model
        now = float(d.time)
        if now < self.last_time-1e-9:
            self.reset()
        elapsed = min(float(m.opt.timestep), max(0., now-self.last_time))
        self.last_time = now
        if self.owner is not None and not d.eq_active[self.welds[self.owner]]:
            # mj_resetData also deactivates the initially inactive welds.
            self.reset()
            elapsed = 0.
        # Thumb opposition is excluded: flexion commands express grip intent.
        targets = np.abs(np.asarray(hand_targets).reshape(2, 7))
        closure = np.mean(targets[:, 1:], axis=1)
        # DEX3 thumb can remain opposed/bent with an open palm. Do not let
        # those two thumb joints keep a weld alive after fingers are opened.
        finger_closure = np.mean(targets[:, 3:7], axis=1)
        fresh = np.asarray(hand_ages) <= .5
        if self.owner is not None:
            if not fresh[self.owner]:
                self._release('hand command stale')
            elif (closure[self.owner] <= self.config['open_threshold_rad']
                  or finger_closure[self.owner] <= self.config['open_finger_threshold_rad']):
                self._release('open hand commanded')
            return
        if now < self.ready_at:
            return
        parts = [set(), set()]
        for contact in d.contact:
            if contact.dist > .001:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            hand_geom = b if int(m.geom_bodyid[a]) == self.target else a if int(m.geom_bodyid[b]) == self.target else None
            if hand_geom in self.contact_parts:
                side, part = self.contact_parts[hand_geom]
                parts[side].add(part)
        for side in range(2):
            eligible = (fresh[side] and closure[side] >= self.config['close_threshold_rad']
                        and finger_closure[side] >= self.config['close_threshold_rad']
                        and len(parts[side]) >= 2)
            self.pending[side] = self.pending[side]+elapsed if eligible else 0.
            if eligible and self.pending[side]+1e-10 >= self.config['contact_dwell_s']:
                self._attach(side)
                break

    def diagnostics(self):
        return dict(enabled=self.enabled, mode='assisted_grasp_weld' if self.enabled else 'unassisted',
                    object=self.config['object'] if self.enabled else None,
                    attached_hand=None if self.owner is None else ('left', 'right')[self.owner],
                    attachments=self.attachments, releases=self.releases, recent_events=self.events)
