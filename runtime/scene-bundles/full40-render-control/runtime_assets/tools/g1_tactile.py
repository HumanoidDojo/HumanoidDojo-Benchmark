"""Dex3 tactile schema and read-only MuJoCo contact sampling (no transport deps)."""
import time
import numpy as np
from g1_taxel_layout import load_layout, patch_frame, taxels

SIDES = ('left', 'right')
LINKS = ('palm', 'thumb_0', 'thumb_1', 'thumb_2', 'index_0', 'index_1', 'middle_0', 'middle_1')
PREFIX = 'observation.tactile.'
VERSION = 2


def tactile_features(capacity=16):
    """Flattened arrays are portable across the installed LeRobot versions."""
    spec = {
        'source': ('int32', 1),  # 0 unavailable, 1 MuJoCo, 2 Dex3 DDS
        'valid': ('int32', 2),
        'source_unix_s': ('float64', 2),
        'age_s': ('float64', 2),
        'sim_time_s': ('float64', 1),
        'sequence': ('int64', 2),
        'sim_force_world_N': ('float32', 48),
        'sim_normal_force_N': ('float32', 16),
        'sim_contact_count': ('int32', 16),
        'sim_link_valid': ('int32', 16),
        'sim_taxel_normal_force_N': ('float32', 66),
        'sim_taxel_valid': ('int32', 66),
        'sensor_count': ('int32', 2),
        'pressure_raw': ('float32', 2 * capacity * 12),
        'temperature_raw': ('float32', 2 * capacity * 12),
        'sensor_present': ('int32', 2 * capacity),
        'sensor_finite': ('int32', 2 * capacity),
        'lost_raw': ('int64', 2 * capacity),
        'reserve_raw': ('int64', 2 * capacity),
    }
    return {PREFIX + k: {'dtype': dtype, 'shape': (size,), 'names': None}
            for k, (dtype, size) in spec.items()}


def tactile_metadata(capacity=16):
    return {
        'schema_version': VERSION, 'hand_order': list(SIDES),
        'sim_link_order': list(LINKS), 'real_sensor_capacity_per_hand': capacity,
        'real_channel_order': 'DDS press_sensor_state sequence index, then array index 0..11',
        'source_codes': {'0': 'unavailable', '1': 'mujoco_contact', '2': 'dex3_dds'},
        'sim_force_units': 'N', 'sim_force_frame': 'world; force acting ON each hand link',
        'sim_normal_force': 'sum of nonnegative normal magnitudes over contacts on each link',
        'sim_sampling': 'last physics contact solution at the end of each 50 Hz control step; not peak or impulse',
        'sim_contact_scope': 'hand contacts within run contact_information_scope; camera_task retains task-object contacts outside camera frusta; valid masks mark incomplete totals',
        'sim_taxel_layout': {**load_layout(), 'taxels': taxels()},
        'sim_taxel_semantics': 'mj_contactForce normal N assigned once by body-local contact position to continuous tactile surface bins; outward contact normal rejects the back side; not native touch sensordata, elastic skin, calibrated pressure, shear or temperature; layout_id must match',
        'real_units': 'raw SDK values; pressure/temperature calibration and physical sensor mapping unverified',
        'timestamp_semantics': 'Unix seconds at simulation sample / DDS callback reception; not hardware acquisition time',
        'alignment': 'latest source sample at or before collector robot-state receive time; max age enforced',
        'missing': 'zero-filled payload MUST be read with valid/present/finite masks; age=-1 means absent',
        'lost_raw': 'uninterpreted SDK uint32; preserved without assuming counter/bitmask semantics',
    }


class SimTactile:
    """Observe collision forces without changing model, state, or controls."""
    def __init__(self, model, data, *, collision_mesh_prefix=None, contact_visibility=None):
        import mujoco
        self.mj = mujoco
        self.model, self.data = model, data
        self.contact_visibility = contact_visibility
        self.geom_slots = {}
        for geom in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ''
            # Blender-exported humanoidbench keeps mesh names but unnamed
            # geoms. Opt in explicitly; skip visual and wrist shell meshes.
            if collision_mesh_prefix is not None:
                if not model.geom_contype[geom]:
                    continue
                mesh = (model.mesh(int(model.geom_dataid[geom])).name
                        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
                        else model.body(int(model.geom_bodyid[geom])).name)
                name = (mesh+'_collision_0') if mesh.startswith(collision_mesh_prefix) else ''
            for side_idx, side in enumerate(SIDES):
                for link_idx, link in enumerate(LINKS):
                    if name.endswith(f'{side}_hand_{link}_link_collision_0'):
                        slot = side_idx * len(LINKS) + link_idx
                        if slot in self.geom_slots.values():
                            raise ValueError(f'Ambiguous Dex3 collision geometry: {name}')
                        self.geom_slots[geom] = slot
        if len(self.geom_slots) != 16:
            raise ValueError(f'Expected 16 Dex3 link collision geoms, found {len(self.geom_slots)}')
        # MuJoCo represents a flex side of a contact with geom=-1. The last
        # entry is an explicit sentinel, so that side never aliases the last
        # actual geometry and a hand on the opposite side is still retained.
        self.slot_by_geom = np.full(model.ngeom + 1, -1, dtype=np.int32)
        for geom, slot in self.geom_slots.items():
            self.slot_by_geom[geom] = slot
        self.sequence = 0
        self.taxels = SimTaxels(model, data, virtual_mounts=collision_mesh_prefix == 'g1_',
                                contact_visibility=contact_visibility)

    def sample(self):
        force = np.zeros((16, 3)); normal = np.zeros(16); count = np.zeros(16, dtype=np.int32)
        wrench = np.zeros(6)
        contact_slots = self.slot_by_geom[self.data.contact.geom]
        selected = np.flatnonzero((self.data.contact.efc_address >= 0)
                                  & np.any(contact_slots >= 0, axis=1))
        link_valid = np.ones(16, dtype=np.int32)
        if self.contact_visibility is not None and len(selected):
            from g1_contact_visibility import contact_mask
            visible = np.asarray(contact_mask(self.contact_visibility,
                                             self.data, selected), dtype=bool)
            if visible.shape != selected.shape:
                raise ValueError('Contact visibility must return one mask value per contact')
            excluded_slots = contact_slots[selected[~visible]].ravel()
            link_valid[excluded_slots[excluded_slots >= 0]] = 0
            selected = selected[visible]
        for index in selected:
            contact = self.data.contact[int(index)]
            slots = contact_slots[index]
            self.mj.mj_contactForce(self.model, self.data, index, wrench)
            # Contact frame axes are rows. MuJoCo's force acts on geom[1].
            world = contact.frame.reshape(3, 3).T @ wrench[:3]
            for slot, sign in zip(slots, (-1., 1.)):
                if slot >= 0:
                    force[slot] += sign * world
                    normal[slot] += max(0., wrench[0])
                    count[slot] += 1
        # A partially observed link has unknown total force, not zero contact.
        force[link_valid == 0] = 0.
        normal[link_valid == 0] = 0.
        count[link_valid == 0] = 0
        self.sequence += 1
        taxel_force, taxel_valid = self.taxels.sample()
        packet = {'version': VERSION, 'source': 'mujoco_contact',
                'source_unix_s': time.time(), 'sim_time_s': float(self.data.time),
                'sequence': self.sequence, 'force_world_N': force.ravel().tolist(),
                'normal_force_N': normal.tolist(), 'contact_count': count.tolist(),
                'taxel_layout_id': self.taxels.layout_id,
                'taxel_normal_force_N': taxel_force.tolist(), 'taxel_valid': taxel_valid.tolist()}
        if self.contact_visibility is not None:
            packet['link_valid'] = link_valid.tolist()
        return packet


class SimTaxels:
    """Spatially bin actual contacts on the curved finger surface, read-only.

    Each contact goes to at most one taxel per link. Sites only mark the layout;
    their thin display volume must not decide whether a contact was sensed.
    """
    def __init__(self, model, data, *, virtual_mounts=False, contact_visibility=None):
        import mujoco
        self.mj = mujoco
        self.model, self.data = model, data
        self.contact_visibility = contact_visibility
        self.layout_id = load_layout()['layout_id']
        self.cells = taxels()
        self.sites = np.full(66, -1, dtype=int)
        self.virtual_bodies = np.full(66, -1, dtype=int)
        self.virtual_positions = np.zeros((66, 3))
        self.virtual_rotations = np.zeros((66, 3, 3))
        self.mount_frames = {}
        names = [model.site(i).name for i in range(model.nsite)]
        for i, cell in enumerate(self.cells):
            matches = [j for j, name in enumerate(names)
                       if name == cell['site'] or name.endswith('_' + cell['site'])]
            if not matches:
                if virtual_mounts:
                    side, link = cell['side'], cell['body'].split('_hand_')[1].removesuffix('_link')
                    body, rotation, translation = self._virtual_frame(side, link)
                    self.virtual_bodies[i] = body
                    self.virtual_positions[i] = rotation@np.array(cell['pos_m'])+translation
                    u, v = np.array(cell['xyaxes']).reshape(2, 3)
                    self.virtual_rotations[i] = rotation@np.column_stack([u, v, np.cross(u, v)])
                continue
            if len(matches) != 1:
                raise ValueError(f'Ambiguous taxel {cell["sensor"]}')
            sid = matches[0]
            if not np.allclose(model.site_pos[sid], cell['pos_m'], rtol=0, atol=1e-7):
                raise ValueError('Dex3 tactile layout and model differ; regenerate XML with g1_taxel_layout.py and restart simulation')
            self.sites[i] = sid
        self.valid = (self.sites >= 0) | (self.virtual_bodies >= 0)
        self.by_body = {}
        self.body_sides = {body: side_index for body in range(model.nbody)
                           for side_index, side in enumerate(SIDES)
                           if any(model.body(body).name.endswith(f'{side}_hand_{link}_link') for link in LINKS)}
        offset = 0
        for side_index, side in enumerate(SIDES):
            for patch in load_layout()['patches']:
                size = int(np.prod(patch['shape']))
                sites = self.sites[offset:offset+size]
                present = sites[sites >= 0]
                if len(present):
                    body = int(model.site_bodyid[present[0]])
                    if not np.all(model.site_bodyid[present] == body):
                        raise ValueError(f'Tactile patch spans several bodies: {patch["name"]}')
                    center, u, v, normal = patch_frame(patch, side)
                    self.by_body.setdefault(body, []).append(dict(
                        side=side_index, offset=offset, size=size, center=np.array(center),
                        axes=np.array([u, v, normal]), shape=np.array(patch['shape']),
                        pitch=np.array(patch['pitch_m']), normal_bounds=patch['normal_bounds_m'],
                        normal_min=patch['normal_min_cosine']))
                elif virtual_mounts and self.valid[offset:offset+size].all():
                    body, rotation, translation = self._virtual_frame(side, patch['link'])
                    self.body_sides[body] = side_index
                    center, u, v, normal = patch_frame(patch, side)
                    self.by_body.setdefault(body, []).append(dict(
                        side=side_index, offset=offset, size=size, center=rotation@np.array(center)+translation,
                        axes=np.array([rotation@u, rotation@v, rotation@normal]), shape=np.array(patch['shape']),
                        pitch=np.array(patch['pitch_m']), normal_bounds=patch['normal_bounds_m'],
                        normal_min=patch['normal_min_cosine']))
                offset += size
        self.last_unmapped_force_N = np.zeros(2)
        self.body_by_geom = np.r_[np.asarray(model.geom_bodyid), -1]
        self.is_hand_geom = np.r_[np.isin(model.geom_bodyid, list(self.body_sides)), False]

    def _virtual_frame(self, side, link):
        key = (side, link)
        if key in self.mount_frames:
            return self.mount_frames[key]
        m = self.model
        if link != 'palm':
            result = (m.body(f'g1_{side}_hand_{link}_link').id, np.eye(3), np.zeros(3))
        else:
            # The imported model attaches the palm mesh directly to the wrist.
            # Undo MuJoCo mesh centering to recover the original CAD frame.
            matches = [g for g in range(m.ngeom) if m.geom_type[g] == self.mj.mjtGeom.mjGEOM_MESH
                       and m.mesh(int(m.geom_dataid[g])).name == f'g1_{side}_hand_palm_link']
            if not matches:
                raise ValueError(f'Missing {side} Dex3-1 palm mesh for virtual taxels')
            g = matches[0]
            mesh = int(m.geom_dataid[g])
            rg, rm = np.empty(9), np.empty(9)
            self.mj.mju_quat2Mat(rg, m.geom_quat[g])
            self.mj.mju_quat2Mat(rm, m.mesh_quat[mesh])
            rotation = rg.reshape(3, 3)@rm.reshape(3, 3).T
            result = (int(m.geom_bodyid[g]), rotation, m.geom_pos[g]-rotation@m.mesh_pos[mesh])
        self.mount_frames[key] = result
        return result

    def display_pose(self, index):
        sid = self.sites[index]
        if sid >= 0:
            return self.data.site_xpos[sid].copy(), self.data.site_xmat[sid].reshape(3, 3).copy(), self.model.site_size[sid].copy()
        body = self.virtual_bodies[index]
        if body < 0:
            raise ValueError('Taxel has no valid mount')
        rotation = self.data.xmat[body].reshape(3, 3)
        return (self.data.xpos[body]+rotation@self.virtual_positions[index],
                rotation@self.virtual_rotations[index], np.array(self.cells[index]['half_size_m']))

    @staticmethod
    def locate(patch, point, outward_normal):
        p = patch['axes'] @ (point - patch['center'])
        if (np.dot(patch['axes'][2], outward_normal) < patch['normal_min']
                or not patch['normal_bounds'][0] <= p[2] <= patch['normal_bounds'][1]):
            return None
        grid = p[:2] / patch['pitch'] + patch['shape']/2
        if np.any(grid < -1e-7) or np.any(grid > patch['shape']+1e-7):
            return None
        # Half-open bins, including the final outer edge: no holes or double
        # counting at the exact centerline and shared row / column boundaries.
        row, col = np.minimum(np.maximum(np.floor(grid).astype(int), 0), patch['shape']-1)
        return patch['offset'] + int(row*patch['shape'][1] + col)

    def sample(self):
        force = np.zeros(66)
        valid = self.valid.copy()
        self.last_unmapped_force_N[:] = 0
        if self.model.opt.disableflags & int(self.mj.mjtDisableBit.mjDSBL_SENSOR):
            return force, np.zeros(66, dtype=np.int32)
        wrench = np.zeros(6)
        selected = np.flatnonzero((self.data.contact.efc_address >= 0)
                                  & np.any(self.is_hand_geom[self.data.contact.geom], axis=1))
        if self.contact_visibility is not None and len(selected):
            from g1_contact_visibility import contact_mask
            visible = np.asarray(contact_mask(self.contact_visibility,
                                             self.data, selected), dtype=bool)
            if visible.shape != selected.shape:
                raise ValueError('Contact visibility must return one mask value per contact')
            # An excluded contact may fall on any taxel of its hand link.
            # Mask the whole affected body rather than inventing a zero force.
            excluded_bodies = np.unique(self.body_by_geom[
                self.data.contact.geom[selected[~visible]]])
            for body in excluded_bodies:
                for patch in self.by_body.get(body, ()):
                    valid[patch['offset']:patch['offset']+patch['size']] = False
            selected = selected[visible]
        for ci in selected:
            contact = self.data.contact[int(ci)]
            bodies = self.body_by_geom[contact.geom]
            self.mj.mj_contactForce(self.model, self.data, ci, wrench)
            for body, sign in zip(bodies, (1., -1.)):
                patches = self.by_body.get(body)
                if not patches:
                    if body in self.body_sides and np.isfinite(wrench[0]):
                        self.last_unmapped_force_N[self.body_sides[body]] += max(0.,float(wrench[0]))
                    continue
                if not np.isfinite(wrench[0]):
                    for patch in patches:
                        valid[patch['offset']:patch['offset']+patch['size']] = False
                    continue
                value = max(0., float(wrench[0]))
                rotation = self.data.xmat[body].reshape(3, 3).T
                point = rotation @ (contact.pos - self.data.xpos[body])
                normal = rotation @ (sign * contact.frame[:3])
                index = next((index for patch in patches
                              if (index := self.locate(patch, point, normal)) is not None), None)
                if index is not None and valid[index]:
                    force[index] += value
                else:
                    self.last_unmapped_force_N[patches[0]['side']] += value
        force[~valid] = 0.
        return force, valid.astype(np.int32)


def hand_state_packet(side, msg, sequence, timestamp=None):
    """Lossless SDK pressure fields. Never infer taxel-to-finger mappings."""
    return {'version': VERSION, 'source': 'dex3_dds', 'side': side,
            'source_unix_s': time.time() if timestamp is None else timestamp,
            'sequence': sequence,
            'sensors': [{'pressure': list(s.pressure), 'temperature': list(s.temperature),
                         'lost': int(s.lost), 'reserve': int(s.reserve)}
                        for s in msg.press_sensor_state]}


def tactile_frame(packets, target_unix_s, source, capacity=16, max_age=.1):
    """Encode causal samples. Stale data are masked, never reused as fresh zero force."""
    features = tactile_features(capacity)
    out = {key: np.zeros(spec['shape'], dtype=spec['dtype']) for key, spec in features.items()}
    def a(key): return out[PREFIX + key]
    a('age_s')[:] = -1
    a('sim_time_s')[:] = -1
    candidates = [p for p in packets if p.get('version') in (1, VERSION) and p.get('source') == source
                  and p['source_unix_s'] <= target_unix_s]
    for side_idx, side in enumerate(SIDES):
        available = [p for p in candidates if source == 'mujoco_contact' or p['side'] == side]
        if not available:
            continue
        p = max(available, key=lambda x: x['source_unix_s'])
        age = target_unix_s - p['source_unix_s']
        a('source')[0] = 1 if source == 'mujoco_contact' else 2
        a('age_s')[side_idx] = age
        a('source_unix_s')[side_idx] = p['source_unix_s']
        a('sequence')[side_idx] = p['sequence']
        if source == 'mujoco_contact':
            a('sim_time_s')[0] = p['sim_time_s']
            values = [np.asarray(p[k]) for k in ('force_world_N', 'normal_force_N', 'contact_count')]
            if [v.size for v in values] != [48, 16, 16] or not all(np.isfinite(v).all() for v in values):
                raise ValueError('Malformed simulation tactile packet')
            if age > max_age:
                continue
            link_valid = np.asarray(p.get('link_valid', np.ones(16, dtype=np.int32)))
            if link_valid.shape != (16,) or not np.isin(link_valid, (0, 1)).all():
                raise ValueError('Malformed simulation tactile link-valid mask')
            a('valid')[side_idx] = 1
            s = slice(side_idx * 8, (side_idx + 1) * 8)
            a('sim_force_world_N').reshape(16, 3)[s] = values[0].reshape(16, 3)[s] * link_valid[s, None]
            a('sim_normal_force_N')[s] = values[1][s] * link_valid[s]
            a('sim_contact_count')[s] = values[2][s] * link_valid[s]
            a('sim_link_valid')[s] = link_valid[s]
            if p.get('taxel_layout_id') == load_layout()['layout_id']:
                tf = np.asarray(p.get('taxel_normal_force_N', []))
                tv = np.asarray(p.get('taxel_valid', []))
                if tf.shape != (66,) or tv.shape != (66,) or not np.isfinite(tf).all() or np.any(tf < 0) or not np.isin(tv, (0, 1)).all():
                    raise ValueError('Malformed simulation taxel packet')
                ts = slice(side_idx * 33, (side_idx + 1) * 33)
                a('sim_taxel_valid')[ts] = tv[ts]
                a('sim_taxel_normal_force_N')[ts] = tf[ts] * tv[ts]
        else:
            sensors = p['sensors']
            if len(sensors) > capacity:
                raise ValueError(f'Dex3 returned {len(sensors)} sensors; increase --sensor-capacity (currently {capacity})')
            a('sensor_count')[side_idx] = len(sensors)
            if age > max_age:
                continue
            a('valid')[side_idx] = int(bool(sensors))
            for index, sensor in enumerate(sensors):
                slot = side_idx * capacity + index
                pressure, temperature = np.asarray(sensor['pressure']), np.asarray(sensor['temperature'])
                if pressure.shape != (12,) or temperature.shape != (12,):
                    raise ValueError('Expected 12 pressure and temperature channels per DDS sensor')
                finite = np.isfinite(pressure).all() and np.isfinite(temperature).all()
                a('sensor_present')[slot] = 1
                a('sensor_finite')[slot] = int(finite)
                a('pressure_raw').reshape(-1, 12)[slot] = np.nan_to_num(pressure, nan=0., posinf=0., neginf=0.)
                a('temperature_raw').reshape(-1, 12)[slot] = np.nan_to_num(temperature, nan=0., posinf=0., neginf=0.)
                a('lost_raw')[slot] = sensor['lost']
                a('reserve_raw')[slot] = sensor['reserve']
    return out
