"""Numerical equivalence of filtered tactile sampling on real MuJoCo contacts."""
import json
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from check_dex3_taxels import place_probe, probe_model
from g1_tactile import LINKS, SimTactile
from g1_taxel_layout import taxels


def reference_links(sampler):
    """Unfiltered contact scan retained as the independent regression oracle."""
    force = np.zeros((16, 3)); normal = np.zeros(16); count = np.zeros(16, dtype=np.int32)
    wrench = np.zeros(6)
    for index in range(sampler.data.ncon):
        contact = sampler.data.contact[index]
        if contact.efc_address < 0:
            continue
        slots = [sampler.geom_slots.get(int(g)) for g in contact.geom]
        if all(s is None for s in slots):
            continue
        sampler.mj.mj_contactForce(sampler.model, sampler.data, index, wrench)
        world = contact.frame.reshape(3, 3).T @ wrench[:3]
        for slot, sign in zip(slots, (-1., 1.)):
            if slot is not None:
                force[slot] += sign * world
                normal[slot] += max(0., wrench[0])
                count[slot] += 1
    return force.ravel(), normal, count


def reference_taxels(sampler):
    force = np.zeros(66); valid = sampler.sites >= 0; unmapped = np.zeros(2)
    if sampler.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_SENSOR):
        return force, np.zeros(66, dtype=np.int32), unmapped
    wrench = np.zeros(6)
    for ci in range(sampler.data.ncon):
        contact = sampler.data.contact[ci]
        if contact.efc_address < 0:
            continue
        bodies = [int(sampler.model.geom_bodyid[g]) if g >= 0 else -1 for g in contact.geom]
        if not any(b in sampler.body_sides for b in bodies):
            continue
        sampler.mj.mj_contactForce(sampler.model, sampler.data, ci, wrench)
        for body, sign in zip(bodies, (1., -1.)):
            patches = sampler.by_body.get(body)
            if not patches:
                if body in sampler.body_sides and np.isfinite(wrench[0]):
                    unmapped[sampler.body_sides[body]] += max(0., float(wrench[0]))
                continue
            if not np.isfinite(wrench[0]):
                for patch in patches:
                    valid[patch['offset']:patch['offset'] + patch['size']] = False
                continue
            value = max(0., float(wrench[0]))
            rotation = sampler.data.xmat[body].reshape(3, 3).T
            point = rotation @ (contact.pos - sampler.data.xpos[body])
            normal = rotation @ (sign * contact.frame[:3])
            index = next((index for patch in patches
                          if (index := sampler.locate(patch, point, normal)) is not None), None)
            if index is not None and valid[index]:
                force[index] += value
            else:
                unmapped[patches[0]['side']] += value
    force[~valid] = 0.
    return force, valid.astype(np.int32), unmapped


def compare(sampler):
    before = [value.copy() for value in (sampler.data.qpos, sampler.data.qvel,
                                        sampler.data.qacc, sampler.data.ctrl)]
    links = reference_links(sampler)
    taxel_force, valid, unmapped = reference_taxels(sampler.taxels)
    packet = sampler.sample()
    for key, expected in zip(('force_world_N', 'normal_force_N', 'contact_count'), links):
        np.testing.assert_array_equal(packet[key], expected)
    np.testing.assert_array_equal(packet['taxel_normal_force_N'], taxel_force)
    np.testing.assert_array_equal(packet['taxel_valid'], valid)
    np.testing.assert_array_equal(sampler.taxels.last_unmapped_force_N, unmapped)
    for previous, current in zip(before, (sampler.data.qpos, sampler.data.qvel,
                                         sampler.data.qacc, sampler.data.ctrl)):
        np.testing.assert_array_equal(previous, current)
    return packet


def fixture():
    root, initial_model = probe_model('left')
    cell = next(cell for cell in taxels() if cell['side'] == 'left' and cell['patch'] == 'index_tip')
    initial_data = mujoco.MjData(initial_model)
    hit, normal = place_probe(initial_model, initial_data, cell)
    tangent = np.cross(normal, [0., 0., 1.]); tangent /= np.linalg.norm(tangent)
    second = np.cross(normal, tangent)
    center = hit + normal * .0015
    points = [center + .001 * tangent, center - .001 * tangent + .001 * second,
              center - .001 * tangent - .001 * second]
    world = root.find('worldbody')
    flex = ET.SubElement(world, 'flexcomp', name='cloth_contact', type='direct', dim='2',
                         point=' '.join(map(str, np.array(points).ravel())), element='0 1 2',
                         radius='.0025', mass='.01')
    ET.SubElement(flex, 'edge', equality='true')
    ET.SubElement(flex, 'contact', selfcollide='none', internal='false')
    # Unrelated load verifies that filtering rejects real solved contacts.
    for index in range(200):
        x = 10 + index * .2
        ET.SubElement(world, 'geom', name=f'junk_floor_{index}', type='box',
                      pos=f'{x} 0 0', size='.05 .05 .01', contype='2', conaffinity='2')
        body = ET.SubElement(world, 'body', name=f'junk_body_{index}', pos=f'{x} 0 .035')
        ET.SubElement(body, 'freejoint')
        ET.SubElement(body, 'geom', name=f'junk_ball_{index}', type='sphere', size='.03',
                      mass='.1', contype='2', conaffinity='2')
    # The final actual geom is a hand geom: geom=-1 must NOT alias this hand.
    for index, link in enumerate(LINKS):
        body = ET.SubElement(world, 'body', name=f'right_hand_{link}_link', pos=f'{index} 0 10')
        if link == 'palm':
            ET.SubElement(body, 'freejoint', name='other_palm_joint')
        ET.SubElement(body, 'geom', name=f'right_hand_{link}_link_collision_0',
                      type='sphere', size='.01', contype='1', conaffinity='1')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    place_probe(model, data, cell)
    for geom in range(model.ngeom):
        if model.geom(geom).name.startswith('junk_'):
            model.geom_contype[geom] = model.geom_conaffinity[geom] = 2
    mujoco.mj_forward(model, data)
    return model, data, cell, hit, normal


def main():
    model, data, cell, hit, normal = fixture()
    sampler = SimTactile(model, data)
    hand_flex = [ci for ci in range(data.ncon) if data.contact[ci].efc_address >= 0
                 and -1 in data.contact[ci].geom
                 and any(int(g) in sampler.geom_slots for g in data.contact[ci].geom)]
    assert hand_flex, 'Fixture must exercise solved hand-flex contacts with geom=-1'
    packet = compare(sampler)
    assert packet['taxel_normal_force_N'][cell['index']] > 0
    assert not any(packet['normal_force_N'][8:]), 'Flex sentinel aliased the final right-hand geom'
    cases = ['rigid_and_flex_hand_contacts', 'many_unrelated_contacts', 'missing_right_taxel_sites']
    # A second hand without taxel sites must still receive link forces and
    # contribute its normal force to the unmapped counter, once per hand.
    palm = model.body('right_hand_palm_link').id
    palm_geom = model.geom('right_hand_palm_link_collision_0').id
    palm_qpos = model.jnt_qposadr[model.joint('other_palm_joint').id]
    palm_position = data.qpos[palm_qpos:palm_qpos + 3].copy()
    data.qpos[palm_qpos:palm_qpos + 3] = hit + normal * .0096
    model.geom_contype[palm_geom] = model.geom_conaffinity[palm_geom] = 1
    mujoco.mj_forward(model, data)
    both_hands = compare(sampler)
    assert both_hands['normal_force_N'][8] > 0
    assert sampler.taxels.last_unmapped_force_N[1] > 0
    cases.append('hand_hand_contact_and_unmapped_force')
    data.qpos[palm_qpos:palm_qpos + 3] = palm_position
    model.geom_contype[palm_geom] = model.geom_conaffinity[palm_geom] = 0
    mujoco.mj_forward(model, data)
    # Unsolved contacts and malformed force values preserve the exact previous
    # count / valid-mask behavior, including an unmapped hand-side force.
    ci = hand_flex[0]
    address = data.contact[ci].efc_address
    data.contact[ci].efc_address = -1
    compare(sampler)
    data.contact[ci].efc_address = address
    cases.append('inactive_constraint')
    original_mj = sampler.taxels.mj
    def invalid_force(model, data, index, wrench):
        mujoco.mj_contactForce(model, data, index, wrench)
        if index == ci:
            wrench[0] = np.nan
    sampler.taxels.mj = SimpleNamespace(mj_contactForce=invalid_force, mjtDisableBit=mujoco.mjtDisableBit)
    invalid = compare(sampler)
    assert sum(invalid['taxel_valid']) < sum(packet['taxel_valid'])
    sampler.taxels.mj = original_mj
    cases.append('nonfinite_taxel_force')
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
    disabled = compare(sampler)
    assert not any(disabled['taxel_valid']) and any(disabled['normal_force_N'])
    model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
    cases.append('sensor_disabled_links_still_sampled')
    samples = 200
    start = time.perf_counter()
    for _ in range(samples):
        reference_links(sampler); reference_taxels(sampler.taxels)
    original_ms = (time.perf_counter() - start) * 1000 / samples
    start = time.perf_counter()
    for _ in range(samples):
        sampler.sample()
    optimized_ms = (time.perf_counter() - start) * 1000 / samples
    contacts = data.ncon
    model.geom_contype[:] = model.geom_conaffinity[:] = 0
    model.flex_contype[:] = model.flex_conaffinity[:] = 0
    mujoco.mj_forward(model, data)
    assert data.ncon == 0
    compare(sampler)
    cases.append('zero_contacts')
    print(json.dumps({'status': 'passed', 'cases': cases, 'contacts': contacts,
                      'hand_flex_contacts': len(hand_flex), 'samples': samples,
                      'original_scan_ms': original_ms, 'filtered_packet_ms': optimized_ms}, indent=2))


if __name__ == '__main__':
    main()
