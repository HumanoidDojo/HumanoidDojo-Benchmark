"""CPU coverage/contact regression for H07's actual washer geometry."""
from pathlib import Path
import copy
import json
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from g1_humanoidbench_h07_washer import configure_task, apply_mujoco, OPENING_RADIUS

SOURCE = Path('/home/wbc/projects/humanoidbench/scenes/reference_apartment/scene_g1.xml')


def isolated_source():
    source = ET.parse(SOURCE).getroot()
    root = ET.Element('mujoco')
    ET.SubElement(root, 'compiler', angle='degree', autolimits='true')
    ET.SubElement(root, 'option', timestep='.002', gravity='0 0 0', integrator='implicitfast',
                  iterations='80', cone='elliptic')
    root.append(copy.deepcopy(source.find('default')))
    asset = ET.SubElement(root, 'asset')
    washer = copy.deepcopy(source.find('.//body[@name="washer"]'))
    meshes = {g.get('mesh') for g in washer.iter('geom') if g.get('mesh')}
    for mesh in source.findall('asset/mesh'):
        if mesh.get('name') in meshes:
            node = copy.deepcopy(mesh)
            if node.get('file'):
                node.set('file', str((SOURCE.parent/node.get('file')).resolve()))
            asset.append(node)
    for geom in washer.iter('geom'):
        geom.attrib.pop('material', None)
    world = ET.SubElement(root, 'worldbody')
    world.append(washer)
    probe = ET.SubElement(world, 'body', name='probe', pos='3 4.06 .72')
    ET.SubElement(probe, 'freejoint')
    ET.SubElement(probe, 'geom', type='sphere', size='.008', mass='1',
                  solref='.004 1', priority='2')
    contact = ET.SubElement(root, 'contact')
    ET.SubElement(contact, 'exclude', body1='washer', body2='washer_door_0')
    return root


def model(root):
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def ray_front(m, d, x, z, visual):
    group, alpha = m.geom_group.copy(), m.geom_rgba[:, 3].copy()
    try:
        m.geom_group[:] = 0
        for g in range(m.ngeom):
            if visual:
                selected = m.geom(g).name == 'reference_apartment_visual_233'
            else:
                selected = (m.body(int(m.geom_bodyid[g])).name == 'washer'
                            and bool(m.geom_contype[g] or m.geom_conaffinity[g]))
            if selected:
                m.geom_group[g] = 1
                # mj_ray skips fully transparent geometry, including proxies.
                m.geom_rgba[g, 3] = 1.
        mask = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
        gid = np.empty(1, dtype=np.int32)
        distance = mujoco.mj_ray(m, d, np.array([x, 4., z]), np.array([0., 1., 0.]), mask, 1, -1, gid)
        return 4.+float(distance) if distance >= 0 else None
    finally:
        m.geom_group[:] = group
        m.geom_rgba[:, 3] = alpha


def push_probe(root, x, z):
    m, d = model(root)
    b = m.body('probe').id
    j = int(m.body_jntadr[b])
    q, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
    d.qpos[q:q+3] = [x, 4.06, z]
    d.qvel[v+1] = .25
    d.xfrc_applied[b, 1] = 2.
    maximum = 4.06
    contacts = []
    for _ in range(350):
        mujoco.mj_step(m, d)
        maximum = max(maximum, float(d.qpos[q+1]))
        for c in d.contact:
            if min(c.geom1, c.geom2) < 0:
                continue
            names = [m.body(int(m.geom_bodyid[g])).name for g in (c.geom1, c.geom2)]
            if set(names) == {'washer', 'probe'}:
                contacts.append(float(c.dist))
    assert np.isfinite(d.qpos).all()
    return dict(max_probe_center_y_m=maximum, washer_contact_steps=len(contacts),
                max_contact_depth_m=max([0.]+[-v for v in contacts]))


def main():
    original = isolated_source()
    fixed = copy.deepcopy(original)
    task = dict(id='H07', objects=['washer_door_0'])
    configure_task('reference_apartment', task)
    apply_mujoco(fixed, task)
    old_m, old_d = model(original)
    m, d = model(fixed)
    assert (old_m.nq, old_m.nv, old_m.nbody) == (m.nq, m.nv, m.nbody)
    np.testing.assert_array_equal(old_m.jnt_range, m.jnt_range)
    np.testing.assert_array_equal(old_m.body_mass, m.body_mass)
    # No visual geom or source mesh reference may change.
    for geom in original.findall('.//geom'):
        if geom.get('contype') == '0':
            found = fixed.find(f'.//geom[@name="{geom.get("name")}"]')
            assert ET.tostring(geom) == ET.tostring(found)
    missed_before = missed_after = measured = 0
    for x in np.linspace(2.68, 3.32, 33):
        for z in np.linspace(.05, .87, 42):
            if np.hypot(x-3., z-.455) < OPENING_RADIUS+.003:
                continue
            visual = ray_front(old_m, old_d, float(x), float(z), True)
            if visual is None or visual > 4.2:
                continue
            before = ray_front(old_m, old_d, float(x), float(z), False)
            after = ray_front(m, d, float(x), float(z), False)
            measured += 1
            missed_before += before is None or before-visual > .03
            missed_after += after is None or after-visual > .03
    assert missed_before > 100 and missed_after == 0, (missed_before, missed_after)
    for radius in (0., .10, .20, .204):
        for angle in np.linspace(0, 2*np.pi, 32, endpoint=False):
            y = ray_front(m, d, 3.+radius*np.cos(angle), .455+radius*np.sin(angle), False)
            assert y is None or y > 4.2, (radius, angle, y)
    pushes = []
    for x, z in [(3., .72), (2.8, .65), (3.2, .25)]:
        before, after = push_probe(original, x, z), push_probe(fixed, x, z)
        assert before['max_probe_center_y_m'] > 4.3, before
        assert after['max_probe_center_y_m'] < 4.125 and after['washer_contact_steps'] > 0, after
        pushes.append(dict(x=x, z=z, before=before, after=after))
    other = dict(id='H10', objects=['bottle', 'trash', 'lid', 'pedal'])
    configure_task('reference_apartment', other)
    untouched = copy.deepcopy(original)
    apply_mujoco(untouched, other)
    assert ET.tostring(untouched) == ET.tostring(original)
    report = dict(status='passed', sampled_solid_front_points=measured,
                  missing_front_collisions_before=missed_before, missing_front_collisions_after=missed_after,
                  aperture_probe_rays=128, pushes=pushes,
                  door_mass_joint_limits_and_visuals_unchanged=True, other_task_unchanged=True,
                  policy_dds_renderer_started=False, actual_robot_task_execution=False)
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('h07-washer-collision-check.json')
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
