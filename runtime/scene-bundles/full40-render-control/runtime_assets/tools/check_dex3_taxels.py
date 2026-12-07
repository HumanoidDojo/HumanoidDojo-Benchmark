"""Probe all 66 configured taxels on the actual Dex3 collision meshes."""
import argparse
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from g1_taxel_layout import ASSETS, load_layout, taxels
from g1_tactile import PREFIX, SimTaxels, tactile_frame


def probe_model(side):
    root = ET.parse(ASSETS / f'dex3_1_{side}.xml').getroot()
    for mesh in root.findall('asset/mesh'):
        mesh.set('file', str(ASSETS / mesh.get('file')))
    ET.SubElement(root, 'option', gravity='0 0 0', timestep='.002')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='900', offheight='600')
    ET.SubElement(visual, 'headlight', ambient='.6 .6 .6', diffuse='.8 .8 .8')
    body = ET.SubElement(root.find('worldbody'), 'body', name='probe', pos='0 0 2')
    ET.SubElement(body, 'freejoint', name='probe_joint')
    ET.SubElement(body, 'geom', name='probe', type='sphere', size='.003', mass='.1',
                  rgba='.95 .75 .2 1', contype='1', conaffinity='1', friction='0 0 0')
    return root, mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def place_probe(model, data, cell, penetration=.0004):
    """Ray finds the existing collision surface; never add artificial pad geoms."""
    sid = model.site(cell['site']).id
    gid = model.geom(cell['body'] + '_collision_0').id
    model.geom_contype[:] = 0
    model.geom_conaffinity[:] = 0
    model.geom_contype[[gid, model.geom('probe').id]] = 1
    model.geom_conaffinity[[gid, model.geom('probe').id]] = 1
    mujoco.mj_forward(model, data)
    normal = data.site_xmat[sid].reshape(3, 3)[:, 2].copy()
    origin = data.site_xpos[sid] + normal * .08
    if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
        dist = mujoco.mj_rayMesh(model, data, gid, origin, -normal)
    else:
        dist = mujoco.mju_rayGeom(data.geom_xpos[gid], data.geom_xmat[gid], model.geom_size[gid],
                                  origin, -normal, int(model.geom_type[gid]))
    if dist < 0:
        raise AssertionError(f'Taxel is off the collision surface: {cell["sensor"]}')
    hit = origin - normal * dist
    qa = model.jnt_qposadr[model.joint('probe_joint').id]
    data.qpos[qa:qa+3] = hit + normal * (.003-penetration)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    return hit, normal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {'layout_id': load_layout()['layout_id'], 'probes': []}
    for side in ('left', 'right'):
        root, model = probe_model(side)
        data = mujoco.MjData(model)
        sampler = SimTaxels(model, data)
        assert np.count_nonzero(sampler.sites >= 0) == 33
        # The same model without sensors must have identical dynamics.
        without = copy.deepcopy(root)
        for parent in without.iter():
            for element in list(parent):
                if '_dex3_touch_' in element.get('name', ''):
                    parent.remove(element)
        baseline = mujoco.MjModel.from_xml_string(ET.tostring(without, encoding='unicode'))
        for name in ('body_mass', 'body_inertia', 'geom_size', 'geom_pos', 'geom_quat', 'jnt_range'):
            np.testing.assert_array_equal(getattr(model, name), getattr(baseline, name))
        for cell in taxels():
            if cell['side'] != side:
                continue
            mujoco.mj_resetData(model, data)
            hit, normal = place_probe(model, data, cell)
            before = [a.copy() for a in (data.qpos, data.qvel, data.qacc, data.ctrl)]
            force, valid = sampler.sample()
            assert valid.sum() == 33
            for a, b in zip(before, (data.qpos, data.qvel, data.qacc, data.ctrl)):
                np.testing.assert_array_equal(a, b)
            index = cell['index']
            active = np.flatnonzero(force > 1e-8).tolist()
            assert active == [index], (cell['sensor'], active, force[active])
            expected = 0.
            wrench = np.zeros(6)
            for ci in range(data.ncon):
                mujoco.mj_contactForce(model, data, ci, wrench)
                expected += max(0, wrench[0])
            np.testing.assert_allclose(force.sum(), expected, rtol=1e-8, atol=1e-8)
            report['probes'].append(dict(sensor=cell['sensor'], force_N=float(force[index]),
                                         contact_force_N=expected, surface_world_m=hit.tolist()))
            # On release the sensor must return to zero.
            qa = model.jnt_qposadr[model.joint('probe_joint').id]
            data.qpos[qa:qa+3] += normal * .03
            mujoco.mj_forward(model, data)
            assert not sampler.sample()[0].any()
        # Save a loaded tip example with the exact GUI overlay and force panel.
        cell = next(t for t in taxels() if t['side']==side and t['patch']=='index_tip' and t['row']==1)
        place_probe(model, data, cell)
        from g1_tactile_view import TactileDisplay
        from PIL import Image
        display = TactileDisplay(model, data)
        renderer = mujoco.Renderer(model, height=600, width=900)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [.14, -.012 if side=='left' else .012, 0]
        cam.distance = .33; cam.azimuth = 90 if side=='left' else 270; cam.elevation = -20
        opt = mujoco.MjvOption(); opt.geomgroup[0] = 0
        renderer.update_scene(data, camera=cam, scene_option=opt)
        display.scene(renderer.scene)
        rgb = renderer.render()
        Image.fromarray(rgb).save(args.output_dir / f'{side}_mounts.png')
        Image.fromarray(display.panel()).save(args.output_dir / f'{side}_force_map.png')
        renderer.close()
    # Version 1 streams stay usable but may not claim 66 measured taxels.
    packet = dict(version=1, source='mujoco_contact', source_unix_s=100., sim_time_s=2., sequence=1,
                  force_world_N=[0.]*48, normal_force_N=[0.]*16, contact_count=[0]*16)
    assert not tactile_frame([packet],100.01,'mujoco_contact')[PREFIX+'sim_taxel_valid'].any()
    packet.update(version=2, taxel_layout_id=load_layout()['layout_id'],
                  taxel_normal_force_N=list(range(66)), taxel_valid=[1]*66)
    fresh = tactile_frame([packet],100.01,'mujoco_contact')
    np.testing.assert_array_equal(fresh[PREFIX+'sim_taxel_normal_force_N'], range(66))
    assert fresh[PREFIX+'sim_taxel_valid'].sum() == 66
    for target in (99.,101.):
        assert not tactile_frame([packet],target,'mujoco_contact')[PREFIX+'sim_taxel_valid'].any()
    packet['taxel_layout_id']='unknown'
    assert not tactile_frame([packet],100.01,'mujoco_contact')[PREFIX+'sim_taxel_valid'].any()
    report.update(status='passed', probes_passed=len(report['probes']),
                  geometry_and_inertia_unchanged=True, native_force_agreement=True,
                  causal_stale_legacy_and_layout_masks=True)
    (args.output_dir/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'probes'},indent=2))


if __name__ == '__main__':
    main()
