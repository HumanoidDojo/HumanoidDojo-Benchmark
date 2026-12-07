"""Regression: curved fingertip coverage and a coupled three-finger box contact.

The fixture uses recorded finger angles, with a separately fitted box pose.
It reproduces the failure mode, NOT the unsaved historical object trajectory.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from check_dex3_taxels import probe_model
from g1_tactile import SimTaxels
from g1_taxel_layout import ASSETS, add_touch_sensors


def hull_planes(side, link):
    raw = (ASSETS / f'meshes/dex3_1/{side}_hand_{link}_link.STL').read_bytes()
    count = int.from_bytes(raw[80:84], 'little')
    dtype = np.dtype([('normal','<f4',3),('verts','<f4',(3,3)),('attr','<u2')])
    vertices = np.frombuffer(raw[84:], dtype=dtype, count=count)['verts'].reshape(-1,3)
    return ConvexHull(vertices).equations


def hull_ray(planes, origin, direction):
    den = planes[:,:3] @ direction
    signed = planes[:,:3] @ origin + planes[:,3]
    if np.any((abs(den)<1e-10) & (signed>1e-8)):
        return None
    entry = np.where(den < -1e-10)[0]
    leave = np.where(den > 1e-10)[0]
    distances = -signed[entry] / den[entry]
    i = entry[np.argmax(distances)]; lo = max(distances)
    hi = min(-signed[leave]/den[leave]) if len(leave) else float('inf')
    if lo < 0 or lo > hi:
        return None
    return origin+lo*direction, planes[i,:3]


def sweep_checks():
    totals = dict(front_contacts=0, back_contacts=0, empty_rays=0)
    for side in ('left','right'):
        _, model = probe_model(side); data = mujoco.MjData(model)
        sampler = SimTaxels(model,data)
        qa = model.jnt_qposadr[model.joint('probe_joint').id]
        for finger, link, offset in [('thumb','thumb_2',24),('index','index_1',27),('middle','middle_1',30)]:
            geom = model.geom(f'{side}_hand_{link}_link_collision_0').id
            body = model.geom_bodyid[geom]
            model.geom_contype[:] = 0; model.geom_conaffinity[:] = 0
            model.geom_contype[[geom,model.geom('probe').id]] = 1
            model.geom_conaffinity[[geom,model.geom('probe').id]] = 1
            planes = hull_planes(side,link)
            sign = -1 if side=='left' else 1
            forward = np.array([1.,0,0]) if finger=='thumb' else np.array([0.,sign,0])
            for front in (True,False):
                normal = forward if front else -forward
                for length in (.013,.016,.020,.0259,.026,.0261,.032,.038,.040,.049,.051,.0515):
                    for cross in (-.0125,-.011,-.007,0.,.007,.011,.0125):
                        origin = np.array([0.,sign*length,cross]) if finger=='thumb' else np.array([length,0.,cross])
                        result = hull_ray(planes, origin+normal*.08, -normal)
                        if result is None:
                            totals['empty_rays'] += 1
                            continue
                        point, outward = result
                        mujoco.mj_resetData(model,data); mujoco.mj_forward(model,data)
                        rotation = data.xmat[body].reshape(3,3)
                        data.qpos[qa:qa+3] = data.xpos[body] + rotation @ (point + .0028*outward)
                        mujoco.mj_forward(model,data)
                        force, valid = sampler.sample()
                        wrench = np.zeros(6); total = 0.
                        for ci in range(data.ncon):
                            mujoco.mj_contactForce(model,data,ci,wrench); total += max(0,wrench[0])
                        assert total>0, (side,link,front,length,cross,'no contact')
                        if front:
                            active = np.flatnonzero(force>1e-8)
                            start = (33 if side=='right' else 0)+offset
                            assert len(active)==1 and start<=active[0]<start+3, (side,link,length,cross,active)
                            np.testing.assert_allclose(force.sum(),total,rtol=1e-8,atol=1e-8)
                            totals['front_contacts'] += 1
                        else:
                            assert not force.any(), (side,link,length,cross,'back side activated')
                            totals['back_contacts'] += 1
    return totals


def coupled_grasp(reference, output):
    fixture = np.load(reference/'dex3-grasp-failure.npz')
    legacy_root = ET.parse(reference/'dex3-grasp-failure.xml').getroot()
    legacy = mujoco.MjModel.from_xml_string(ET.tostring(legacy_root,encoding='unicode'))
    old = mujoco.MjData(legacy); old.qpos[:] = fixture['qpos']; mujoco.mj_forward(legacy,old)
    old_force = np.array([old.sensor(f'right_dex3_touch_{finger}_tip_r{row}_c0').data[0]
                          for finger in ('thumb','index','middle') for row in range(3)]).reshape(3,3).sum(1)
    root = ET.fromstring(ET.tostring(legacy_root)); add_touch_sensors(root,'right')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    data = mujoco.MjData(model); data.qpos[:] = old.qpos; mujoco.mj_forward(model,data)
    sampler = SimTaxels(model,data)
    force, _ = sampler.sample(); new_force = force[57:66].reshape(3,3).sum(1)
    np.testing.assert_allclose(new_force,fixture['link_forces'],rtol=1e-8,atol=1e-8)
    assert np.count_nonzero(old_force>.05)==1 and np.all(new_force>.05)
    for field in ('qpos','qvel','qacc','qfrc_constraint'):
        np.testing.assert_array_equal(getattr(old,field),getattr(data,field))
    # Independently check the actual left-hand meshes and mirrored joint axes.
    left_root,_=probe_model('left')
    left_root.find('.//body[@name="left_hand_palm_link"]').set('pos','0 0 0')
    left_root.find('.//geom[@name="probe"]').attrib.update(type='box',size='.022 .022 .05',mass='.05808',
        friction='1 .01 .001',contype='2',conaffinity='1')
    for geom in left_root.findall('.//geom'):
        if 'collision' in geom.get('name',''):geom.attrib.update(contype='1',conaffinity='2')
    lm=mujoco.MjModel.from_xml_string(ET.tostring(left_root,encoding='unicode'));ld=mujoco.MjData(lm)
    for j in range(model.njnt):
        name=model.joint(j).name
        if not name.startswith('right_hand_'):continue
        value=data.qpos[model.jnt_qposadr[j]]
        ld.qpos[lm.jnt_qposadr[lm.joint(name.replace('right_','left_',1)).id]]=value if 'thumb_0' in name else -value
    qa=model.jnt_qposadr[model.joint('probe_joint').id];la=lm.jnt_qposadr[lm.joint('probe_joint').id]
    mirror=np.diag([1.,-1.,1.]);ld.qpos[la:la+3]=mirror@data.qpos[qa:qa+3]
    quat=data.qpos[qa+3:qa+7];rot=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()
    ld.qpos[la+3:la+7]=Rotation.from_matrix(mirror@rot@mirror).as_quat()[[3,0,1,2]]
    mujoco.mj_forward(lm,ld);left_expected=np.zeros(3);wrench=np.zeros(6)
    for ci in range(ld.ncon):
        mujoco.mj_contactForce(lm,ld,ci,wrench)
        for g in ld.contact[ci].geom:
            for k,part in enumerate(('thumb_2','index_1','middle_1')):
                if lm.geom(g).name==f'left_hand_{part}_link_collision_0':left_expected[k]+=max(0,wrench[0])
    left_actual=SimTaxels(lm,ld).sample()[0][24:33].reshape(3,3).sum(1)
    assert np.all(left_expected>.05)
    np.testing.assert_allclose(left_actual,left_expected,rtol=1e-8,atol=1e-8)
    from PIL import Image
    from g1_tactile_view import TactileDisplay
    display = TactileDisplay(model,data)
    # The probe is physical geometry; keep the block visible while hiding the
    # robot's duplicate collision meshes in group 0.
    model.geom_group[model.geom('probe').id]=1
    renderer = mujoco.Renderer(model,height=600,width=900)
    camera = mujoco.MjvCamera(); camera.lookat[:]=[.065,.055,0]
    camera.distance=.29; camera.azimuth=235; camera.elevation=-30
    option = mujoco.MjvOption(); option.geomgroup[0]=0
    renderer.update_scene(data,camera=camera,scene_option=option)
    display.scene(renderer.scene); Image.fromarray(renderer.render()).save(output/'three_finger_contact.png')
    Image.fromarray(display.panel()).save(output/'three_finger_force_map.png'); renderer.close()
    # Dynamic regression: never paint all three fingers just because the hand
    # closes. A finger that loses contact must correctly return to zero.
    model.opt.gravity[:]=[0,0,-9.81]
    joints=model.actuator_trnid[:,0]; qi=model.jnt_qposadr[joints]; vi=model.jnt_dofadr[joints]
    target=data.qpos[qi].copy()
    for i,joint in enumerate(joints):
        name=model.joint(joint).name
        if 'thumb_1' in name or 'thumb_2' in name: target[i]-=.05
        elif 'thumb_0' not in name: target[i]+=.05
    geom_to_finger={model.geom(f'right_hand_{link}_link_collision_0').id:i
                    for i,link in enumerate(('thumb_2','index_1','middle_1'))}
    contact_states=set(); records=[]; wrench=np.zeros(6)
    for step in range(1000):
        data.ctrl[:]=np.clip(6*(target-data.qpos[qi])-.15*data.qvel[vi],-.6,.6)
        mujoco.mj_step(model,data)
        expected=np.zeros(3)
        for ci in range(data.ncon):
            mujoco.mj_contactForce(model,data,ci,wrench)
            for geom in data.contact[ci].geom:
                if geom in geom_to_finger: expected[geom_to_finger[geom]]+=max(0,wrench[0])
        actual=sampler.sample()[0][57:66].reshape(3,3).sum(1)
        np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=1e-8)
        contact_states.add(int(np.count_nonzero(expected>.05)))
        if step%10==0: records.append([float(data.time),*expected.tolist(),*actual.tolist()])
    assert 3 in contact_states and 2 in contact_states
    np.savetxt(output/'dynamic_contact_forces.csv',records,delimiter=',',
               header='sim_s,thumb_link_N,index_link_N,middle_link_N,thumb_taxels_N,index_taxels_N,middle_taxels_N',comments='')
    return dict(finger_order=['thumb','index','middle'],before_N=old_force.tolist(),after_N=new_force.tolist(),
                left_hand_contact_N=left_expected.tolist(),left_hand_taxels_N=left_actual.tolist(),
                dynamics_unchanged=True,dynamic_steps=1000,contact_counts_observed=sorted(contact_states),
                fixture_note='Recorded hand angles + separately fitted box pose; not a replay of the unsaved historical object pose')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir',type=Path,default=Path(__file__).parent/'tactile_checks/dex3_pick_place_002_002/before_fix')
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=False)
    report=dict(coverage=sweep_checks(),grasp=coupled_grasp(args.reference_dir,args.output_dir),status='passed')
    (args.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
