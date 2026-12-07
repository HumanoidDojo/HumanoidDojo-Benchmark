"""Real exported Dex3 hand contact in a constrained wrist-slide test fixture.

This is an initialized hand-only manipulation test, not an autonomous full-body
policy. Cabinet, drawer, payload and hand collision/inertial/joint definitions
are copied from scene_g1.xml; only the test wrist mount and motors are added.
No drawer force, constraint attachment or state edits occur after initialization.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / 'scenes/office/scene_g1.xml'
FINGER_TARGETS = {'thumb_0': .35, 'thumb_1': -.55, 'thumb_2': -1.,
                  'middle_0': 1., 'middle_1': 1., 'index_0': 1., 'index_1': 1.}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def vals(s):
    return np.fromstring(s, sep=' ')

def fmt(a):
    return ' '.join(f'{float(v):.12g}' for v in np.ravel(a))

def model_fixture(offset=None, disable_hand_contact=False, timestep=.0005):
    root = ET.parse(XML).getroot()
    root.find('option').set('timestep',str(timestep))
    for asset_file in root.findall('./asset/*[@file]'):
        asset_file.set('file',str((XML.parent / asset_file.get('file')).resolve()))
    original_hand = root.find(".//body[@name='g1_right_wrist_yaw_link']")
    hand = copy.deepcopy(original_hand)
    hand.remove(hand.find('joint'))
    hand.set('pos','0 0 0')
    hand.set('quat','1 0 0 0')
    cabinet = copy.deepcopy(root.find(".//body[@name='Printer_credenza']"))
    stapler = copy.deepcopy(root.find(".//body[@name='O_stapler']"))
    # Temporarily mount the actual open hand at the origin to measure its real
    # mesh envelope. No simulation or edits to production assets are involved.
    world=root.find('worldbody')
    world.clear(); world.extend([cabinet,stapler,hand])
    for tag in ('actuator','sensor','contact','equality','keyframe','tendon'):
        e=root.find(tag)
        if e is not None: root.remove(e)
    # Keep only used mesh/material/texture assets, preserving their source values.
    asset=root.find('asset')
    needed={e.get('mesh') for e in list(root.iter('geom'))+list(hand.iter('geom')) if e.get('mesh')}
    neededmat={e.get('material') for e in list(root.iter('geom'))+list(hand.iter('geom')) if e.get('material')}
    neededtex={e.get('texture') for e in asset if e.tag=='material' and e.get('name') in neededmat}
    for e in list(asset):
        if e.tag=='mesh' and e.get('name') not in needed: asset.remove(e)
        elif e.tag=='material' and e.get('name') not in neededmat: asset.remove(e)
        elif e.tag=='texture' and e.get('name') not in neededtex: asset.remove(e)
    preliminary=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    pd=mujoco.MjData(preliminary); mujoco.mj_forward(preliminary,pd)
    bar,posts,fascia=handle_geoms(preliminary)
    open_geoms=physical_geoms(preliminary,hand_bodies(preliminary))
    open_tip_x=max(float(geom_vertices(preliminary,pd,g)[:,0].max()) for g in open_geoms)
    open_bank_y=max(float(geom_vertices(preliminary,pd,g)[:,1].max()) for g in open_geoms
                    if any(k in preliminary.body(int(preliminary.geom_bodyid[g])).name for k in ('index','middle')))
    fascia_front=float(preliminary.geom_pos[fascia,1]-preliminary.geom_size[fascia,1])
    fascia_to_center=fascia_front-float(preliminary.geom_pos[bar,1])
    vertical_half=float(preliminary.geom_size[bar,2])
    auto_offset=[max(.150,open_tip_x-fascia_to_center+.010),open_bank_y+vertical_half+.011,0.]
    selected_offset=auto_offset if offset is None else list(offset)
    world.remove(hand)
    grasp=pd.site_xpos[preliminary.site('O_desk_right_drawer_grasp').id].copy()
    pull=pd.xaxis[preliminary.joint('O_desk_right_drawer_joint').id].copy()
    baraxis=pd.geom_xmat[bar].reshape(3,3)[:,int(np.argmax(preliminary.geom_size[bar]))]
    hx=-pull/np.linalg.norm(pull)
    hz=baraxis-hx*np.dot(hx,baraxis);hz/=np.linalg.norm(hz)
    hy=np.cross(hz,hx)
    R=np.column_stack([hx,hy,hz]); assert np.allclose(R.T@R,np.eye(3)) and np.linalg.det(R)>.999
    quat=np.zeros(4); mujoco.mju_mat2Quat(quat,R.ravel())
    hand.set('quat',fmt(quat))
    wristpos=grasp-R@np.array(selected_offset)
    mount=ET.SubElement(world,'body',name='test_wrist_carriage',pos=fmt(wristpos))
    ET.SubElement(mount,'inertial',pos='0 0 0',mass='.001',diaginertia='1e-6 1e-6 1e-6')
    ET.SubElement(mount,'joint',name='test_wrist_pull',type='slide',axis=fmt(pull),range='-.03 .36',damping='1')
    mount.append(hand)
    for i,g in enumerate(hand.iter('geom')):
        g.set('name',f'test_hand_geom_{i}')
        if disable_hand_contact:
            g.set('contype','0');g.set('conaffinity','0')
    act=ET.SubElement(root,'actuator')
    for suffix in FINGER_TARGETS:
        name=f'g1_right_hand_{suffix}_joint'
        ET.SubElement(act,'motor',name=name,joint=name)
    ET.SubElement(act,'motor',name='test_wrist_pull',joint='test_wrist_pull',ctrllimited='true',ctrlrange='-12 12')
    m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    d=mujoco.MjData(m); mujoco.mj_forward(m,d)
    # The only initialized state is the default open hand/closed drawer. All later
    # motion is integration of actuator controls, including the wrist carriage.
    return m,d,{'hand_root_xml_sha256':hashlib.sha256(ET.tostring(original_hand)).hexdigest(),
                 'world_wrist_position_m':wristpos.tolist(),'world_wrist_quaternion_wxyz':quat.tolist(),
                 'handle_center_in_wrist_frame_m':selected_offset,'pull_axis_world':pull.tolist(),
                 'initial_pose_method':'Automatic from actual open-hand mesh extent and measured bar/fascia geometry' if offset is None else 'Explicit test initialization offset',
                 'automatic_offset_measurements':{'open_hand_tip_max_x_m':open_tip_x,
                    'open_index_middle_bank_max_y_m':open_bank_y,'fascia_to_bar_center_m':fascia_to_center,
                    'requested_initial_fascia_air_m':.010,'requested_open_finger_to_bar_air_m':.011}}

def physical_geoms(m,bodies):
    return [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies and m.geom_contype[g] and m.geom_group[g]==2]

def hand_bodies(m):
    return {i for i in range(m.nbody) if (m.body(i).name or '').startswith('g1_right_')}

def handle_geoms(m):
    """Find the actual bar/posts from the grasp site and physical front panel."""
    drawer=m.body('O_desk_right_drawer').id
    geoms=physical_geoms(m,{drawer})
    site=m.site_pos[m.site('O_desk_right_drawer_grasp').id]
    fascia_candidates=[g for g in geoms if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX
                       and 2*m.geom_size[g,1]<.04 and 2*m.geom_size[g,0]>.4 and 2*m.geom_size[g,2]>.1]
    assert len(fascia_candidates)==1,fascia_candidates
    fascia=fascia_candidates[0]
    front=float(m.geom_pos[fascia,1]-m.geom_size[fascia,1])
    handle=[g for g in geoms if abs(float(m.geom_pos[g,2]-site[2]))<2e-4 and m.geom_pos[g,1]<front-.001]
    assert len(handle)==3,[(m.geom(g).name,m.geom_pos[g].tolist()) for g in handle]
    bar=min(handle,key=lambda g:float(np.linalg.norm(m.geom_pos[g]-site)))
    assert np.linalg.norm(m.geom_pos[bar]-site)<2e-5
    return bar,[g for g in handle if g!=bar],fascia

def distances(m,d,aa,bb):
    rows=[]
    for a in aa:
        for b in bb:
            val=float(mujoco.mj_geomDistance(m,d,a,b,1.,None))
            rows.append((val,a,b))
    if not rows:return None
    v,a,b=min(rows)
    return {'distance_m':v,'hand_geom':m.geom(a).name,'other_geom':m.geom(b).name}

def geom_vertices(m,d,g):
    if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
        mesh=int(m.geom_dataid[g]); a=int(m.mesh_vertadr[mesh]); n=int(m.mesh_vertnum[mesh])
        v=m.mesh_vert[a:a+n]
    elif m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
        v=np.array(list(itertools.product((-1,1),repeat=3)))*m.geom_size[g]
    else: raise AssertionError(('Unexpected physical hand geometry',g))
    return v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]

def geometry_audit():
    """Measure actual compiled meshes, and bind actual USD cubes to source MJCF."""
    m,d,_=model_fixture()
    hand=m.body('g1_right_wrist_yaw_link').id
    R=d.xmat[hand].reshape(3,3);origin=d.xpos[hand]
    rows=[]
    for g in physical_geoms(m,hand_bodies(m)):
        v=(geom_vertices(m,d,g)-origin)@R
        rows.append({'body':m.body(int(m.geom_bodyid[g])).name,'geom':m.geom(g).name,
                     'type':'mesh' if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH else 'box',
                     'wrist_frame_min_m':v.min(0).tolist(),'wrist_frame_max_m':v.max(0).tolist(),
                     'wrist_frame_dimensions_m':np.ptp(v,axis=0).tolist()})
    drawer=m.body('O_desk_right_drawer').id
    bar,posts,fascia=handle_geoms(m);handle=[bar]+posts
    clearwidth=abs(float(m.geom_pos[posts[0],0]-m.geom_pos[posts[1],0]))-float(sum(m.geom_size[g,0] for g in posts))
    reargap=float((m.geom_pos[fascia,1]-m.geom_size[fascia,1])-(m.geom_pos[bar,1]+m.geom_size[bar,1]))
    manifest=json.loads((ROOT/'isaac_assets/office/authoring_manifest.json').read_text())
    source=sha(ROOT/'source/blender_master/office.blend');assert manifest['source_sha256']==source
    body=next(b for b in manifest['bodies'] if b['id']=='O_desk_right_drawer')
    # Native mapping is a geometry equality check, not a native contact rollout.
    from pxr import Usd
    native=ROOT/'isaac_assets/office/native.usdc';stage=Usd.Stage.Open(str(native))
    native_rows=[]
    for g in handle:
        idx=next(i for i,c in enumerate(body['collisions']) if c['name']==m.geom(g).name)
        path=f'/World/Bodies/O_desk_right_drawer/PhysicsColliders/c{idx}'
        prim=stage.GetPrimAtPath(path);assert prim and prim.GetTypeName()=='Cube'
        pos=np.array(prim.GetAttribute('xformOp:translate').Get());scale=np.array(prim.GetAttribute('xformOp:scale').Get())
        size=float(prim.GetAttribute('size').Get());q=prim.GetAttribute('xformOp:orient').Get()
        quat=np.r_[q.GetReal(),np.array(q.GetImaginary())]
        assert np.allclose(pos,m.geom_pos[g],atol=1e-7) and np.allclose(scale*size,2*m.geom_size[g],atol=1e-7)
        assert np.allclose(quat,m.geom_quat[g],atol=1e-7)
        native_rows.append({'mjcf_geom':m.geom(g).name,'native_prim':path,'local_position_m':pos.tolist(),
                            'dimensions_m':(scale*size).tolist(),'quaternion_wxyz':quat.tolist(),'passed':True})
    sourcexml=ET.parse(XML).getroot();handxml=sourcexml.find(".//body[@name='g1_right_wrist_yaw_link']")
    mesh_names={g.get('mesh') for g in handxml.iter('geom') if g.get('mesh')}
    mesh_files=[]
    for asset in sourcexml.findall('./asset/mesh'):
        if asset.get('name') in mesh_names:
            p=(XML.parent/asset.get('file')).resolve()
            mesh_files.append({'name':asset.get('name'),'path':str(p.relative_to(ROOT)),'sha256':sha(p)})
    joints=[dict(j.attrib) for j in handxml.iter('joint') if '_hand_' in j.get('name','')]
    hand_width=max(r['wrist_frame_max_m'][2] for r in rows)-min(r['wrist_frame_min_m'][2] for r in rows)
    assert len(joints)==7 and clearwidth>hand_width+.020 and reargap>.030
    return {'status':'passed','source_sha256':source,'handle_inner_span_m':clearwidth,'handle_rear_fascia_clearance_m':reargap,
            'handle_bar_dimensions_m':(m.geom_size[bar]*2).tolist(),'actual_hand_collision_bounds':rows,
            'actual_hand_width_along_bar_m':hand_width,'side_air_per_hand_side_m':(clearwidth-hand_width)/2,
            'actual_hand_source_meshes':mesh_files,'actual_finger_joint_specs':joints,
            'native_handle_colliders_match_actual_mjcf':native_rows,
            'physics_scope':'The dynamic contact experiment uses MuJoCo. USD is checked for the same three handle collider dimensions and poses, not a second native hand rollout.'}

def run_trial(offset=None,disable_hand_contact=False,timestep=.0005):
    m,d,info=model_fixture(offset,disable_hand_contact,timestep)
    fingers=[]
    for suffix,target in FINGER_TARGETS.items():
        name=f'g1_right_hand_{suffix}_joint';j=m.joint(name).id
        fingers.append((name,int(m.jnt_qposadr[j]),int(m.jnt_dofadr[j]),m.actuator(name).id,target,float(m.jnt_actfrcrange[j,1])))
    drawer=m.body('O_desk_right_drawer').id
    dj=m.joint('O_desk_right_drawer_joint').id;dq=int(m.jnt_qposadr[dj]);dv=int(m.jnt_dofadr[dj])
    wj=m.joint('test_wrist_pull').id;wq=int(m.jnt_qposadr[wj]);wv=int(m.jnt_dofadr[wj]);wa=m.actuator('test_wrist_pull').id
    hb=hand_bodies(m); hg=physical_geoms(m,hb)
    cabinet=m.body('Printer_credenza').id
    cabinetgeoms=physical_geoms(m,{cabinet})
    drawer_geoms=physical_geoms(m,{drawer})
    bar,posts,fascia_id=handle_geoms(m);handle=[bar]+posts;fascia=[fascia_id]
    initial={
        'hand_to_fixed_cabinet':distances(m,d,hg,cabinetgeoms),
        'hand_to_drawer_fascia':distances(m,d,hg,fascia),
        'hand_to_handle':distances(m,d,hg,handle),
        'drawer_position_m':float(d.qpos[dq]),
    }
    samples=[];contacts_by_body={};peak_force=0.;maxpenetration=0.;minfixed=1.;max_torque_ratio=0.
    pulling_samples=0;front_contacts=0;peak_drawer_contact_force=0.;contact_steps=0
    rawcontact=[]
    force=np.zeros(6);duration=4.8;steps=int(duration/m.opt.timestep)
    for step in range(steps):
        t=float(d.time)
        close=np.clip(t/.8,0,1);close=close*close*(3-2*close)
        for name,qa,va,act,target,cap in fingers:
            safe_cap=min(cap,.20)
            torque=.5*(target*close-d.qpos[qa])-.012*d.qvel[va]+d.qfrc_bias[va]
            d.ctrl[act]=np.clip(torque,-safe_cap,safe_cap)
            max_torque_ratio=max(max_torque_ratio,abs(float(d.ctrl[act]))/cap)
        p=np.clip((t-1.3)/2.8,0,1);smooth=p*p*(3-2*p)
        desired=.28*smooth;vel=.28*6*p*(1-p)/2.8 if 0<p<1 else 0.
        d.ctrl[wa]=np.clip(350*(desired-d.qpos[wq])+30*(vel-d.qvel[wv]),-12,12)
        mujoco.mj_step(m,d)
        hascontact=False;drawerforce=0.
        for ci in range(d.ncon):
            c=d.contact[ci];g1,g2=int(c.geom1),int(c.geom2)
            b1,b2=int(m.geom_bodyid[g1]),int(m.geom_bodyid[g2])
            if (b1 in hb and b2==drawer) or (b2 in hb and b1==drawer):
                handbody=b1 if b1 in hb else b2;otherg=g2 if b1 in hb else g1
                mujoco.mj_contactForce(m,d,ci,force);mag=float(np.linalg.norm(force[:3]))
                if otherg in handle and mag>1e-4:
                    hascontact=True
                    bn=m.body(handbody).name;contacts_by_body[bn]=contacts_by_body.get(bn,0)+1
                    peak_force=max(peak_force,mag);maxpenetration=max(maxpenetration,-float(c.dist))
                    worldforce=c.frame.reshape(3,3).T@force[:3]
                    drawerforce+=float(np.dot(worldforce if b2==drawer else -worldforce, info['pull_axis_world']))
                    if t>1.3:pulling_samples+=1
                elif otherg in fascia and mag>1e-3:front_contacts+=1
        contact_steps+=int(hascontact)
        peak_drawer_contact_force=max(peak_drawer_contact_force,drawerforce)
        if step%25==0 or step==steps-1:
            md=distances(m,d,hg,cabinetgeoms)
            if md:minfixed=min(minfixed,md['distance_m'])
            samples.append({'t':round(float(d.time),5),'drawer':float(d.qpos[dq]),'wrist':float(d.qpos[wq]),
                            'drawer_velocity':float(d.qvel[dv]),'wrist_force':float(d.ctrl[wa]),
                            'handle_pull_force':drawerforce,'handle_contacts':int(hascontact)})
        assert np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))
    result={**info,'disabled_hand_contact':disable_hand_contact,'timestep_s':float(m.opt.timestep),'initial':initial,
       'final_drawer_displacement_m':float(d.qpos[dq]),'max_drawer_displacement_m':max(s['drawer'] for s in samples),
       'final_wrist_displacement_m':float(d.qpos[wq]),'peak_handle_contact_force_N':peak_force,
       'peak_handle_pull_component_on_drawer_N':peak_drawer_contact_force,
       'max_handle_penetration_m':maxpenetration,'handle_contact_steps':contact_steps,
       'handle_contact_samples_during_pull':pulling_samples,'handle_contact_count_by_hand_body':contacts_by_body,
       'unwanted_fascia_contact_count':front_contacts,'minimum_hand_fixed_cabinet_clearance_m':minfixed,
       'maximum_finger_torque_fraction':max_torque_ratio,'wrist_force_cap_N':12.,
       'finger_controller_torque_cap_Nm':.20,'finger_controller_kp_Nm_rad':.5,'finger_controller_kd_Nms_rad':.012,
       'finger_torque_caps_Nm':{n:c for n,qa,va,a,t,c in fingers},
       'drawer_displacement_at_pull_start_m':min(samples,key=lambda s:abs(s['t']-1.3))['drawer'],
       'drawer_pull_phase_displacement_m':float(d.qpos[dq])-min(samples,key=lambda s:abs(s['t']-1.3))['drawer'],
       'warning_counts':{str(i):int(w.number) for i,w in enumerate(d.warning) if w.number},'trace':samples}
    if disable_hand_contact:
        result['passed']=abs(result['final_drawer_displacement_m'])<.001 and result['handle_contact_steps']==0
    else:
        result['passed']=result['drawer_pull_phase_displacement_m']>=.24 and result['handle_contact_samples_during_pull']>100 and initial['hand_to_drawer_fascia']['distance_m']>=.003 and initial['hand_to_handle']['distance_m']>=0 and minfixed>=.001 and maxpenetration<.001 and front_contacts==0 and not result['warning_counts']
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--no-write',action='store_true')
    ap.add_argument('--offset',type=float,nargs=3,default=None);args=ap.parse_args()
    audit=geometry_audit();active=run_trial(args.offset);negative=run_trial(args.offset,True)
    production_timestep=float(ET.parse(XML).getroot().find('option').get('timestep'))
    production_active=run_trial(args.offset,timestep=production_timestep)
    production_negative=run_trial(args.offset,True,timestep=production_timestep)
    production={'timestep_s':production_timestep,
                'source':'scenes/office/scene_g1.xml option timestep, unchanged in production test fixture',
                'status':'passed' if production_active['passed'] and production_negative['passed'] else 'failed',
                'active_contact_trial':production_active,'no_hand_contact_negative_control':production_negative}
    source=ROOT/'source/blender_master/office.blend'
    report={'status':'passed' if active['passed'] and negative['passed'] and production['status']=='passed' else 'failed',
      'source_sha256':sha(source),'scene_g1_sha256':sha(XML),
      'native_sha256':sha(ROOT/'isaac_assets/office/native.usdc'),
      'dual_render_sha256':sha(ROOT/'isaac_assets/office/dual_render.usdc'),
      'scope':'Actual exported right Dex3 hand on a fixed-orientation force-limited wrist slide. Fingers form a physical hook around the loop bar. Initialized grasp pose; not full-arm reach, balance, or an autonomous policy.',
      'integrator':{'timestep_s':.0005,'integrator':'implicitfast','duration_s':4.8},
      'state_writes_after_initialization':0,'drawer_applied_forces':0,'attachment_constraints':0,
      'assets_modified':False,'geometry_audit':audit,'active_contact_trial':active,'no_hand_contact_negative_control':negative,
      'production_timestep_case':production}
    if not args.no_write:
        out=ROOT/'artifacts/task_expansion_20261121/office_g1_handle_pull_validation.json'
        out.write_text(json.dumps(report,indent=2)+'\n')
    small=copy.deepcopy(report)
    for k in ('active_contact_trial','no_hand_contact_negative_control'):small[k].pop('trace',None)
    for k in ('active_contact_trial','no_hand_contact_negative_control'):small['production_timestep_case'][k].pop('trace',None)
    print(json.dumps(small,indent=2))
    return 0 if report['status']=='passed' else 1

if __name__=='__main__': raise SystemExit(main())
