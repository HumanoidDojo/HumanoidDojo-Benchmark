"""Render/verify the photo layout using the actual RoboCasa G1 environment.

No SONIC/DDS or headset is started. Probes are dropped on the dynamic table
and floor to check collisions without advancing an uncontrolled humanoid.
"""
import argparse
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import mujoco
import numpy as np
from PIL import Image
import robosuite
import robocasa
from robocasa.models.scenes.scene_registry import get_layout_path,get_style_path,unpack_layout_ids,unpack_style_ids
from g1_sonic_demo import initialize_pose


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    report={'status':'failed'};env=renderer=None
    try:
        env=robosuite.make('G1Dex3PickPlace',robots='G1Dex3',layout_ids=0,style_ids=0,seed=0,
            controller_configs={'type':'G1_SONIC_DEX3','body_parts':{}},control_freq=50,
            has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,initialization_noise=None)
        env.reset();env.hard_reset=False;initialize_pose(env,.3)
        c=env.robots[0].composite_controller;m,d=c.model,c.data
        assert env.layout_id==0 and env.style_id==0
        assert len([name for name in env.fixtures if name.startswith('chair_')])==14
        assert 'conference_table_meeting'==env.counter.name
        assert 0 not in unpack_layout_ids(-3) and 0 not in unpack_style_ids(-3)
        assert get_layout_path(2).endswith('/test/layout002.yaml')
        assert get_style_path(1).endswith('/test/style001.yaml')
        np.testing.assert_allclose(env.counter.size,[4.,1.2,.75])
        np.testing.assert_allclose(env.block_start[2],.801)
        assert np.isfinite(d.qpos).all() and not np.any(d.warning.number)
        pose_before=d.qpos.copy()
        m.vis.global_.offwidth=1440;m.vis.global_.offheight=960
        renderer=mujoco.Renderer(m,height=960,width=1440)
        opt=mujoco.MjvOption();opt.geomgroup[0]=0
        opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT]=False
        camera=mujoco.MjvCamera();camera.lookat[:]=[2.8,-1.6,1.15]
        m.vis.global_.fovy=62
        camera.distance=4.62;camera.azimuth=144.75;camera.elevation=-6.2
        renderer.update_scene(d,camera=camera,scene_option=opt)
        Image.fromarray(renderer.render()).save(args.output_dir/'photo_angle.png')
        camera.lookat[:]=[3.4,-2.3,.75];camera.distance=6.5;camera.azimuth=90;camera.elevation=-70
        # Hide ceiling only for the inspection overview, never in production.
        ceiling=[i for i in range(m.ngeom) if any(x in (m.geom(i).name or '') for x in
            ('ceiling','light_panel','aircon'))]
        rgba=m.geom_rgba[ceiling].copy();m.geom_rgba[ceiling,3]=0
        renderer.update_scene(d,camera=camera,scene_option=opt)
        Image.fromarray(renderer.render()).save(args.output_dir/'overview.png')
        m.geom_rgba[ceiling]=rgba
        views={};times=[]
        for camera_name in ['robot0_head','robot0_left_eye_in_hand','robot0_eye_in_hand']:
            t=time.perf_counter();renderer.update_scene(d,camera=camera_name,scene_option=opt)
            frame=renderer.render();times.append(time.perf_counter()-t)
            Image.fromarray(frame).save(args.output_dir/(camera_name+'.png'))
            assert np.std(frame)>5
            views[camera_name]=list(frame.shape)
        np.testing.assert_array_equal(d.qpos,pose_before)
        contacts=[]
        for contact in d.contact[:d.ncon]:
            names=[m.geom(int(i)).name or '' for i in [contact.geom1,contact.geom2]]
            if any(n.startswith(('robot0_','gripper0_')) for n in names) and any(
                n.startswith(('chair_','conference_table','conference_shell')) for n in names):
                if contact.dist<0:contacts.append(dict(geoms=names,depth_m=float(-contact.dist)))
        assert not contacts,contacts
        # Test support using the same scene geometry with the unpowered robot
        # removed. The scene and two probes advance; no env.step / SONIC.
        xml=env.model.get_xml();root=ET.fromstring(xml)
        world=root.find('worldbody')
        for body in list(world.findall('body')):
            if (body.get('name') or '').startswith(('robot0_','g1_block')):world.remove(body)
        for tag in ['actuator','sensor','contact','equality','tendon','keyframe']:
            elem=root.find(tag)
            if elem is not None:root.remove(elem)
        for x,y,z,name in [(3.5,-2.49,1.0,'table_probe'),(3.3,-3.25,.15,'floor_probe')]:
            b=ET.SubElement(world,'body',name=name,pos=f'{x} {y} {z}')
            ET.SubElement(b,'freejoint',name=name+'_joint')
            ET.SubElement(b,'geom',name=name,type='sphere',size='.02',mass='.05',rgba='1 0 0 1')
        sm=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
        for attr in ('solver','iterations','tolerance','jacobian','cone','enableflags','disableflags'):
            setattr(sm.opt,attr,getattr(m.opt,attr))
        sd=mujoco.MjData(sm)
        for _ in range(1000):mujoco.mj_step(sm,sd)
        heights={name:float(sd.xpos[sm.body(name).id,2]) for name in ['table_probe','floor_probe']}
        assert abs(heights['table_probe']-.77)<.005,heights
        assert abs(heights['floor_probe']-.02)<.005,heights
        assert not np.any(sd.warning.number)
        # Soft reset restores the block without altering the furniture pose.
        body_id=env.obj_body_id['g1_block'];env.sim.data.set_joint_qpos(env.objects['g1_block'].joints[0],
            np.r_[env.block_start+[.1,.1,.1],[1,0,0,0]])
        env.reset();initialize_pose(env,.3)
        np.testing.assert_allclose(env.sim.data.body_xpos[body_id],env.block_start,atol=.003)
        report.update(status='passed',layout_id=0,style_id=0,chairs=14,
            physics_options=dict(solver=int(m.opt.solver),jacobian=int(m.opt.jacobian),
                                 iterations=m.opt.iterations,timestep_s=m.opt.timestep),
            ngeom=m.ngeom,initial_robot_furniture_penetrations=contacts,table_size_m=env.counter.size.tolist(),
            block_start_m=env.block_start.tolist(),support_probe_final_heights_m=heights,
            camera_images=views,render_times_s=times,reset_restored_block=True,
            original_numbered_layouts_and_sampling_groups_preserved=True)
    except BaseException as exc:
        report['error']=str(exc);raise
    finally:
        if renderer:renderer.close()
        if env:env.close()
        (args.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
