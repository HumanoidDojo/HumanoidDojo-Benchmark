"""Build RoboSuite MJCF from the pinned local AMO and Unitree descriptions."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

WORKSPACE = Path(__file__).resolve().parent.parent
SOURCE = Path('/home/wbc/huangyucheng/unitree_rl_lab/unitree_ros')
ASSETS = WORKSPACE / 'robosuite/robosuite/models/assets'
AMO = WORKSPACE / 'robocasa-tools/g1_locomotion/assets'


def inertial(link):
    src = link.find('inertial')
    i = src.find('inertia').attrib
    return ET.Element('inertial', pos=src.find('origin').get('xyz'),
                      mass=src.find('mass').get('value'),
                      fullinertia=' '.join(i[k] for k in ('ixx','iyy','izz','ixy','ixz','iyz')))


def write_xml(root, path):
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='unicode', xml_declaration=True)


def urdf_pose(origin):
    """URDF fixed-axis RPY -> MJCF quaternion (not MJCF intrinsic Euler)."""
    xyz='0 0 0' if origin is None else origin.get('xyz','0 0 0')
    rpy=[0.,0.,0.] if origin is None else list(map(float,origin.get('rpy','0 0 0').split()))
    r,p,y=[v/2 for v in rpy]
    cr,cp,cy=math.cos(r),math.cos(p),math.cos(y)
    sr,sp,sy=math.sin(r),math.sin(p),math.sin(y)
    q=[cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,
       cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy]
    return dict(pos=xyz,quat=' '.join(f'{v:.16g}' for v in q))


def main():
    out = ASSETS / 'robots/g1_dex3'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'meshes').mkdir(exist_ok=True)
    hand_dir = ASSETS / 'grippers/meshes/dex3_1'
    hand_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    with_hands=ET.parse(SOURCE/'robots/g1_description/g1_29dof_with_hand.urdf').getroot()

    def record(src, dst):
        shutil.copy2(src, dst)
        sources.append({'source': str(src), 'destination': str(dst.relative_to(ASSETS)),
                        'sha256': hashlib.sha256(dst.read_bytes()).hexdigest()})

    for side, letter in [('left','l'), ('right','r')]:
        urdf_path = SOURCE / f'robots/dexterous_hand_description/dex3_1/dex3_1_{letter}.urdf'
        urdf = ET.parse(urdf_path).getroot()
        links = {b.get('name'): b for b in urdf.findall('link')}
        root = ET.Element('mujoco', model=f'Unitree Dex3-1 {side}')
        ET.SubElement(root, 'compiler', angle='radian')
        assets = ET.SubElement(root, 'asset')
        for src in (urdf_path.parent / 'meshes').glob(f'{side}_*.STL'):
            record(src, hand_dir / src.name)
            ET.SubElement(assets, 'mesh', name=src.stem, file=f'meshes/dex3_1/{src.name}')
        world = ET.SubElement(root, 'worldbody')
        actuator = ET.SubElement(root, 'actuator')

        def body(parent, name, joint=None):
            attrs = {'name': name}
            if joint is not None:
                origin = joint.find('origin')
                attrs.update(pos=origin.get('xyz'), euler=origin.get('rpy'))
            b = ET.SubElement(parent, 'body', **attrs)
            b.append(inertial(links[name]))
            if joint is not None:
                lim = joint.find('limit'); effort = lim.get('effort')
                ET.SubElement(b, 'joint', name=joint.get('name'), axis=joint.find('axis').get('xyz'),
                              range=f"{lim.get('lower')} {lim.get('upper')}",
                              damping='0.1', frictionloss='0.01', armature='0.001')
                ET.SubElement(actuator, 'motor', name=joint.get('name'), joint=joint.get('name'),
                              ctrllimited='true', ctrlrange=f'-{effort} {effort}')
            for tag in ('visual','collision'):
                for number, element in enumerate(links[name].findall(tag)):
                    origin=element.find('origin')
                    attrs={'name':f'{name}_{tag}_{number}', 'pos':origin.get('xyz'),
                           'euler':origin.get('rpy'), 'group':'1' if tag=='visual' else '0',
                           'rgba':'0.22 0.24 0.27 1'}
                    if tag=='visual': attrs.update(contype='0', conaffinity='0', density='0')
                    else: attrs.update(friction='1.0 0.01 0.001', condim='4',
                                       solref='0.008 1', solimp='0.99 0.999 0.001', priority='1')
                    geom=element.find('geometry');mesh=geom.find('mesh')
                    if mesh is not None: attrs.update(type='mesh',mesh=Path(mesh.get('filename')).stem)
                    else:
                        size=[float(v)/2 for v in geom.find('box').get('size').split()]
                        attrs.update(type='box',size=' '.join(map(str,size)))
                    ET.SubElement(b,'geom',**attrs)
            for j in urdf.findall('joint'):
                if j.find('parent').get('link')==name:
                    body(b,j.find('child').get('link'),j)
            return b

        palm = body(world, f'{side}_hand_palm_link')
        palm.attrib.update(urdf_pose(with_hands.find(f'joint[@name="{side}_hand_palm_joint"]/origin')))
        ee=ET.SubElement(palm,'body',name='eef',pos=f'0.095 {-0.05 if side=="left" else 0.05} 0')
        for name in ('grip_site','grip_site_cylinder','ee','ee_x','ee_y','ee_z'):
            ET.SubElement(ee,'site',name=name,size='0.004',rgba='0 0 0 0',group='2')
        ET.SubElement(palm,'site',name='ft_frame',size='0.001',rgba='0 0 0 0')
        sensor=ET.SubElement(root,'sensor')
        ET.SubElement(sensor,'force',name='force_ee',site='ft_frame')
        ET.SubElement(sensor,'torque',name='torque_ee',site='ft_frame')
        from g1_taxel_layout import add_touch_sensors
        add_touch_sensors(root, side)
        write_xml(root,ASSETS/f'grippers/dex3_1_{side}.xml')
        record(urdf_path,hand_dir/f'dex3_1_{letter}.urdf')

    robot=ET.parse(AMO/'g1_29dof.xml').getroot()
    robot.set('model','G1 29-DOF with Dex3-1 mounting points')
    robot.find('compiler').attrib.pop('meshdir',None)
    for tag in ('keyframe','default','size'):
        for e in robot.findall(tag): robot.remove(e)
    world=robot.find('worldbody');pelvis=world.find('body')
    for extra in robot.findall('worldbody')[1:]: robot.remove(extra)
    for e in list(world):
        if e is not pelvis: world.remove(e)
    for j in world.findall('.//joint'):
        for k,v in dict(type='hinge',damping='2',frictionloss='0.2',armature='0',actuatorfrclimited='true').items():
            j.attrib.setdefault(k,v)
    hardware=ET.parse(SOURCE/'robots/g1_description/g1_29dof.urdf').getroot()
    record(SOURCE/'robots/g1_description/g1_29dof.urdf',out/'g1_29dof.urdf')
    record(SOURCE/'robots/g1_description/g1_29dof_with_hand.urdf',out/'g1_29dof_with_hand.urdf')
    # Restore the true upper-body frames. AMO had shifted the waist pivot and
    # shoulders while adding wrist DOFs; limits alone do not verify kinematics.
    for joint in hardware.findall('joint'):
        name=joint.get('name')
        if not any(part in name for part in ('waist_','shoulder_','elbow_','wrist_')): continue
        target=world.find(f'.//joint[@name="{name}"]')
        if target is None: continue
        b=world.find(f'.//body[@name="{joint.find("child").get("link")}"]')
        b.attrib.pop('euler',None)
        b.attrib.update(urdf_pose(joint.find('origin')))
        target.set('axis',joint.find('axis').get('xyz'))
        limit=joint.find('limit')
        target.set('range',f'{limit.get("lower")} {limit.get("upper")}')
    for part in ('logo','head'):
        pose=urdf_pose(hardware.find(f'joint[@name="{part}_joint"]/origin'))
        for geom in world.findall(f'.//geom[@mesh="{part}_link"]'):
            geom.attrib.pop('euler',None)
            geom.attrib.update(pose)
    # AMO's deployment MJCF omitted most body collisions. Restore the official
    # URDF collision shapes before allowing the arms to interact with a kitchen.
    for b in world.findall('.//body'):
        name=b.get('name')
        link=hardware.find(f'link[@name="{name}"]')
        if link is None: continue
        for g in list(b.findall('geom')):
            if g.get('group','0')=='0': b.remove(g)
        for i,element in enumerate(link.findall('collision')):
            origin=element.find('origin')
            attrs=dict(name=f'{name}_collision_{i}',group='0',density='0',
                       contype='1',conaffinity='1',solref='0.008 1',
                       solimp='0.99 0.999 0.001',priority='1')
            if origin is not None:
                attrs.update(pos=origin.get('xyz','0 0 0'),euler=origin.get('rpy','0 0 0'))
            shape=list(element.find('geometry'))[0]
            attrs['type']=shape.tag
            if shape.tag=='mesh': attrs['mesh']=Path(shape.get('filename')).stem
            elif shape.tag=='sphere': attrs['size']=shape.get('radius')
            elif shape.tag=='cylinder': attrs['size']=f"{shape.get('radius')} {float(shape.get('length'))/2}"
            elif shape.tag=='box': attrs['size']=' '.join(str(float(x)/2) for x in shape.get('size').split())
            else: raise ValueError(f'Unsupported collision shape: {shape.tag}')
            ET.SubElement(b,'geom',**attrs)
    # The AMO MJCF fuses the head into the torso body.
    torso=world.find('.//body[@name="torso_link"]')
    head=torso.find('geom[@mesh="head_link"]')
    if head is not None:
        attrs=head.attrib.copy()
        attrs.update(name='head_link_collision_0',group='0',contype='1',conaffinity='1',
                     solref='0.008 1',solimp='0.99 0.999 0.001',priority='1')
        ET.SubElement(torso,'geom',**attrs)
    for side in ('left','right'):
        wrist=world.find(f'.//body[@name="{side}_wrist_yaw_link"]')
        # Remove the old combined rubber-hand inertia before mounting a separate palm.
        wrist.remove(wrist.find('inertial'))
        wrist.insert(0,inertial(hardware.find(f'link[@name="{side}_wrist_yaw_link"]')))
        for g in list(wrist.findall('geom')):
            if 'rubber_hand' in g.get('mesh',''): wrist.remove(g)
        for b in list(wrist.findall('body')):
            if 'rubber_hand' in b.get('name',''): wrist.remove(b)
        ET.SubElement(wrist,'body',name=f'{side}_eef')
    asset=robot.find('asset')
    for e in list(asset):
        if e.tag!='mesh' or 'rubber_hand' in e.get('name',''): asset.remove(e)
        else:
            record(AMO/'meshes'/e.get('file'), out/'meshes'/e.get('file'))
            e.set('file','meshes/'+e.get('file'))
    from g1_wrist_camera_mounts import attach_mounts, MOUNTS, COMMIT as CAMERA_COMMIT
    attach_mounts(robot)
    write_xml(robot,out/'robot.xml')
    for name in ('amo_jit.pt','adapter_jit.pt','adapter_norm_stats.pt','LICENSE.AMO','upstream_play_amo.py.txt'):
        record(AMO/name,out/name)
    record(SOURCE/'LICENSE',hand_dir/'LICENSE.Unitree')
    record(AMO/'LICENSE.Unitree',out/'LICENSE.Unitree')
    manifest={'unitree_repository':'https://github.com/unitreerobotics/unitree_ros',
              'unitree_commit':'7d6075f7f58588b189b940130e3edab3c839b2df',
              'amo_repository':'https://github.com/OpenTeleVision/AMO',
              'amo_commit':'34caaf943660e6f9420e35f64e86dd56fb51dd0e',
              'notes':['Dex3-1 URDF inertia, axes, joint limits and collision geometry retained.',
                       'Hand joint damping/friction/armature and motor torque limits specified for simulation.',
                       'Removed rubber hand and its fused inertia; retained bare wrist inertia.',
                       'Upper-body joint frames, axes and position limits restored from official G1 URDF.',
                       'Dex3-1 palm mount transform read from the official combined G1/hand URDF.',
                       'Restored official G1 body collision shapes omitted by the AMO deployment model.',
                       'Stiffened body and hand contacts for manipulation (solref 0.008, solimp 0.99/0.999).',
                       'Added hand end-effector sites, force sensors, and RoboSuite mounting bodies.',
                       'Added 33 virtual tactile sites per hand; g1_tactile.SimTaxels bins actual contacts once per link on estimated skin regions, without native touch reprojection or factory calibration.'],
              'source_files':sources}
    manifest['generated_files']={str(p.relative_to(ASSETS)):hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in [out/'robot.xml',ASSETS/'grippers/dex3_1_left.xml',ASSETS/'grippers/dex3_1_right.xml',
                                           ASSETS/'grippers/dex3_1_tactile_layout.json']}
    camera_config=json.loads((MOUNTS/'wrist_cameras.json').read_text())
    manifest['wrist_camera_mounts']={'profile':camera_config['profile'],
                                   'config':'camera_mounts/wrist_cameras.json','source_commit':CAMERA_COMMIT}
    for path in [*MOUNTS.glob('*.obj'),MOUNTS/'wrist_cameras.json',MOUNTS/'cad_measurements.json']:
        manifest['generated_files'][str(path.relative_to(ASSETS))]=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'SOURCES.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Built G1 29-DOF and two official Dex3-1 hands.')


if __name__=='__main__': main()
