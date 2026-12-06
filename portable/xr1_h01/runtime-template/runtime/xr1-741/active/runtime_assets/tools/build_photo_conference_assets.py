"""Build deterministic mesh/texture assets for the desktop meeting-room photo.

No photograph is used as a texture. Geometry and materials are approximate,
measured from image proportions, not a calibrated scan. Runtime needs no mesh
library. Room/table dimensions and furniture placements live in layout000.yaml.
"""
from pathlib import Path
import hashlib
import json
import math
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / 'robocasa/robocasa/models/assets'
DEST = ROOT / 'fixtures/photo_conference'


def s(values):
    return ' '.join(f'{float(x):.8g}' for x in values)


class Mesh:
    def __init__(self):
        self.v, self.f = [], []

    def add(self, vertices, faces):
        start = len(self.v)
        self.v.extend(np.asarray(vertices).tolist())
        self.f.extend([[start + i for i in face] for face in faces])

    def box(self, center, size):
        v = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                      [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]]) * np.array(size)/2 + center
        f = [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
             [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
        self.add(v, f)

    def tube(self, points, radius, sides=10):
        pts = np.asarray(points, float)
        vertices = []
        for i, point in enumerate(pts):
            tangent = pts[min(i+1,len(pts)-1)]-pts[max(i-1,0)]
            tangent /= np.linalg.norm(tangent)
            axis = np.array([0.,0.,1.]) if abs(tangent[2]) < .9 else np.array([1.,0.,0.])
            u = np.cross(tangent,axis);u /= np.linalg.norm(u)
            v = np.cross(tangent,u)
            vertices.extend([point+radius*(np.cos(t)*u+np.sin(t)*v)
                             for t in np.linspace(0,2*np.pi,sides,endpoint=False)])
        faces = []
        for i in range(len(pts)-1):
            for j in range(sides):
                a=i*sides+j;b=i*sides+(j+1)%sides;c=b+sides;d=a+sides
                faces.extend([[a,b,c],[a,c,d]])
        for j in range(1,sides-1):
            faces.append([0,j+1,j]);k=(len(pts)-1)*sides
            faces.append([k,k+j,k+j+1])
        self.add(vertices,faces)

    def ellipsoid(self, center, radius, rows=10, cols=24):
        vertices=[]
        for i in range(rows+1):
            theta=np.pi*i/rows
            for j in range(cols):
                phi=2*np.pi*j/cols
                vertices.append(np.asarray(center)+np.asarray(radius)*
                    [np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)])
        faces=[]
        for i in range(rows):
            for j in range(cols):
                a=i*cols+j;b=i*cols+(j+1)%cols;c=b+cols;d=a+cols
                if i>0:faces.append([a,b,d])
                if i<rows-1:faces.append([b,c,d])
        self.add(vertices,faces)

    def save(self, path):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('\n'.join(['# Procedural geometry; meters']+
            ['v '+s(v) for v in self.v]+['f '+' '.join(str(i+1) for i in f) for f in self.f])+'\n')


def rounded_slab(path, width, depth, thickness, radius):
    outline=[]
    for x,y,start in [(width/2-radius,depth/2-radius,0),
                       (-width/2+radius,depth/2-radius,90),
                       (-width/2+radius,-depth/2+radius,180),
                       (width/2-radius,-depth/2+radius,270)]:
        for degrees in np.linspace(start,start+90,13):
            t=np.deg2rad(degrees);outline.append([x+radius*np.cos(t),y+radius*np.sin(t)])
    n=len(outline);v=[[x,y,z] for z in (-thickness/2,thickness/2) for x,y in outline]
    f=[]
    for i in range(1,n-1):f.extend([[0,i+1,i],[n,n+i,n+i+1]])
    for i in range(n):
        j=(i+1)%n;f.extend([[i,j,n+j],[i,n+j,n+i]])
    m=Mesh();m.add(v,f);m.save(path)


def xml_model(name, bbox_center, bbox_size):
    root=ET.Element('mujoco',model=name)
    ET.SubElement(root,'compiler',angle='radian')
    asset=ET.SubElement(root,'asset')
    world=ET.SubElement(root,'worldbody')
    body=ET.SubElement(ET.SubElement(world,'body'),'body',name='object')
    ET.SubElement(body,'geom',name='reg_main',type='box',pos=s(bbox_center),size=s(np.array(bbox_size)/2),
                  group='1',contype='0',conaffinity='0',rgba='0 0 0 0',mass='0')
    return root,asset,body


def geom(body,name,kind,pos,size=None,material=None,collision=False,**kwargs):
    a=dict(name=name,type=kind,pos=s(pos),group='0' if collision else '1',
           contype='1' if collision else '0',conaffinity='1' if collision else '0',mass='0')
    if size is not None:a['size']=s(size)
    if material:a['material']=material
    if collision:a.update(rgba='0.6 0.2 0.1 0',friction='0.8 0.01 0.001',solref='0.006 1')
    a.update({k:str(v) for k,v in kwargs.items()})
    return ET.SubElement(body,'geom',a)


def solid(body,name,pos,size,material,collision=True,**kwargs):
    geom(body,name,'box',pos,np.asarray(size)/2,material,**kwargs)
    if collision:geom(body,name+'_collision','box',pos,np.asarray(size)/2,collision=True,**kwargs)


def material(asset,name,rgba,**kwargs):
    ET.SubElement(asset,'material',name=name,rgba=s(rgba),**{k:str(v) for k,v in kwargs.items()})


def save_xml(root,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    ET.indent(root,space='  ')
    ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)


def textures():
    folder=DEST/'textures';folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261014)
    # Four alternating 50 cm carpet tiles in a seamless one-meter square.
    n=1024;y,x=np.indices((n,n));tile=n//2
    horizontal=(x//tile+y//tile)%2==0
    coord=np.where(horizontal,y,x)
    grain=rng.normal(0,5,(n,n))
    threads=9*np.sin(coord*2*np.pi/5)+4*np.sin(coord*2*np.pi/17)
    tone=np.where(horizontal,104,93)+threads+grain
    seam=((x%tile<2)|(y%tile<2));tone[seam]-=12
    rgb=np.clip(tone[...,None]*np.array([1.,.99,.97]),0,255).astype('uint8')
    Image.fromarray(rgb).save(folder/'carpet.png')
    y,x=np.indices((256,256));tone=145+10*np.sin(x*np.pi)+7*np.cos(y*2*np.pi/3)+rng.normal(0,3,(256,256))
    Image.fromarray(np.clip(tone[...,None]*[.98,1.,.97],0,255).astype('uint8')).save(folder/'chair_weave.png')


def chair():
    folder=DEST/'chair'
    frame,fabric,metal,rubber=[Mesh() for _ in range(4)]
    frame.ellipsoid([0,0,.424],[.255,.235,.038])
    fabric.ellipsoid([0,.007,.47],[.247,.232,.057])
    metal.tube([[0,0,.115],[0,0,.41]],.032)
    rubber.ellipsoid([0,0,.365],[.10,.13,.032])
    for theta in np.linspace(0,2*np.pi,5,endpoint=False):
        a=np.array([np.cos(theta),np.sin(theta),0.])
        frame.tube([[0,0,.16],a*.15+[0,0,.11],a*.315+[0,0,.066]],.023)
        p=a*.315+[0,0,.045]
        # Paired caster wheels, axis tangent to the radial spoke.
        tangent=np.array([-a[1],a[0],0.])
        for sign in [-1,1]:rubber.tube([p+tangent*(sign*.019-.008),p+tangent*(sign*.019+.008)],.043,14)
    def back(u,t):
        width=.25*(.92+.08*np.sin(np.pi*t))
        return np.array([u*width,-.235-.105*t+.048*np.sin(np.pi*t)+.035*u*u,.50+.57*t])
    rows,cols=16,12;v=[]
    for layer in [-.003,.003]:
        for i in range(rows+1):
            for j in range(cols+1):v.append(back(2*j/cols-1,i/rows)+[0,layer,0])
    count=(rows+1)*(cols+1);f=[]
    for i in range(rows):
        for j in range(cols):
            a=i*(cols+1)+j;b=a+1;c=b+cols+1;d=a+cols+1
            f.extend([[a,c,b],[a,d,c],[a+count,b+count,c+count],[a+count,c+count,d+count]])
    boundary=list(range(cols+1))+[i*(cols+1)+cols for i in range(1,rows+1)]+list(range(rows*(cols+1)+cols-1,rows*(cols+1)-1,-1))+[i*(cols+1) for i in range(rows-1,0,-1)]
    for a,b in zip(boundary,boundary[1:]+boundary[:1]):f.extend([[a,b,b+count],[a,b+count,a+count]])
    fabric.add(v,f)
    for u in [-1,1]:frame.tube([back(u,t) for t in np.linspace(0,1,20)],.014)
    for t in [0,1]:frame.tube([back(u,t) for u in np.linspace(-1,1,20)],.014)
    for sign in [-1,1]:
        frame.tube([[sign*.12,-.1,.395],[sign*.18,-.3,.55],[sign*.18,-.345,.75],
                    [sign*.13,-.38,.94]],.017)
        frame.tube([[sign*.22,-.10,.42],[sign*.285,-.10,.57],[sign*.285,-.04,.68]],.021)
        frame.ellipsoid([sign*.286,.015,.698],[.045,.165,.022])
    frame.tube([[-.205,-.32,.66],[0,-.355,.62],[.205,-.32,.66]],.015)
    root,asset,body=xml_model('photo_office_chair',[0,-.035,.54],[.71,.79,1.08])
    ET.SubElement(asset,'texture',name='chair_fabric_tex',type='2d',file='../textures/chair_weave.png')
    material(asset,'ivory_frame',[.70,.73,.69,1],specular='.2',shininess='.2')
    material(asset,'gray_mesh',[.87,.90,.86,1],texture='chair_fabric_tex',texuniform='true',texrepeat='12 12',specular='.02')
    material(asset,'steel',[.39,.42,.42,1],specular='.65',shininess='.5')
    material(asset,'casters',[.035,.04,.04,1],specular='.1')
    for name,m,mat in [('frame',frame,'ivory_frame'),('fabric',fabric,'gray_mesh'),('metal',metal,'steel'),('wheels',rubber,'casters')]:
        m.save(folder/(name+'.obj'))
        ET.SubElement(asset,'mesh',name=name,file=name+'.obj')
        geom(body,name,'mesh',[0,0,0],material=mat,mesh=name)
    # Mass belongs only to collision shapes, never to the visual mesh copies.
    # Total 12 kg. Five support points approximate casters without wheel joints.
    geom(body,'seat_collision','box',[0,0,.45],[.24,.22,.065],collision=True,mass=3.6)
    geom(body,'back_collision','box',[0,-.28,.79],[.25,.036,.28],collision=True,mass=2.,euler='.14 0 0')
    for sign in [-1,1]:
        geom(body,f'arm_{sign}_collision','box',[sign*.286,.01,.69],[.045,.165,.035],collision=True,mass=.6)
    geom(body,'base_collision','cylinder',[0,0,.14],[.28,.025],collision=True,mass=3.)
    geom(body,'stem_collision','cylinder',[0,0,.28],[.055,.15],collision=True,mass=.2)
    for i,theta in enumerate(np.linspace(0,2*np.pi,5,endpoint=False)):
        geom(body,f'caster_{i}_collision','ellipsoid',
             [.315*np.cos(theta),.315*np.sin(theta),.045],[.043,.043,.043],collision=True,
             mass=.4,friction='0.18 0.003 0.001',priority=1,condim=6)
    save_xml(root,folder/'model.xml')


def table():
    folder=DEST/'table';folder.mkdir(parents=True,exist_ok=True)
    rounded_slab(folder/'top.obj',4.,1.2,.04,.12)
    root,asset,body=xml_model('photo_conference_table',[0,0,0],[4.,1.2,.75])
    material(asset,'white_laminate',[.87,.88,.84,1],specular='.2',shininess='.25')
    material(asset,'white_base',[.76,.78,.74,1],specular='.1')
    material(asset,'cable_black',[.025,.03,.03,1],specular='.1')
    ET.SubElement(asset,'mesh',name='rounded_tabletop',file='top.obj')
    geom(body,'top_visual','mesh',[0,0,.355],material='white_laminate',mesh='rounded_tabletop')
    geom(body,'top_collision','mesh',[0,0,.355],mesh='rounded_tabletop',collision=True,mass=35.)
    for index,x in enumerate([-1.3,1.3]):
        geom(body,f'pedestal_{index}','box',[x,0,-.0175],[.095,.345,.3575],'white_base')
        geom(body,f'pedestal_{index}_collision','box',[x,0,-.0175],[.095,.345,.3575],
             collision=True,mass=10.,friction='0.5 0.01 0.001',priority=1)
    geom(body,'under_table_beam','box',[0,0,.23],[1.45,.065,.07],'white_base')
    geom(body,'under_table_beam_collision','box',[0,0,.23],[1.45,.065,.07],collision=True,mass=5.)
    for index,x in enumerate([-1.06,.90]):
        solid(body,f'cable_tray_{index}',[x,0,.377],[1.30,.064,.006],'cable_black')
        for j in range(7):solid(body,f'cable_module_{index}_{j}',[x-.53+j*.177,0,.386],[.06,.052,.017],'cable_black')
    save_xml(root,folder/'model.xml')


def props():
    """Independent rigid bodies, with origins at their bottom support planes.

    Placement and free joints are supplied by the native Accessory fixture API.
    Caps, protruding tissue and headset strap move with their respective object.
    """
    root,asset,body=xml_model('photo_water_bottle',[0,0,.101],[.061,.061,.202])
    material(asset,'water',[.48,.71,.82,.65],specular='.55',shininess='.7')
    material(asset,'cap',[.16,.39,.70,1],specular='.2')
    material(asset,'label',[.60,.77,.90,1])
    geom(body,'bottle','cylinder',[0,0,.09],[.03,.09],'water')
    geom(body,'label','cylinder',[0,0,.075],[.0305,.036],'label')
    geom(body,'cap','cylinder',[0,0,.188],[.019,.014],'cap')
    geom(body,'bottle_collision','cylinder',[0,0,.09],[.0305,.09],collision=True,mass=.485)
    geom(body,'cap_collision','cylinder',[0,0,.188],[.019,.014],collision=True,mass=.015)
    save_xml(root,DEST/'props/bottle/model.xml')

    root,asset,body=xml_model('photo_tissue_box',[0,0,.05],[.125,.088,.10])
    material(asset,'tissue_box',[.39,.29,.57,1])
    material(asset,'tissue',[.92,.94,.91,1])
    geom(body,'box','box',[0,0,.0365],[.0625,.044,.0365],'tissue_box')
    geom(body,'box_collision','box',[0,0,.0365],[.0625,.044,.0365],collision=True,mass=.178)
    geom(body,'tissue','box',[0,0,.0825],[.0275,.01,.0175],'tissue',euler='.2 0 .2')
    geom(body,'tissue_collision','box',[0,0,.0825],[.0275,.01,.0175],
         collision=True,mass=.002,euler='.2 0 .2')
    save_xml(root,DEST/'props/tissues/model.xml')

    root,asset,body=xml_model('photo_drink_can',[0,0,.059],[.056,.056,.118])
    material(asset,'gold_can',[.85,.61,.13,1],specular='.6',shininess='.5')
    geom(body,'can','cylinder',[0,0,.059],[.028,.059],'gold_can')
    geom(body,'can_collision','cylinder',[0,0,.059],[.028,.059],collision=True,mass=.33,
         friction='0.6 0.006 0.0005')
    save_xml(root,DEST/'props/can/model.xml')

    root,asset,body=xml_model('photo_vr_headset',[.0675,0,.048],[.365,.17,.096])
    material(asset,'headset',[.055,.065,.06,1],specular='.15')
    geom(body,'headset','ellipsoid',[0,0,.048],[.115,.085,.048],'headset')
    geom(body,'strap','ellipsoid',[.16,0,.024],[.09,.075,.014],'headset')
    geom(body,'headset_collision','ellipsoid',[0,0,.048],[.115,.085,.048],collision=True,mass=.42)
    geom(body,'strap_collision','ellipsoid',[.16,0,.024],[.09,.075,.014],collision=True,mass=.08)
    save_xml(root,DEST/'props/headset/model.xml')


def shell():
    folder=DEST/'shell';L,D,H=6.8,4.6,2.75
    root,asset,body=xml_model('photo_conference_shell',[0,0,0],[L,D,H])
    mats={'wall':[.91,.92,.89,1],'blinds':[.72,.74,.71,1],'frame':[.11,.14,.14,1],
          'glass':[.17,.33,.34,.38],'screen':[.04,.045,.044,1],'screen_frame':[.06,.065,.063,1],
          'ceiling':[.88,.89,.86,1],'grid':[.62,.65,.62,1],'led':[1.,1.,.98,1],
          'background_wall':[.40,.51,.49,1],
          'dark_furniture':[.065,.10,.10,1],'baseboard':[.37,.39,.37,1]}
    for name,color in mats.items():
        emission=.8 if name=='led' else .12 if name=='ceiling' else .04 if name in ('wall','blinds') else 0.
        material(asset,name,color,specular='.1',emission=emission)
    # Source world coordinates to centered shell coordinates.
    def p(x,y,z):return [x-L/2,y+D/2,z-H/2]
    solid(body,'wall_tv',p(-.03,-D/2,H/2),[.06,D,H],'wall')
    solid(body,'wall_aisle',p(L/2,-D-.03,H/2),[L,.06,H],'wall')
    # Door opening near the camera side.
    solid(body,'wall_entry',p(L+.03,-1.55,H/2),[.06,3.1,H],'wall')
    solid(body,'entry_header',p(L+.03,-3.85,2.54),[.06,1.5,.42],'wall')
    solid(body,'baseboard_tv',p(.015,-D/2,.055),[.025,D,.11],'baseboard')
    solid(body,'baseboard_aisle',p(L/2,-D+.012,.055),[L,.025,.11],'baseboard')
    # Glass partition with five bays and varied roller-blind drops.
    spans=[.30,1.55,2.80,4.05,5.30,6.55]
    for i in range(5):
        x=(spans[i]+spans[i+1])/2
        solid(body,f'glass_{i}',p(x,.02,1.35),[1.21,.016,2.58],'glass')
        bottom=[1.62,1.61,1.56,1.86,1.9][i]
        solid(body,f'blind_{i}',p(x,-.033,(bottom+H)/2),[1.215,.018,H-bottom],'blinds')
        solid(body,f'blind_rail_{i}',p(x,-.047,bottom),[1.225,.028,.024],'ceiling')
    for i,x in enumerate(spans):solid(body,f'glass_mullion_{i}',p(x,-.005,1.37),[.055,.08,2.74],'frame')
    for z in [.065,2.70]:solid(body,f'glass_frame_{z}',p(3.425,-.005,z),[6.3,.08,.07],'frame')
    # An uncalibrated darker adjacent-room impression behind the partition.
    solid(body,'background_wall',p(3.4,1.6,1.3),[6.8,.03,2.6],'background_wall',False)
    solid(body,'background_table',p(3.3,.95,.75),[4.2,.65,.04],'dark_furniture',False)
    for i,x in enumerate([1.4,2.15,2.9,3.65,4.4,5.15]):
        solid(body,f'background_chair_{i}',p(x,1.12,.92),[.38,.06,.46],'dark_furniture',False)
    # Ceiling tile grid and bright flat light panels.
    solid(body,'ceiling',p(L/2,-D/2,H+.025),[L,D,.05],'ceiling')
    for i,x in enumerate(np.arange(0,L,.6)):solid(body,f'ceiling_grid_x_{i}',p(x,-D/2,H-.007),[.012,D,.009],'grid',False)
    for i,y in enumerate(np.arange(-D,0,.6)):solid(body,f'ceiling_grid_y_{i}',p(L/2,y,H-.007),[L,.012,.009],'grid',False)
    for i,(x,y) in enumerate([(1.2,-.95),(3.5,-.95),(5.8,-.95),(1.2,-3.35),(3.5,-3.35),(5.8,-3.35)]):
        solid(body,f'light_panel_{i}',p(x,y,H-.015),[1.12,.55,.012],'led',False)
    for i,(x,y) in enumerate([(2.25,-1.05),(4.75,-3.2)]):
        solid(body,f'aircon_outer_{i}',p(x,y,H-.02),[.56,.56,.028],'wall',False)
        for j in range(5):
            r=.22-j*.03
            for a,b in [(r,0),(-r,0),(0,r),(0,-r)]:
                sz=[.008,2*r,.009] if a else [2*r,.008,.009]
                solid(body,f'aircon_{i}_{j}_{a}_{b}',p(x+a,y+b,H-.04),sz,'grid',False)
    # Display faces into the room from the left wall, with a rolling stand.
    solid(body,'display_frame',p(.13,-2.02,1.52),[.065,1.85,1.07],'screen_frame')
    solid(body,'display_screen',p(.166,-2.02,1.52),[.004,1.77,.99],'screen',False)
    solid(body,'display_camera',p(.166,-2.02,2.095),[.08,.08,.055],'screen_frame',False)
    for y in [-2.6,-1.44]:
        solid(body,f'display_stand_{y}',p(.20,y,.52),[.06,.04,.99],'screen_frame')
        solid(body,f'display_foot_{y}',p(.26,y,.06),[.45,.085,.08],'frame')
    # Three soft overhead lights plus the arena's existing directional light.
    for i,(x,y) in enumerate([(1.4,-2.5),(3.5,-2.3),(5.8,-2.5)]):
        ET.SubElement(body,'light',name=f'office_light_{i}',pos=s(p(x,y,2.65)),dir='0 0 -1',
                      diffuse='.34 .34 .32',ambient='.035 .035 .035',specular='.07 .07 .07',
                      directional='false',castshadow='false',attenuation='1 .05 .02')
    # Fixed architecture retains default collision density; its mass does not
    # participate in dynamics, but MuJoCo still needs a nonzero body inertia.
    for shape in body.findall('geom'):
        if shape.get('contype') == '1':
            shape.attrib.pop('mass', None)
    save_xml(root,folder/'model.xml')


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    textures();chair();table();props();shell()
    source=Path('/home/wbc/桌面/20261014-004925.jpg')
    manifest=dict(profile='photo_conference_20261014_v2_dynamic',source_photo=str(source),
                  photo_sha256=hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None,
                  description='Approximate geometry reconstructed from one photo; dimensions not measured.',
                  nominal_room_m=[6.8,4.6,2.75],nominal_table_m=[4.,1.2,.75],
                  dynamics=dict(table_mass_kg=60.,chair_mass_kg=12.,bottle_mass_kg=.5,
                                tissues_mass_kg=.18,can_mass_kg=.33,headset_mass_kg=.5,
                                note='Estimated masses, not measured. Mass only on collision geometry.'),
                  chairs='Free rigid bodies with five low-friction caster contacts; wheels not articulated.',
                  glass='Tinted transparency with approximate background furnishings, not ray-traced reflections.',
                  assets={str(p.relative_to(DEST)):hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(DEST.rglob('*')) if p.is_file() and p.name!='provenance.json'})
    (DEST/'provenance.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print('Built photo conference assets:',DEST)


if __name__=='__main__':main()
