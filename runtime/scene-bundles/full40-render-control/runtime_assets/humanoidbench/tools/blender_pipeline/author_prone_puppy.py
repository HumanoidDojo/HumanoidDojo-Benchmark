"""Replace the shared H06/H09 bear with a narrow-waist prone plush puppy."""
import bpy,json,math,itertools
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];path=R/'source/blender_master/reference_apartment.blend'
bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_prone_puppy_v1'):raise SystemExit('Already authored')
root=next(o for o in s.objects if o.get('task_instance')=='H_doll_floor')
removed={o.get('task_instance') for o in root.children_recursive if o.get('sim_body')}
for ob in list(root.children_recursive):bpy.data.objects.remove(ob,do_unlink=True)
root.location.z=.2805
root['mass']=.16;root['hb_plush_total_mass']=.22;root['asset_id']='prone_spaniel_plush';root['grasp']=(0,0,.085)
root['hb_friction']=(1.2,.01,.001);root['hb_deformation_model']='Light joint compliance; no continuum compression'
root['hb_waist_width_m']=.094

def material(name,color,rough=.83,fabric=True):
 m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;p=n.get('Principled BSDF');p.inputs['Base Color'].default_value=(*color,1);p.inputs['Roughness'].default_value=rough
 if fabric:
  p.inputs['Sheen Weight'].default_value=.27
  uv=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=160;noise.inputs['Detail'].default_value=2;l.new(uv.outputs['UV'],noise.inputs['Vector'])
  ramp=n.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(*[c*.78 for c in color],1);ramp.color_ramp.elements[1].color=(*[min(1,c*1.13) for c in color],1);l.new(noise.outputs['Fac'],ramp.inputs[0]);l.new(ramp.outputs[0],p.inputs['Base Color'])
  bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.32;bump.inputs['Distance'].default_value=.0007;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],p.inputs['Normal'])
 return m
cream=material('Puppy_cream_velour',(.70,.57,.40));white=material('Puppy_ivory_velour',(.89,.83,.69));tan=material('Puppy_caramel_velour',(.28,.105,.033));dark=material('Puppy_stitched_dark',(.028,.012,.008));eye=material('Puppy_polished_eyes',(.012,.007,.004),.16,False);nose=material('Puppy_soft_nose',(.025,.014,.010),.34,False)

def ell(name,parent,pos,size,mat,collision=True,rot=None):
 bpy.ops.mesh.primitive_uv_sphere_add(segments=40,ring_count=24,radius=1)
 ob=bpy.context.object;ob.name='Puppy '+name;ob.parent=parent;ob.location=pos;ob.scale=size
 if rot:ob.rotation_euler=rot
 ob.data.materials.append(mat)
 for f in ob.data.polygons:f.use_smooth=True
 sub=ob.modifiers.new('Smooth plush contours','SUBSURF');sub.levels=1;sub.render_levels=1
 if collision:ob['hb_collision_type']='ellipsoid'
 else:ob['hb_no_collision']=True
 return ob
# One continuous torso with a visibly tucked-in waist (X is the long axis).
rings=[(-.155,.006,.008,.068),(-.140,.048,.047,.073),(-.115,.066,.060,.078),(-.080,.060,.058,.082),(-.035,.047,.050,.084),(.010,.047,.052,.086),(.050,.067,.062,.087),(.085,.070,.064,.088),(.115,.043,.047,.090),(.130,.005,.008,.090)]
verts=[];faces=[];N=48
for x,ry,rz,z in rings:
 for j in range(N):
  a=2*math.pi*j/N;verts.append((x,ry*math.cos(a),z+rz*math.sin(a)))
for i in range(len(rings)-1):
 for j in range(N):a=i*N+j;b=i*N+(j+1)%N;faces.append((a,b,b+N,a+N))
faces += [tuple(range(N-1,-1,-1)),tuple((len(rings)-1)*N+j for j in range(N))]
mesh=bpy.data.meshes.new('Puppy sculpted tapered torso');mesh.from_pydata(verts,[],faces);mesh.update();body=bpy.data.objects.new('Puppy narrow waist body',mesh);s.collection.objects.link(body);body.parent=root;body.data.materials.append(cream);body['hb_no_collision']=True
uv=mesh.uv_layers.new(name='UVMap')
for poly in mesh.polygons:
 poly.use_smooth=True
 for li in poly.loop_indices:
  vi=mesh.loops[li].vertex_index;uv.data[li].uv=(vi%N/N,vi//N/(len(rings)-1))
sub=body.modifiers.new('Softly sculpted silhouette','SUBSURF');sub.levels=2
for name,pos,size in [('hindquarters',(-.11,0,.078),(.055,.062,.057)),('waist',(-.025,0,.084),(.052,.047,.050)),('chest',(.065,0,.087),(.055,.065,.060))]:
 ob=ell(name+' collision',root,pos,size,cream);ob['hb_collision_only']=True;ob.hide_render=True
# Paws rest on the seat. The narrow mid-body stays clear on both sides.
for side in [-1,1]:
 ell('extended foreleg',root,(.090,side*.061,.029),(.065,.022,.026),white)
 ell('front paw',root,(.147,side*.061,.026),(.038,.028,.026),white)
 ell('folded hind leg',root,(-.110,side*.058,.037),(.055,.030,.034),cream)
 ell('hind paw',root,(-.142,side*.067,.025),(.031,.028,.025),white)
 for j in [-1,1]:
  ell('embroidered toe seam',root,(.170,side*.061+j*.009,.039),(.009,.0011,.0008),tan,False)
# Lightly compliant head, stable lying pose.
head=bpy.data.objects.new('H_doll_floor_puppy_head',None);s.collection.objects.link(head);head.parent=root;head.location=(.09,0,.115)
for k,v in {'sim_body':True,'task_instance':head.name,'hb_body_id':head.name,'sim_joint':'ball','mass':.06,'range':(0,12),'stiffness':1.4,'damping':.12,'frictionloss':.002,'hb_internal_joint':True,'hb_friction':(1.2,.01,.001)}.items():head[k]=v
ell('rounded head',head,(.022,0,.024),(.067,.064,.064),white)
for side in [-1,1]:
 ell('caramel eye patch',head,(.073,side*.040,.039),(.006,.025,.028),tan,False)
 ell('soft cheek',head,(.065,side*.023,.003),(.039,.029,.027),white)
 ell('expressive eye',head,(.084,side*.038,.046),(.010,.012,.012),eye,False)
 ell('eye catchlight',head,(.092,side*.040,.050),(.002,.002,.002),white,False)
 ear=ell('long floppy ear',head,(.005,side*.071,-.012),(.043,.021,.069),tan,True,(side*.10,side*.12,side*.08))
 # Thin inner fold gives the ears an upholstered seam rather than a flat blob.
 ell('ear fold',head,(.022,side*.083,-.019),(.025,.004,.045),tan,False)
ell('broad muzzle bridge',head,(.068,0,.008),(.035,.031,.029),white)
ell('rounded triangular nose',head,(.101,0,.013),(.014,.019,.012),nose,False)
ell('stitched mouth center',head,(.103,0,-.003),(.0015,.0012,.009),dark,False)
for side in [-1,1]:ell('smile embroidery',head,(.100,side*.011,-.009),(.0016,.012,.0012),dark,False,(side*.1,0,0))
# Curled low tail, contained within the storage-box footprint.
for i in range(5):
 a=i*.3;ell('tail tuft',root,(-.146-.012*math.sin(a),.018+i*.009,.073+i*.008),(.020,.017,.019),tan if i<3 else white,False)
# Back patch is a sculpted low nap surface; does not widen the grasp waist.
ell('caramel saddle patch',root,(-.103,0,.128),(.048,.046,.012),tan,False)
ex=json.loads(s.get('hb_contact_exclusions','[]'));ex=[pair for pair in ex if not set(pair)&removed];ex.append(['H_doll_floor',head.name]);s['hb_contact_exclusions']=json.dumps(ex)
for key in ['hb_task40_resets','hb_layout_overrides']:
 data=json.loads(s.get(key,'{}'))
 for entry in data.values():
  poses=entry.get('poses',{}) if key=='hb_layout_overrides' else entry
  if 'H_doll_floor' in poses:poses['H_doll_floor']['position'][2]=root.location.z
 s[key]=json.dumps(data)
s['hb_prone_puppy_v1']=True
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(path))
# Update task language without changing bindings or the shared task object ID.
p=R/'tasks/catalog40.json';data=json.loads(p.read_text())
for t in data['tasks']:
 if t['id']=='H06':
  t['instruction']='从床边矮软凳上抱起趴姿小狗玩偶，放到床上';t['stages']=['双手从细腰两侧抱起小狗玩偶','放到床上释放'];t['constraints']=['小狗初始趴在矮软凳上','放置后无需保持原姿态']
 if t['id']=='H09':
  t['instruction']='将趴姿小狗玩偶和小玩偶放入收纳箱，再抱箱放到书桌上'
  o=t['scene_overrides']['reference_apartment'];o['instruction']='将矮软凳上的趴姿小狗和左侧台灯桌上的小玩偶放入收纳箱，再抱箱放到书桌上';o['stages']=['抓取与 H06 共用的趴姿小狗入箱','抓取左侧台灯桌的小玩偶入箱','双臂抱箱','放上书桌并释放']
p.write_text(json.dumps(data,ensure_ascii=False,indent=2))
O=R/'artifacts/prone_puppy';O.mkdir(exist_ok=True);(O/'authoring.json').write_text(json.dumps({'body':'H_doll_floor','tasks':['H06','H09'],'waist_width_m':.094,'mass_kg':.22,'support_z_m':.2805,'model':'prone caramel-and-ivory spaniel plush','volumetric_soft_body':False},indent=2))
