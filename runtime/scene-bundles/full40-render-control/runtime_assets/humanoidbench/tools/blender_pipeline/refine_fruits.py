"""Author five individually movable, textured fruits in the Blender masters."""
import bpy,math,json,numpy as np
from pathlib import Path
from PIL import Image,ImageFilter
from mathutils import Vector
R=Path(__file__).resolve().parents[2];T=R/'asset_library/fruits/textures';T.mkdir(parents=True,exist_ok=True)
colors={'apple':(175,37,22),'pear':(166,174,51),'orange':(239,119,12),'lemon':(226,195,26),'banana':(227,199,58)}
# Deterministic UV skin maps shared by Blender, MuJoCo and USD; no baked lighting.
for ki,(kind,col) in enumerate(colors.items()):
 rng=np.random.default_rng(812+ki);N=1024;y,x=np.mgrid[:N,:N]/N
 noise=np.asarray(Image.fromarray(rng.integers(0,255,(N,N),dtype=np.uint8)).filter(ImageFilter.GaussianBlur(9)),dtype=float)-127
 grain=rng.normal(0,2,(N,N));a=np.ones((N,N,3))*col+noise[:,:,None]*.7+grain[:,:,None]
 if kind=='apple':
  blush=(np.sin(x*math.tau*7+.7*np.sin(y*18))+1)/2;a[:,:,0]+=blush*30;a[:,:,1]+=blush*23;a[:,:,2]+=blush*6
 elif kind=='pear':a[:,:,0]+=20*np.sin(y*6);a[:,:,1]+=10*np.cos(x*9)
 elif kind=='banana':
  seams=np.maximum(0,np.cos(x*math.tau*5))**16;a-=seams[:,:,None]*np.array([12,18,19]);ends=np.exp(-((y-.03)/.06)**2)+np.exp(-((y-.97)/.06)**2);a-=ends[:,:,None]*np.array([90,100,40])
 for _ in range(1700 if kind in ['orange','lemon'] else 600):
  u,v=rng.integers(2,N-2,2);r=int(rng.choice([1,1,2]));a[u-r:u+r+1,v-r:v+r+1]+=np.array([18,14,8]) if kind=='apple' else np.array([-22,-26,-12])
 Image.fromarray(np.uint8(np.clip(a,0,255))).save(T/(kind+'.png'))

def material(kind):
 m=bpy.data.materials.get('FruitSkin_'+kind) or bpy.data.materials.new('FruitSkin_'+kind);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*[c/255 for c in colors[kind]],1);b.inputs['Roughness'].default_value={'apple':.28,'pear':.53,'orange':.55,'lemon':.5,'banana':.55}[kind];b.inputs['Coat Weight'].default_value=.12 if kind=='apple' else .02
 im=m.node_tree.nodes.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(T/(kind+'.png')),check_existing=True);m.node_tree.links.new(im.outputs['Color'],b.inputs['Base Color']);return m

def solid(n,col):
 m=bpy.data.materials.get(n) or bpy.data.materials.new(n);m.use_nodes=True;m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(*col,1);return m

def mesh(n,vs,fs,uv,par,ma):
 me=bpy.data.meshes.new(n);me.from_pydata(vs,[],fs);me.update();o=bpy.data.objects.new(n,me);bpy.context.scene.collection.objects.link(o);o.parent=par;o['hb_no_collision']=True;me.materials.append(ma);layer=me.uv_layers.new()
 for p in me.polygons:
  p.use_smooth=True
  for li in p.loop_indices:layer.data[li].uv=uv[me.loops[li].vertex_index]
 return o

def ellipsoid(par,pos,rad):
 bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12,radius=1);o=bpy.context.object;o.name=par.name+'_physical_core';o.parent=par;o.location=pos;o.scale=rad;o.hide_render=True;o['hb_collision_only']=True;o['hb_collision_type']='ellipsoid'

def stem(par,pos):
 bpy.ops.mesh.primitive_cone_add(vertices=12,radius1=.0027,radius2=.0017,depth=.015);o=bpy.context.object;o.name=par.name+'_fruit_stalk';o.parent=par;o.location=pos;o.rotation_euler=(.15,.24,0);o['hb_no_collision']=True;o.data.materials.append(solid('FruitStem_brown',(.075,.035,.012)))
for key in ['reference_apartment']:
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get('hb_real_fruits'):continue
 O={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')};ref=key=='reference_apartment';z=.605 if ref else 1.1775879
 positions=[(7.9,3.35),(7.9,3.12),(7.9,2.91),(8.08,3.04),(8.08,3.36)] if ref else [(9.92,9.78),(9.92,9.56),(10.10,9.45),(10.10,9.66),(10.10,9.90)]
 mats={k:material(k) for k in colors}
 for k,(kind,xy) in enumerate(zip(colors,positions)):
  name='H_fruit' if k==0 else 'H_fruit_'+kind
  if k==0:
   root=O[name]
   for c in list(root.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
   if 'hb_seed' in root:del root['hb_seed']
  else:root=bpy.data.objects.new(name,None);s.collection.objects.link(root)
  root.location=(*xy,z-.00002);root.rotation_mode='QUATERNION';root.rotation_quaternion=(1,0,0,0)
  for a,v in dict(sim_body=True,task_instance=name,hb_body_id=name,sim_joint='free',mass=[.17,.18,.16,.11,.13][k],hb_friction=[.85,.006,.0002],asset_id='realistic_fruit_'+kind).items():root[a]=v
  vs=[];uv=[];fs=[];N=64;M=40
  for j in range(M+1):
   v=j/M;t=math.pi*v
   for i in range(N+1):
    u=i/N;a=math.tau*u
    if kind=='apple':
     rr=.041*math.sin(t)*(1+.045*math.cos(5*a)*math.sin(t));zz=.040*(1-math.cos(t));zz-=.008*math.exp(-((t-math.pi)/.29)**2);xx=rr*math.cos(a);yy=rr*math.sin(a)
    elif kind=='pear':
     zz=.105*v;rr=.041*math.sin(t)**.65*(1-.60*v+.13*math.sin(t*2));xx=rr*math.cos(a);yy=rr*math.sin(a)
    elif kind=='orange':
     rr=.039*math.sin(t)*(1+.004*math.sin(23*a)*math.sin(t*19));xx=rr*math.cos(a);yy=rr*math.sin(a);zz=.037*(1-math.cos(t))
    elif kind=='lemon':
     xx=.057*math.cos(t);rr=.031*math.sin(t)**.8;yy=rr*math.cos(a);zz=.031+rr*math.sin(a)
    else:
     # Curved individual banana, tapered pentagonal cross-section.
     xx=.155*(v-.5);cy=.035*(1-(2*v-1)**2);rr=.017*math.sin(math.pi*(.05+.9*v))**.65*(1+.05*math.cos(5*a));yy=cy+rr*math.cos(a);zz=.018+rr*math.sin(a)
    vs.append((xx,yy,zz));uv.append((u,v))
  for j in range(M):
   for i in range(N):a=j*(N+1)+i;fs.append((a,a+1,a+N+2,a+N+1))
  mesh(name+'_detailed_skin',vs,fs,uv,root,mats[kind])
  if kind=='apple':ellipsoid(root,(0,0,.036),(.039,.039,.036));stem(root,(0,0,.078));root['grasp']=[0,0,.038]
  elif kind=='pear':
   ellipsoid(root,(0,0,.030),(.030,.030,.030));ellipsoid(root,(0,0,.066),(.019,.019,.026));stem(root,(0,0,.109));root['grasp']=[0,0,.038]
  elif kind=='orange':ellipsoid(root,(0,0,.037),(.039,.039,.037));root['grasp']=[0,0,.037]
  elif kind=='lemon':ellipsoid(root,(0,0,.031),(.055,.031,.031));root['grasp']=[0,0,.031]
  else:
   for x,y,rz in [(-.055,.017,.012),(0,.035,.018),(.055,.017,.012)]:ellipsoid(root,(x,y,.018),(.026,.016,rz))
   root['grasp']=[0,.035,.018]
  if kind in ['apple','pear']:
   h=.085 if kind=='apple' else .114
   mesh(name+'_leaf',[(0,0,h),(.018,.007,h+.009),(.035,.004,h+.005),(.016,-.004,h+.001)],[(0,1,2,3)],[(0,0),(.4,1),(1,.5),(.4,0)],root,solid('FruitLeaf_green',(.045,.13,.018)))
 s['hb_real_fruits']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p))
 # Direct UV maps need no lighting bake; register same source texture for MuJoCo.
 mp=R/'textures_baked'/key/'manifest.json';manifest=json.loads(mp.read_text())
 for kind in colors:manifest['materials']['FruitSkin_'+kind]={'albedo':str((T/(kind+'.png')).relative_to(R)),'normal':None,'roughness':float(mats[kind].node_tree.nodes.get('Principled BSDF').inputs['Roughness'].default_value),'metallic':0,'resolution':1024,'method':'shared UV skin texture, no illumination'}
 mp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
