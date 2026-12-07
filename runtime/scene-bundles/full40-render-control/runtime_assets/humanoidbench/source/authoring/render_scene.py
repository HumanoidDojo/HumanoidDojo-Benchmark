import bpy,sys,json,math,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
R=Path(__file__).resolve().parents[2];W=R/'work/v3';O=R/'outputs/g1_dex3_indoor'
args=sys.argv[sys.argv.index('--')+1:];KEY=args[0];PREVIEW='preview' in args
data=json.loads((W/f'{KEY}_geometry.json').read_text(encoding='utf8'));ar=np.load(W/f'{KEY}_geometry.npz')
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
sc=bpy.context.scene;sc.unit_settings.system='METRIC';sc.unit_settings.scale_length=1
M={};images={}
def img(path):
 if path not in images:images[path]=bpy.data.images.load(path,check_existing=True)
 return images[path]
for k,v in data['materials'].items():
 name=v['name'];m=bpy.data.materials.new(name);m.use_nodes=True;nt=m.node_tree;bs=nt.nodes.get('Principled BSDF');color=v['rgba'];bs.inputs['Base Color'].default_value=(*color[:3],1);bs.inputs['Roughness'].default_value=.65
 bs.inputs['Specular IOR Level'].default_value=.28
 if 'steel' in name or name in ['r_metal','r_brass']:bs.inputs['Metallic'].default_value=.8;bs.inputs['Roughness'].default_value=.3
 if 'glass' in name:bs.inputs['Transmission Weight'].default_value=.93;bs.inputs['Roughness'].default_value=.12;bs.inputs['IOR'].default_value=1.46
 if 'screen' in name:bs.inputs['Roughness'].default_value=.22
 if v['texture']:
  tex=nt.nodes.new('ShaderNodeTexImage');tex.image=img(v['texture']);coord=nt.nodes.new('ShaderNodeTexCoord');mapping=nt.nodes.new('ShaderNodeVectorMath');mapping.operation='MULTIPLY';mapping.inputs[1].default_value=(*v['repeat'],1);nt.links.new(coord.outputs['UV'],mapping.inputs[0]);nt.links.new(mapping.outputs['Vector'],tex.inputs['Vector'])
  mul=nt.nodes.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1;mul.inputs[2].default_value=(*color[:3],1);nt.links.new(tex.outputs['Color'],mul.inputs[1]);nt.links.new(mul.outputs['Color'],bs.inputs['Base Color'])
  if name in ['oak','r_oak','reference_oak']:
   bs.inputs['Roughness'].default_value=.48
   texn=nt.nodes.new('ShaderNodeTexImage');texn.image=img(str(O/'textures/oak_normal.jpg'));texn.image.colorspace_settings.name='Non-Color';nt.links.new(mapping.outputs['Vector'],texn.inputs['Vector']);normal=nt.nodes.new('ShaderNodeNormalMap');normal.inputs['Strength'].default_value=.25;nt.links.new(texn.outputs['Color'],normal.inputs['Color']);nt.links.new(normal.outputs['Normal'],bs.inputs['Normal'])
  elif any(s in name for s in ['fabric','linen','rug']) or name in ['r_blue','r_taupe','r_mustard']:
   bs.inputs['Roughness'].default_value=.92;bs.inputs['Sheen Weight'].default_value=.25
   noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=180;noise.inputs['Detail'].default_value=2;nt.links.new(coord.outputs['Generated'],noise.inputs['Vector']);bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.18;bump.inputs['Distance'].default_value=.0007;nt.links.new(noise.outputs['Fac'],bump.inputs['Height']);nt.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
  elif name in ['plaster','floor_tile','floor_wood']:
   bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.12;bump.inputs['Distance'].default_value=.001;nt.links.new(tex.outputs['Color'],bump.inputs['Height']);nt.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
 M[int(k)]=m
cache={};collections={}
def collection(name):
 if name not in collections:
  c=bpy.data.collections.new(name);sc.collection.children.link(c);collections[name]=c
 return collections[name]
for g in data['geoms']:
 typ=g['type'];mid=g['mesh'];size=g['size'];name=g['name'];ma=g['mat'];key=(typ,mid,tuple(size) if typ!=7 else (),ma)
 if key in cache:me=cache[key]
 elif typ==7:
  vs=ar[f'v{mid}'];fs=ar[f'f{mid}'];me=bpy.data.meshes.new(name);me.from_pydata(vs.tolist(),[],fs.tolist());me.update()
  uv=ar[f'u{mid}'];fu=ar[f'fu{mid}']
  if len(uv) and np.all(fu>=0):
   layer=me.uv_layers.new();layer.data.foreach_set('uv',uv[fu].reshape(-1))
  for p in me.polygons:p.use_smooth=True
  me.set_sharp_from_angle(angle=.6)
  cache[key]=me
 else:
  if typ==6:
   x,y,z=size;vs=[(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)];fs=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
   me=bpy.data.meshes.new(name);me.from_pydata(vs,[],fs);me.update();layer=me.uv_layers.new()
   for p in me.polygons:
    for j,li in enumerate(p.loop_indices):layer.data[li].uv=[(0,0),(1,0),(1,1),(0,1)][j]
  elif typ in [2,3,4,5]:
   if typ==5:bpy.ops.mesh.primitive_cylinder_add(vertices=32,radius=size[0],depth=size[1]*2)
   else:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12,radius=1)
    ob=bpy.context.object;ob.scale=(size[0],size[0],size[1]+size[0]) if typ==3 else (tuple(size) if typ==4 else (size[0],)*3);bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
   ob=bpy.context.object;me=ob.data;bpy.data.objects.remove(ob,do_unlink=True)
   for p in me.polygons:p.use_smooth=True
  elif typ==0:continue
  else:print('SKIP',name,typ);continue
  cache[key]=me
 if not len(me.materials) and ma in M:me.materials.append(M[ma])
 if not len(me.materials):
  mat=bpy.data.materials.new(name+'_material');mat.diffuse_color=tuple(g['rgba']);mat.use_nodes=True;mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=tuple(g['rgba']);me.materials.append(mat)
 ob=bpy.data.objects.new(name,me);collection('Architecture' if g['group']==3 else (g['body'] or 'Environment')).objects.link(ob)
 mat=Matrix(g['rotation']).to_4x4();mat.translation=Vector(g['pos']);ob.matrix_world=mat;ob['MuJoCo_geom']=name;ob['MuJoCo_body']=g['body'] or 'world'
 # Rounded architectural edges are visual only; model dimensions remain unchanged.
 if typ==6 and g['group']==3:
  b=ob.modifiers.new('Painted edge radius','BEVEL');b.width=.002;b.segments=2
print('GEOMETRY_BUILT',KEY,len(sc.objects),flush=True)
def area(name,loc,power,size,target,color=(1,.94,.86)):
 ld=bpy.data.lights.new(name,'AREA');ld.energy=power;ld.shape='DISK';ld.size=size;ld.color=color;ob=bpy.data.objects.new(name,ld);sc.collection.objects.link(ob);ob.location=loc;ob.rotation_euler=(Vector(target)-Vector(loc)).to_track_quat('-Z','Y').to_euler()
sx,sy,sz=data['room']['size'];center=Vector((sx/2,sy/2,.5))
world=bpy.data.worlds.new('Soft daylight');sc.world=world;world.use_nodes=True;world.node_tree.nodes['Background'].inputs['Color'].default_value=(.65,.73,.85,1);world.node_tree.nodes['Background'].inputs['Strength'].default_value=.45
env=world.node_tree.nodes.new('ShaderNodeTexEnvironment');env.image=img(str(O/'textures/daylight.hdr'));world.node_tree.links.new(env.outputs['Color'],world.node_tree.nodes['Background'].inputs['Color'])
area('Large soft daylight',(sx*.25,sy*.6,12),1800,9,(sx/2,sy/2,0));area('Window fill',(sx+3,sy*.6,5),800,7,(sx*.6,sy*.6,1),(.82,.9,1))
sun=bpy.data.lights.new('Afternoon sun','SUN');sun.energy=1.1;sun.angle=.15;so=bpy.data.objects.new('Afternoon sun',sun);sc.collection.objects.link(so);so.rotation_euler=(.35,-.45,-.3)
camdata=bpy.data.cameras.new('Overview');cam=bpy.data.objects.new('Overview',camdata);sc.collection.objects.link(cam);sc.camera=cam;camdata.type='ORTHO';camdata.ortho_scale=max(sx,sy)*1.4;cam.location=center+Vector((3,-6,21));cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler();camdata.lens=45
sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.cycles.use_auto_tile=False;sc.cycles.samples=12 if PREVIEW else 20;sc.cycles.use_denoising=True;sc.cycles.adaptive_threshold=.08 if PREVIEW else .04;sc.cycles.max_bounces=5;sc.cycles.transmission_bounces=4;sc.cycles.transparent_max_bounces=6
sc.render.resolution_x=1280 if PREVIEW else 3840;sc.render.resolution_y=1280 if PREVIEW else 3840;sc.render.resolution_percentage=100;sc.render.threads_mode='FIXED';sc.render.threads=6
sc.render.image_settings.file_format='PNG';sc.render.image_settings.color_mode='RGBA';sc.render.film_transparent=True;sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.view_settings.exposure=.15
# Composite against a neutral studio background without adding a simulated floor.
sc.use_nodes=True;nt=sc.node_tree;nt.nodes.clear();rl=nt.nodes.new('CompositorNodeRLayers');over=nt.nodes.new('CompositorNodeAlphaOver');over.inputs[1].default_value=(.83,.85,.86,1);nt.links.new(rl.outputs['Image'],over.inputs[2]);comp=nt.nodes.new('CompositorNodeComposite');nt.links.new(over.outputs[0],comp.inputs[0])
sc.render.filepath=str(W/f'{KEY}_preview.png') if PREVIEW else str(O/'renders'/f'{KEY}_4k.png')
if not PREVIEW:
 bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'models'/f'{KEY}.blend'))
 bpy.ops.export_scene.gltf(filepath=str(O/'models'/f'{KEY}.glb'),export_format='GLB',export_cameras=False,export_lights=False,export_extras=True,export_apply=True)
 print('SAVED_MODELS',KEY,flush=True)
bpy.ops.render.render(write_still=True)
print('RENDER_DONE',KEY,flush=True)
