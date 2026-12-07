"""Replace procedural fruit visuals with CC0 photogrammetry; Blender is authoritative."""
import bpy,json,hashlib,math
import numpy as np
from pathlib import Path
from PIL import Image,ImageFilter
R=Path(__file__).resolve().parents[2];S=R/'source/external/fruit_scans';T=R/'asset_library/fruits/textures/scan_revision';T.mkdir(parents=True,exist_ok=True)
ids={'apple':'3DApple002','pear':'3DPear004','lemon':'3DLemon001'}
provenance=[]
for kind,aid in ids.items():
 provenance.append({'kind':kind,'asset':aid,'source':'https://ambientcg.com/view?id='+aid,'license':'CC0','archive_sha256':hashlib.sha256((S/(kind+'.zip')).read_bytes()).hexdigest(),'format':'SQ-2K-JPG','changes':'Y-up to Z-up; uniform size normalization; original UV, color, roughness, tangent normal retained'})
(S/'provenance.json').write_text(json.dumps(provenance,indent=2))
# Fine stochastic pores and varied ripeness, without regular stripe/polka-dot patterns.
for kind,base in [('orange',(214,111,16)),('banana',(211,184,62))]:
 rng=np.random.default_rng(392 if kind=='orange' else 842);N=2048;y,x=np.mgrid[:N,:N]/N
 def noise(scale):
  a=Image.fromarray(rng.integers(0,256,(scale,scale),dtype=np.uint8)).resize((N,N),Image.Resampling.BICUBIC)
  return (np.asarray(a,dtype=float)-127)/127
 broad=noise(16);fine=noise(450);grain=noise(1000)
 a=np.ones((N,N,3))*base+broad[:,:,None]*np.array([13,18,9])+fine[:,:,None]*3
 if kind=='orange':
  h=fine*.45+grain*.15;rough=.55+.09*broad+.06*fine
  a+=grain[:,:,None]*3
 else:
  ends=np.exp(-((y-.01)/.075)**2)+np.exp(-((y-.99)/.08)**2)
  a-=ends[:,:,None]*np.array([100,112,42]);a+=np.sin(x*math.tau*5)[:,:,None]*np.array([2,4,1])
  spots=np.maximum(0,noise(120)-.48)**.6;a-=spots[:,:,None]*np.array([70,91,32]);h=grain*.1;rough=.62+.07*broad
 Image.fromarray(np.uint8(np.clip(a,0,255))).save(T/(kind+'_Color.png'))
 dy,dx=np.gradient(h);norm=np.stack([-dx*1.2,-dy*1.2,np.ones_like(dx)],-1);norm/=np.linalg.norm(norm,axis=-1,keepdims=True)
 Image.fromarray(np.uint8(np.clip((norm*.5+.5)*255,0,255))).save(T/(kind+'_NormalGL.png'))
 Image.fromarray(np.uint8(np.clip(rough*255,0,255))).save(T/(kind+'_Roughness.png'))

def material(kind,scan):
 folder=S/kind if scan else T
 files={k:next(folder.glob('*_'+k+'.*')) if scan else T/(kind+'_'+k+'.png') for k in ['Color','NormalGL','Roughness']}
 if scan:
  png=files['Color'].with_suffix('.png');Image.open(files['Color']).save(png);files['Color']=png
 m=bpy.data.materials.new('FruitScan_'+kind if scan else 'FruitRefined_'+kind);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');b.inputs['Roughness'].default_value=.52;b.inputs['Coat Weight'].default_value=0;b.inputs['Specular IOR Level'].default_value=.3
 for k in files:
  im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(files[k]),check_existing=True)
  if k!='Color':im.image.colorspace_settings.name='Non-Color'
  if k=='Color':l.new(im.outputs['Color'],b.inputs['Base Color'])
  elif k=='Roughness':l.new(im.outputs['Color'],b.inputs['Roughness'])
  else:
   no=n.new('ShaderNodeNormalMap');l.new(im.outputs['Color'],no.inputs['Color']);l.new(no.outputs['Normal'],b.inputs['Normal'])
 return m,{'albedo':str(files['Color'].relative_to(R)),'normal':str(files['NormalGL'].relative_to(R)),'roughness_texture':str(files['Roughness'].relative_to(R)),'roughness':.52,'metallic':0,'resolution':2048,'method':'CC0 photogrammetry original UV/PBR' if scan else 'refined procedural UV/PBR'}

def objmesh(kind,root,mat):
 vs=[];uv=[];faces=[];fuv=[]
 for line in next((S/kind).glob('*.obj')).read_text().splitlines():
  p=line.split()
  if not p:continue
  if p[0]=='v':vs.append([float(p[1]),-float(p[3]),float(p[2])])
  elif p[0]=='vt':uv.append(tuple(map(float,p[1:3])))
  elif p[0]=='f':
   q=[t.split('/') for t in p[1:]];faces.append([int(t[0])-1 for t in q]);fuv.append([int(t[1])-1 for t in q])
 v=np.array(vs);lo=v.min(0);hi=v.max(0);v-=[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]];v*=dict(apple=.08,pear=.105,lemon=.064)[kind]/(hi[2]-lo[2])
 me=bpy.data.meshes.new(root.name+'_scanned_mesh');me.from_pydata(v.tolist(),[],faces);me.update();layer=me.uv_layers.new(name='UVMap')
 for p,indices in zip(me.polygons,fuv):
  p.use_smooth=True
  for li,ui in zip(p.loop_indices,indices):layer.data[li].uv=uv[ui]
 o=bpy.data.objects.new(root.name+'_photogrammetry',me);bpy.context.scene.collection.objects.link(o);o.parent=root;o['hb_no_collision']=True;me.materials.append(mat)
 return v

def core(root,pos,rad):
 bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12);o=bpy.context.object;o.name=root.name+'_physical_core';o.parent=root;o.location=pos;o.scale=rad;o.hide_render=True;o['hb_collision_only']=True;o['hb_collision_type']='ellipsoid'
for scene in ['reference_apartment']:
 p=R/'source/blender_master'/f'{scene}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
 if bpy.context.scene.get('hb_scanned_fruits_v1'):continue
 manifest_path=R/'textures_baked'/scene/'manifest.json';manifest=json.loads(manifest_path.read_text())
 for kind in ['apple','pear','orange','lemon','banana']:
  name='H_fruit' if kind=='apple' else 'H_fruit_'+kind;root=bpy.data.objects[name];m,entry=material(kind,kind in ids);manifest['materials'][m.name]=entry
  if kind in ids:
   for c in list(root.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
   verts=objmesh(kind,root,m)
   if kind=='apple':core(root,(0,0,.036),(.038,.038,.036))
   elif kind=='pear':core(root,(0,0,.029),(.030,.029,.029));core(root,(0,0,.064),(.017,.018,.025))
   else:core(root,(0,0,.032),(.036,.030,.032))
   root['asset_id']='ambientCG_'+ids[kind];root['asset_source']='https://ambientcg.com/view?id='+ids[kind]
  else:
   o=next(c for c in root.children if c.name.endswith('_detailed_skin'));o.data.materials.clear();o.data.materials.append(m)
   if kind=='orange':
    for v in o.data.vertices:
     x,y,z=v.co;v.co.x*=1+.018*math.sin(z*59+y*44);v.co.y*=1+.018*math.cos(x*63+z*31)
   root['asset_id']='refined_fruit_'+kind
 bpy.context.scene['hb_scanned_fruits_v1']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p));manifest_path.write_text(json.dumps(manifest,indent=2))
