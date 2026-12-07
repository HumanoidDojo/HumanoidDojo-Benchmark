"""Called in Blender context. Export render meshes and primitive compound collisions."""
import os
def fmt(a):return ' '.join(f'{float(x):.8g}' for x in a)
def safe(s):return re.sub('[^A-Za-z0-9_]+','_',s)
def owner(ob):
 while ob and not ob.get('sim_body'):ob=ob.parent
 return ob
def rigid(ob):
 if ob is None:return Matrix.Identity(4)
 loc,rot,scale=ob.matrix_world.decompose();return Matrix.LocRotScale(loc,rot,Vector((1,1,1)))
rt=E.Element('mujoco',model=KEY+'_G1_Dex3_indoor');E.SubElement(rt,'compiler',angle='degree',autolimits='true',inertiafromgeom='auto')
E.SubElement(rt,'option',timestep='.002',integrator='implicitfast',iterations='80',cone='elliptic')
df=E.SubElement(rt,'default');E.SubElement(df,'geom',friction='.8 .015 .002',condim='6',solref='.008 1',solimp='.95 .99 .001')
vis=E.SubElement(rt,'visual');E.SubElement(vis,'global',offwidth='2000',offheight='2000');E.SubElement(vis,'headlight',ambient='.4 .4 .4',diffuse='.7 .7 .7')
assets=E.SubElement(rt,'asset');world=E.SubElement(rt,'worldbody');E.SubElement(world,'light',pos='4 3 5',dir='0 0 -1',directional='true',diffuse='.65 .65 .65')
mats={};material_defs=[]
used_materials={slot.material.name for ob in scene.objects if ob.type in ['MESH','FONT'] for slot in ob.material_slots if slot.material}
for ma in bpy.data.materials:
 if ma.name not in used_materials:continue
 if not ma.use_nodes:continue
 bs=ma.node_tree.nodes.get('Principled BSDF')
 if not bs:continue
 mn=KEY+'_'+safe(ma.name);mats[ma.name]=mn;col=list(bs.inputs['Base Color'].default_value)
 col[:3]=[12.92*c if c<=.0031308 else 1.055*c**(1/2.4)-.055 for c in col[:3]]
 attrs={'name':mn,'rgba':fmt(col),'specular':str(.5 if bs.inputs['Metallic'].default_value>.5 else .18),'shininess':str(max(.05,1-bs.inputs['Roughness'].default_value))}
 if 'glass' in ma.name.lower():attrs['rgba']=fmt([.72,.84,.85,.28])
 for link in bs.inputs['Base Color'].links:
  if link.from_node.type=='TEX_IMAGE' and link.from_node.image:
   im=link.from_node.image;tn=KEY+'_'+safe(im.name);tp=V/'textures_v3'/f'{tn}.png'
   if not tp.exists():
    _force_pixels=im.pixels[0];im.pack();im.filepath_raw=str(tp);im.file_format='PNG';im.save()
   if not any(t.get('name')==tn for t in assets.findall('texture')):E.SubElement(assets,'texture',name=tn,type='2d',file='../../textures_v3/'+tp.name)
   attrs.update(texture=tn,texuniform='false');attrs['rgba']='1 1 1 1'
 E.SubElement(assets,'material',attrs)
bodies={};bodyobs={};catalog={'openable':[],'movable':[],'fixed_decor_is_not_task_stock':True}
def addbody(ob):
 if ob is None:return world
 if ob.name in bodies:return bodies[ob.name]
 par=owner(ob.parent);pb=addbody(par);mat=rigid(par).inverted()@rigid(ob)
 name=safe(ob.get('task_instance',ob.name));loc,quat,scale=mat.decompose();b=E.SubElement(pb,'body',name=name,pos=fmt(loc),quat=fmt(quat));bodies[ob.name]=b;bodyobs[ob.name]=ob
 jt=ob.get('sim_joint')
 if jt:
  if jt=='free':E.SubElement(b,'joint',name=name+'_free',type='free',damping='.003')
  else:E.SubElement(b,'joint',name=name+'_joint',type=jt,axis=fmt(ob.get('axis',(0,0,1))),range=fmt(ob.get('range',(0,90))),damping=str(ob.get('damping',.12)),frictionloss=str(ob.get('frictionloss',.025)),armature='.0001')
  mass=float(ob.get('mass',.1));pts=[rigid(ob).inverted()@c.matrix_world@Vector(p) for c in ob.children_recursive if c.type=='MESH' and owner(c)==ob for p in c.bound_box]
  if pts:
   lo=Vector([min(p[i] for p in pts) for i in range(3)]);hi=Vector([max(p[i] for p in pts) for i in range(3)]);center=(lo+hi)/2;dim=hi-lo
  else:center=Vector((0,0,0));dim=Vector((.1,.1,.1))
  inertia=[max(1e-5,mass*(dim[(i+1)%3]**2+dim[(i+2)%3]**2)/12) for i in range(3)]
  E.SubElement(b,'inertial',pos=fmt(center),mass=str(mass),diaginertia=fmt(inertia))
  grip=list(ob.get('grasp',center));sn=name+'_grasp';E.SubElement(b,'site',name=sn,pos=fmt(grip),size='.008',rgba='1 .4 0 .8',group='4')
  if jt=='free':catalog['movable'].append({'id':name,'body':name,'mass_kg':mass,'grasp_site':sn,'asset':ob.get('asset_id','')})
  elif 'wheel' not in name:catalog['openable'].append({'id':name,'joint':name+'_joint','handle_site':sn,'range_deg':list(ob.get('range',(0,90)))})
 else:E.SubElement(b,'inertial',pos='0 0 0',mass='1',diaginertia='.01 .01 .01')
 return b
for ob in scene.objects:
 if ob.get('sim_body'):addbody(ob)
pieces={};count=0;deps=bpy.context.evaluated_depsgraph_get()
for ob in list(scene.objects):
 if ob.type not in ['MESH','FONT']:continue
 ow=owner(ob)
 if 'TASK_ROUTES' in (ow.name if ow else ''):continue
 b=addbody(ow);base=rigid(ow);T=base.inverted()@ob.matrix_world
 ev=ob.evaluated_get(deps);me=ev.to_mesh();me.calc_loop_triangles()
 if not len(me.vertices):ev.to_mesh_clear();continue
 for poly in me.loop_triangles:
  ma=me.materials[min(poly.material_index,len(me.materials)-1)] if len(me.materials) else None
  matname=mats.get(ma.name,'') if ma else ''
  vg=5 if ob.name.lower().startswith('ceiling') else 3 if ow and ow.name=='Architecture' and any(s in ob.name.lower() for s in ['wall','window','skirting']) else 1
  pk=(ow.name if ow else '',matname,vg)
  p=pieces.setdefault(pk,{'v':[],'uv':[],'f':[]})
  ids=[]
  for vi,li in zip(poly.vertices,poly.loops):
   p['v'].append(tuple(T@me.vertices[vi].co));p['uv'].append(tuple(me.uv_layers.active.data[li].uv) if me.uv_layers.active else (0,0));ids.append(len(p['v']))
  p['f'].append(ids)
 ev.to_mesh_clear()
 # Proxy collisions preserve separate panels and the openings between them.
 if ob.type!='MESH':continue
 n=ob.name.lower()
 if any(s in n for s in ['label','decal','price','slot','sign','leaf','stem','seam','stitch','diffuser','louver','inset','recessed panel','door seal']):continue
 pts=[Vector(p) for p in ob.bound_box];lo=Vector([min(p[i] for p in pts) for i in range(3)]);hi=Vector([max(p[i] for p in pts) for i in range(3)]);sz=(hi-lo)/2;ct=(hi+lo)/2
 if min(sz)<.0015 or max(sz)<.009:continue
 loc,quat,scale=T.decompose();sz=Vector([abs(sz[i]*scale[i]) for i in range(3)]);pos=T@ct
 if n.startswith('ceiling'):continue
 attrs=dict(name=KEY+'_c'+str(count),type='box',pos=fmt(pos),quat=fmt(quat),size=fmt(sz),group='2',mass='0',rgba='.6 .2 .1 0');count+=1
 if ow and '_wheel_' in ow.name:attrs['condim']='3'
 if len(ob.data.vertices)>16 and abs(sz.x-sz.y)<.002 and not any(t in n for t in ['basket','bin','torus','ring','tape','cushion']):attrs['type']='cylinder';attrs['size']=fmt([max(sz.x,sz.y),sz.z])
 # Torus hole retained by small convex segments, never a solid bounding box.
 if any(s in n for s in ['torus','ring']) or ('tape' in (ow.get('asset_id','') if ow else '') and len(ob.data.vertices)>24):
  radius=(sz.x+sz.y)/2;minor=min(sz.z,radius*.18)
  for j in range(16):
   ang=2*math.pi*j/16;local=ct+Vector(((radius-minor)*math.cos(ang),(radius-minor)*math.sin(ang),0));a=attrs.copy();a.update(name=attrs['name']+'_'+str(j),type='sphere',size=str(minor*1.15),pos=fmt(T@local));a.pop('quat');E.SubElement(b,'geom',a)
 else:E.SubElement(b,'geom',attrs)
for i,((bodykey,ma,vg),p) in enumerate(pieces.items()):
 lines=['o single_shape']+['v '+fmt(v) for v in p['v']]+['vt '+fmt(uv) for uv in p['uv']]+['f '+' '.join(f'{j}/{j}' for j in f) for f in p['f']]
 raw='\n'.join(lines);digest=hashlib.sha256(raw.encode()).hexdigest()[:20];path=V/'assets_v3'/f'{digest}.obj'
 if not path.exists():path.write_text(raw,encoding='utf8')
 mn=KEY+'_mesh_'+str(i);E.SubElement(assets,'mesh',name=mn,file='../../assets_v3/'+path.name,inertia='shell')
 attrs=dict(name=KEY+'_visual_'+str(i),type='mesh',mesh=mn,contype='0',conaffinity='0',mass='0',group=str(vg))
 if ma:attrs['material']=ma
 E.SubElement(bodies[bodykey] if bodykey else world,'geom',attrs)
# Front wall and entry complete the indoor shell; camera remains inside the room.
w,d,h=layout['room_m']
for name,pos,sz in [('south_left',(w*.16,-.08,h/2),(w*.16,.08,h/2)),('south_right',(w*.76,-.08,h/2),(w*.24,.08,h/2)),('entry_lintel',(w*.42,-.08,(h+2.15)/2),(w*.10,.08,(h-2.15)/2))]:
 E.SubElement(world,'geom',name=name,type='box',pos=fmt(pos),size=fmt(sz),rgba='.8 .8 .77 1',group='3')
E.indent(rt);E.ElementTree(rt).write(V/'scenes'/KEY/'scene.xml',encoding='utf-8',xml_declaration=True)
(V/'scenes'/KEY/'interaction_catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2),encoding='utf8')
print('MJCF_EXPORTED',KEY,len(pieces),'visual pieces',count,'collision shapes',flush=True)
