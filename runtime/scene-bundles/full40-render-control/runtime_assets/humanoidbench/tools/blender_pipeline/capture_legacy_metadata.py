"""One-time migration: capture legacy physics into authoring data, before Blender export."""
from pathlib import Path
import json,numpy as np,mujoco,sys,xml.etree.ElementTree as E
R=Path(__file__).resolve().parents[2];names=json.loads((R/'source/migration_baseline/blender_geom_names.json').read_text())
for key in (sys.argv[1:] or names):
 root=E.parse(R/'source/migration_baseline'/key/'scene.xml').getroot()
 for el in root.iter():
  if el.get('file'):el.set('file',str((R/'scenes'/key/el.get('file')).resolve()))
 m=mujoco.MjModel.from_xml_string(E.tostring(root,encoding='unicode'));d=mujoco.MjData(m);mujoco.mj_forward(m,d);bodies=[];missing=[]
 def bn(b):return m.body(b).name or 'legacy_body_'+str(b)
 for b in range(m.nbody):
  joints=[]
  for j in range(m.body_jntadr[b],m.body_jntadr[b]+m.body_jntnum[b]):
   joints.append({'name':m.joint(j).name,'type':['free','ball','slide','hinge'][m.jnt_type[j]],'axis':m.jnt_axis[j].tolist(),'pos':m.jnt_pos[j].tolist(),'range':m.jnt_range[j].tolist(),'limited':bool(m.jnt_limited[j]),'damping':float(m.dof_damping[m.jnt_dofadr[j]])})
  col=[]
  for g in range(m.ngeom):
   if m.geom_bodyid[g]!=b:continue
   base={'name':m.geom(g).name,'type':['plane','hfield','sphere','capsule','ellipsoid','cylinder','box','mesh'][m.geom_type[g]],'pos':m.geom_pos[g].tolist(),'quat':m.geom_quat[g].tolist(),'size':m.geom_size[g].tolist(),'rgba':m.geom_rgba[g].tolist(),'friction':m.geom_friction[g].tolist()}
   if m.geom_contype[g] or m.geom_conaffinity[g]:
    if base['type']=='mesh':
     idx=m.geom_dataid[g];va=m.mesh_vertadr[idx];vn=m.mesh_vertnum[idx];fa=m.mesh_faceadr[idx];fn=m.mesh_facenum[idx];base['vertices']=m.mesh_vert[va:va+vn].tolist();base['faces']=m.mesh_face[fa:fa+fn].tolist()
    col.append(base)
   if key in ['reference_apartment'] and m.geom_group[g]!=2 and m.geom(g).name not in names[key]:
    base['body']=bn(b);base['worldpos']=d.geom_xpos[g].tolist();base['worldmat']=d.geom_xmat[g].reshape(3,3).tolist();mi=m.geom_matid[g];base['material']=m.mat(mi).name if mi>=0 else '';base['rgba']=m.mat_rgba[mi].tolist() if mi>=0 else base['rgba']
    if base['type']=='mesh':
     idx=m.geom_dataid[g];va=m.mesh_vertadr[idx];vn=m.mesh_vertnum[idx];fa=m.mesh_faceadr[idx];fn=m.mesh_facenum[idx];base['vertices']=m.mesh_vert[va:va+vn].tolist();base['faces']=m.mesh_face[fa:fa+fn].tolist()
     ta=m.mesh_texcoordadr[idx];tn=m.mesh_texcoordnum[idx]
     if ta>=0 and tn:base['uvs']=m.mesh_texcoord[ta:ta+tn].tolist();base['uv_faces']=m.mesh_facetexcoord[fa:fa+fn].tolist()
    missing.append(base)
  bodies.append({'name':bn(b),'parent':bn(int(m.body_parentid[b])),'worldpos':d.xpos[b].tolist(),'worldquat':d.xquat[b].tolist(),'mass':float(m.body_mass[b]),'inertia':m.body_inertia[b].tolist(),'ipos':m.body_ipos[b].tolist(),'iquat':m.body_iquat[b].tolist(),'joints':joints,'collisions':col,'sites':[{'name':m.site(t).name,'pos':m.site_pos[t].tolist()} for t in range(m.nsite) if m.site_bodyid[t]==b]})
 (R/'source/migration_baseline'/key/'physics_seed.json').write_text(json.dumps({'bodies':bodies,'missing_visuals':missing}))
 print(key,'bodies',len(bodies),'missing visuals',len(missing),flush=True)
