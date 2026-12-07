"""One-time import of the existing licensed G1 + Dex3 robot into Blender authoring."""
from pathlib import Path
import mujoco,json
R=Path(__file__).resolve().parents[2];m=mujoco.MjModel.from_xml_path(str(R/'scenes/office/scene_g1.xml'));d=mujoco.MjData(m);mujoco.mj_forward(m,d);base=d.xpos[m.body('g1_pelvis').id].copy();base[2]=0
rows=[]
for g in range(m.ngeom):
 b=int(m.geom_bodyid[g]);name=m.body(b).name
 if not name.startswith('g1_'):continue
 mid=int(m.geom_dataid[g]);geo={'name':m.geom(g).name or f'g1_geom_{g}','body':name,'position':(d.geom_xpos[g]-base).tolist(),'rotation':d.geom_xmat[g].reshape(3,3).tolist(),'rgba':m.geom_rgba[g].tolist(),'type':int(m.geom_type[g]),'size':m.geom_size[g].tolist()}
 if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
  a=m.mesh_vertadr[mid];n=m.mesh_vertnum[mid];f=m.mesh_faceadr[mid];nf=m.mesh_facenum[mid];geo.update(vertices=m.mesh_vert[a:a+n].tolist(),faces=m.mesh_face[f:f+nf].tolist())
 rows.append(geo)
out={'source':'existing G1 EDU + two Dex3 hands, unchanged kinematics','geometry':rows,'actuators':[m.actuator(i).name for i in range(m.nu)],'joints':[{'name':m.joint(i).name,'type':int(m.jnt_type[i]),'range':m.jnt_range[i].tolist()} for i in range(m.njnt) if m.joint(i).name.startswith('g1_')]}
p=R/'source/blender_master/robots';p.mkdir(exist_ok=True);(p/'g1_dex3_import.json').write_text(json.dumps(out));print(len(rows),'robot geometries',m.nu,'actuators')
