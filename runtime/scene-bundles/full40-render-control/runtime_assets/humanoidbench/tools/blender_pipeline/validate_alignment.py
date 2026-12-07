"""Validate common authoring provenance, body poses, joints, collisions and passive MJ steps."""
from pathlib import Path
import json,hashlib,numpy as np,mujoco
from pxr import Usd,UsdGeom,UsdPhysics
R=Path(__file__).resolve().parents[2];rows=[]
for key in ['office','retail','factory','reference_apartment']:
 meta=json.loads((R/'isaac_assets'/key/'authoring_manifest.json').read_text());native=json.loads((R/'isaac_assets'/key/'native_interactions.json').read_text());stage=Usd.Stage.Open(str(R/'isaac_assets'/key/'native.usdc'))
 assert hashlib.sha256((R/meta['source_blend']).read_bytes()).hexdigest()==meta['source_sha256']==native['source_sha256']
 m=mujoco.MjModel.from_xml_path(str(R/'scenes'/key/'scene.xml'));d=mujoco.MjData(m);mujoco.mj_forward(m,d);errors=[]
 for b in meta['bodies']:
  i=m.body(b['id']).id;expected=np.asarray(b['world_matrix']);usd=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Bodies/'+b['id']))).T
  err=max(np.max(abs(d.xpos[i]-expected[:3,3])),np.max(abs(usd-expected)));errors.append(float(err));assert err<3e-5,(key,b['id'],err)
 expected_collisions=sum(len(b['collisions']) for b in meta['bodies']);actual=sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse());assert expected_collisions==actual==int(np.sum(m.geom_group==2)),(key,expected_collisions,actual)
 p0=d.xpos.copy()
 for _ in range(240):mujoco.mj_step(m,d)
 assert np.isfinite(d.qpos).all() and not any(w.number for w in d.warning),key
 shifts=np.linalg.norm(d.xpos-p0,axis=1)
 robot=mujoco.MjModel.from_xml_path(str(R/'scenes'/key/'scene_g1.xml'));assert robot.nu==43
 row={'scene':key,'source_blend':meta['source_blend'],'sha256':meta['source_sha256'],'body_count':len(meta['bodies']),'mujoco_joints':m.njnt,'native_interaction_targets':len(native['items']),'common_collision_shapes':actual,'max_initial_pose_error_m':max(errors),'mujoco_finite_240_steps':True,'max_passive_displacement_m':float(shifts.max()),'largest_displacements':[(m.body(int(i)).name,float(shifts[i])) for i in np.argsort(shifts)[-5:]],'g1_actuators':robot.nu};rows.append(row);print(key,row['body_count'],'bodies',actual,'colliders','pose error',max(errors),'drift',shifts.max(),flush=True)
(R/'artifacts/blender_alignment/alignment_validation.json').write_text(json.dumps(rows,indent=2))
