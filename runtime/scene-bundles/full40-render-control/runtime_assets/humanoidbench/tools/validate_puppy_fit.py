import json,hashlib
from pathlib import Path
import mujoco,numpy as np
from humanoidbench.env import SceneEnv
from humanoidbench.execution.geometry import Geometry
R=Path.cwd()
with SceneEnv('reference_apartment',task='H09') as e:
 g=Geometry(e);lo,hi=g.bounds('H_doll_floor');a,b=g.region('H_toy_bin','inside');size=hi-lo;inner=b-a
 body=e.model.body('H_doll_floor').id;j=e.model.body_jntadr[body];adr=e.model.jnt_qposadr[j]
 delta=np.r_[(a[:2]+b[:2]-lo[:2]-hi[:2])/2,a[2]+.001-lo[2]];e.data.qpos[adr:adr+3]+=delta;mujoco.mj_forward(e.model,e.data)
 dog=set(g.ids('H_doll_floor'));box=set(g.ids('H_toy_bin'));dist=[float(c.dist) for c in e.data.contact if (c.geom1 in dog and c.geom2 in box) or (c.geom2 in dog and c.geom1 in box)]
 assert np.all(size<inner) and not any(d<-.002 for d in dist)
 out={'scope':'Synthetic geometric placement inside container, not robot grasp execution','source_sha256':hashlib.sha256((R/'source/blender_master/reference_apartment.blend').read_bytes()).hexdigest(),'dog_collision_size_m':size.tolist(),'container_inner_size_m':inner.tolist(),'minimum_contact_distance_m':min(dist,default=None),'no_penetration_over_2mm':True,'mass_kg':.22}
 (R/'artifacts/prone_puppy/container_fit.json').write_text(json.dumps(out,indent=2));print(out)
