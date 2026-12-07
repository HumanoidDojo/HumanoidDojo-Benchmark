"""Check the retained warehouse door against the newly inset external wall."""
import sys,json
from pathlib import Path
import mujoco,numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
from humanoidbench.execution.geometry import Geometry
wall_revision=json.loads((R/'artifacts/factory_layout_revision/wall_move.json').read_text());transition=wall_revision['transition_y_m'];wall_x=12-wall_revision['wall_inset_m']
with SceneEnv('factory',task='I06') as e:
 m,d=e.model,e.data;g=Geometry(e);body=m.body('F07_hinge').id;j=int(m.body_jntadr[body]);adr=m.jnt_qposadr[j];angles=np.linspace(*m.jnt_range[j],101)
 walls=[i for i in g.ids('Architecture') if g.geom_bounds(i)[1][2]>.2 and g.geom_bounds(i)[0][0]>=wall_x-.01 and g.geom_bounds(i)[0][1]<transition+.17]
 assert walls
 dog=g.ids('F07_hinge');bad=[];closest=1.
 for angle in angles:
  d.qpos[adr]=angle;mujoco.mj_forward(m,d)
  for a in dog:
   for b in walls:
    dist=float(mujoco.mj_geomDistance(m,d,a,b,1.,None));closest=min(closest,dist)
    if dist<-.002:bad.append({'angle_deg':float(np.degrees(angle)),'depth_m':-dist})
 assert not bad,bad[:5]
 d.qpos[adr]=0;mujoco.mj_forward(m,d);lo,hi=g.bounds('F30__parts_rack');assert hi[0]<wall_x and hi[1]<transition
 report={'door_range_deg':np.degrees(m.jnt_range[j]).tolist(),'samples':101,'door_to_new_wall_min_distance_m':closest,'penetrations_over_2mm':bad,'parts_table_to_wall_gap_m':float(wall_x-hi[0]),'parts_table_to_return_gap_m':float(transition-hi[1]),'door_front_approach_depth_m':float(g.bounds('F07_hinge')[0][1]-max(g.geom_bounds(i)[1][1] for i in walls if g.geom_bounds(i)[1][1]<transition+.17)),'scope':'Kinematic door sweep against changed external walls; not a robot navigation execution.'}
 (R/'artifacts/factory_layout_revision/door_clearance.json').write_text(json.dumps(report,indent=2));print(report)
