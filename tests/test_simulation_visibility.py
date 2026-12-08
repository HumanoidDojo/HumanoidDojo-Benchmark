import sys,unittest
from pathlib import Path
import numpy as np
import mujoco as mj
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'portable/xr1_h01/runtime-template/runtime/xr1-741/active/releases/outcome_compact_v2_20261202'))
from simulation_visibility import hidden_geom_ids,apply_live_visibility
class VisibilityTests(unittest.TestCase):
 def model(self):
  books=''.join(f'<geom name="reference_apartment_visual_{i}" type="sphere" size=".01"/>' for i in [175,176,177])
  cameras=''.join(f'<geom name="hb_d405_{side}_{i}" type="sphere" size=".01"/>' for side in ['left','right'] for i in range(12))
  return mj.MjModel.from_xml_string(f'<mujoco><worldbody><body name="right_desk">{books}</body><body name="left_nightstand_a_lamp"><geom name="lamp" type="sphere" size=".02"/></body><body>{cameras}</body><geom name="keep" type="sphere" size=".01"/></worldbody></mujoco>')
 def test_only_corresponding_task_hides_books_or_lamp(self):
  for task,extra in [('H05',3),('H09',1),('H01',0),('H06',0),('H10',0),('I01',0),('O01',0),('R01',0)]:
   m=self.model();report=apply_live_visibility(m,mj,task)
   self.assertEqual(len(report['hidden_geometry']),24+extra)
   self.assertEqual(m.geom_rgba[m.geom('keep').id,3],1)
   self.assertEqual(m.geom_rgba[m.geom('lamp').id,3],0 if task=='H09' else 1)
   self.assertEqual(m.geom_rgba[m.geom('reference_apartment_visual_175').id,3],0 if task=='H05' else 1)
 def test_physics_and_camera_preserved(self):
  m=self.model();before={k:getattr(m,k).copy() for k in ['geom_contype','geom_conaffinity','geom_friction','body_mass','body_inertia','cam_pos','cam_quat']}
  report=apply_live_visibility(m,mj,'H09');self.assertTrue(report['physics_unchanged'])
  for k,v in before.items():np.testing.assert_array_equal(v,getattr(m,k))
 def test_wrong_book_binding_rejected(self):
  m=mj.MjModel.from_xml_string('<mujoco><worldbody><geom name="reference_apartment_visual_175" size=".01"/></worldbody></mujoco>')
  with self.assertRaises(ValueError):hidden_geom_ids(m,mj,'H05')
if __name__=='__main__':unittest.main()
