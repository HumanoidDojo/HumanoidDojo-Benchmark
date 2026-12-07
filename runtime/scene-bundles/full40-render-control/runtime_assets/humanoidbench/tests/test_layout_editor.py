import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import mujoco
from humanoidbench.env import SceneEnv,ROOT
from humanoidbench.layout import LayoutEditor,apply_layout,validate_request
class LayoutTests(unittest.TestCase):
 def test_fixed_move_rotate_undo(self):
  with SceneEnv('office') as e:
   ed=LayoutEditor(e);ed.index=ed.names.index('O04');b=e.model.body('O04').id;p=e.data.xpos[b].copy();q=e.data.xquat[b].copy()
   ed.command('L');self.assertAlmostEqual(e.data.xpos[b,0],p[0]+.02,places=5);ed.command('Q');self.assertFalse(np.allclose(q,e.data.xquat[b]));ed.command('B');ed.command('B');np.testing.assert_allclose(e.data.xpos[b],p,atol=1e-6)
 def test_fixed_move_updates_collision_detection(self):
  from types import SimpleNamespace
  from humanoidbench.layout import pose_body
  m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="cabinet" pos="2 0 .4"><geom type="box" size=".3 .3 .3"/></body><body name="ball" pos="0 0 .72"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>');d=mujoco.MjData(m);mujoco.mj_forward(m,d);self.assertEqual(d.ncon,0)
  pose_body(SimpleNamespace(model=m,data=d),'cabinet',{'position':[0,0,.4],'quaternion':[1,0,0,0]});self.assertGreater(d.ncon,0)
 def test_free_pose_and_delete_undo(self):
  with SceneEnv('reference_apartment',task='H01') as e:
   ed=LayoutEditor(e);self.assertEqual(ed.scope,'task');ed.index=ed.names.index('dining_chair_0');b=e.model.body('dining_chair_0').id;p=e.data.xpos[b].copy();ed.command('U');self.assertAlmostEqual(e.data.xpos[b,2],p[2]+.02,places=5)
   ed.command('DELETE');self.assertIn(b,e.layout_deleted);gs=np.flatnonzero(e.model.geom_bodyid==b);self.assertTrue(np.all(e.model.geom_contype[gs]==0));ed.command('B');self.assertNotIn(b,e.layout_deleted);ed.command('B');np.testing.assert_allclose(e.data.xpos[b],p,atol=1e-6)
 def test_required_deletion_rejected_without_mutation(self):
  with SceneEnv('retail',task='R10') as e:
   ed=LayoutEditor(e);ed.index=ed.names.index('R20');deleted=set(e.layout_deleted)
   with self.assertRaisesRegex(ValueError,'requires'):ed.command('DELETE')
   self.assertEqual(ed.changes['deleted'],[]);self.assertEqual(e.layout_deleted,deleted)
 def test_task_override_reset_does_not_leak(self):
  with SceneEnv('office',task='O01') as e:
   b=e.model.body('O04').id;before=e.data.xpos[b].copy();pose={'position':(before+[.2,0,0]).tolist(),'quaternion':e.data.xquat[b].tolist()};e.task['layout']={'poses':{'O04':pose},'deleted':[]};e.reset();np.testing.assert_allclose(e.data.xpos[b],before+[.2,0,0],atol=1e-6)
   e.task=None;e.reset();np.testing.assert_allclose(e.data.xpos[b],before,atol=1e-6)
 def test_stale_and_scope_validation(self):
  with SceneEnv('office',task='O01') as e:
   ed=LayoutEditor(e);ed.index=ed.names.index('O04');ed.command('L')
   with self.assertRaises(ValueError):ed.command('TAB')
   req=copy.deepcopy(ed.request());req['source_sha256']='bad'
   with self.assertRaisesRegex(ValueError,'source changed'):validate_request(ROOT,req)
 def test_model_clearance_updates_after_fixed_movement(self):
  with SceneEnv('office') as e:
   ed=LayoutEditor(e);ed.index=ed.names.index('O04');b=e.model.body('O04').id;geom=int(e.model.body_geomadr[b]);before=e.data.geom_xpos[geom].copy();ed.command('L');np.testing.assert_allclose(e.data.geom_xpos[geom],before+[.02,0,0],atol=1e-6)

class LayoutDualTests(unittest.TestCase):
 def test_usd_pose_visibility_and_undo(self):
  from pxr import Usd,UsdGeom
  from humanoidbench.dual_engine import DualEngine
  stage=Usd.Stage.Open(str(ROOT/'isaac_assets/office/dual_render.usdc'))
  engine=DualEngine('office',stage,task='O01')
  try:
   ed=LayoutEditor(engine.env);ed.index=ed.names.index('O04');ed.command('L');engine.sync();self.assertLess(engine.pose_error()['position_m'],1e-5)
   ed.index=ed.names.index('S03');ed.command('DELETE');engine.sync();prim=stage.GetPrimAtPath('/World/Bodies/S03');self.assertEqual(UsdGeom.Imageable(prim).ComputeVisibility(),'invisible')
   ed.command('B');engine.sync();self.assertEqual(UsdGeom.Imageable(prim).ComputeVisibility(),'inherited')
  finally:engine.close()

if __name__=='__main__':unittest.main()
