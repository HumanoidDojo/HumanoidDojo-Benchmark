"""Predicate/plan checks do not count as robot task execution."""
import unittest
import numpy as np
import mujoco
from humanoidbench.env import SceneEnv,SCENES
from humanoidbench.tasks import catalog,spec
from humanoidbench.execution.plans import program
from humanoidbench.execution.geometry import Geometry
from humanoidbench.execution.evaluator import Evaluator
class TaskProgramTests(unittest.TestCase):
 def test_complete_coverage_and_unmoved_objects_cannot_be_lift_success(self):
  supported={'navigate','grasp','hold','place','contents','cargo','open','cross','push','upright','magnet','wipe','pedal','pedal_release','drawer_open','extract_hold','scan'};seen=set();variants=0
  for scene in SCENES:
   for task in catalog():
    if scene not in task['scenes']:continue
    variants+=1
    # Task-only articulated assets must exist at model compilation time.
    # Reusing a taskless model and changing only e.task cannot add their DOFs.
    with self.subTest(scene=scene,task=task['id']):
     with SceneEnv(scene,robot=True,task=task['id']) as e:
      g=Geometry(e);ev=Evaluator(e,g);plan=program(scene,task['id']);names={s['object'] for s in plan['steps']};ev.register(names)
      for st in plan['steps']:
       self.assertIn(st['kind'],supported);seen.add(st['kind']);g.bounds(st['object'])
       if st.get('destination') and st['kind'] not in ['magnet','wipe','push']:
        lo,hi=g.region(st['destination'],st.get('mode','surface'));self.assertTrue(np.all(hi>lo),(scene,task['id'],st,lo,hi))
       if st['kind'] in ['grasp','hold']:
        ok,metrics=ev.check(st,{});self.assertFalse(ok,(scene,task['id'],metrics))
  self.assertEqual(variants,43);self.assertEqual(seen,supported)
 def test_sink_goal_is_basin_not_cabinet_shelf(self):
  with SceneEnv('reference_apartment') as e:
   lo,hi=Geometry(e).region('kitchen_sink','inside');self.assertGreater(lo[2],.8);self.assertLessEqual(hi[2],1.001)
 def test_upper_cart_goal_uses_upper_deck(self):
  with SceneEnv('factory') as e:
   lo,hi=Geometry(e).region('F05','upper');self.assertAlmostEqual(lo[2]-e.data.xpos[e.model.body('F05').id,2],.68,places=3)
 def test_elevated_box_without_robot_contact_cannot_pass(self):
  # Synthetic predicate unit test only; not a robot rollout or published success.
  with SceneEnv('factory',robot=True,task='I10') as e:
   box='PALLET_upper_S21_1_15';g=Geometry(e);ev=Evaluator(e,g);ev.register([box]);b=e.model.body(box).id;j=e.model.body_jntadr[b];q=e.model.jnt_qposadr[j]
   e.data.qpos[q+2]+=.3;mujoco.mj_forward(e.model,e.data)
   ok,metrics=ev.check({'kind':'grasp','object':box,'hand':'both'},{});self.assertGreater(metrics['lift_m'],.2);self.assertFalse(ok)
 def test_no_initial_complete_task_without_all_stages(self):
  for t in catalog():
   for scene in t['scenes']:
    stages=program(scene,t['id'])['steps']
    if t['id']=='R08' and spec(scene,t['id']).get('goals',{}).get('barcode_scan',{}).get('completion_policy')=='optical_hit':
     self.assertEqual(len(stages),1);self.assertEqual(stages[0]['kind'],'scan');self.assertEqual(stages[0]['required_stable_seconds'],0.)
    else:self.assertGreater(len(stages),1)
    self.assertTrue(any(s['kind'] not in ['navigate','hold'] for s in stages))
if __name__=='__main__':unittest.main()
