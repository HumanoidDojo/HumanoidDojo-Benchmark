"""Asset/task regressions, not end-to-end robot success tests."""
import unittest,numpy as np,mujoco
from humanoidbench.env import SceneEnv
from humanoidbench.tasks import spec
from humanoidbench.execution.plans import program
class Revision29(unittest.TestCase):
 def test_changed_destinations(self):
  self.assertEqual(spec('retail','R10')['objects'][-1],'R01')
  self.assertEqual(spec('office','O06')['objects'][0],'S02')
  for sc,bed in [('reference_apartment','left_bed'),('three_bedroom_v10','upper_twin_bed_a')]:
   self.assertEqual(spec(sc,'H06')['objects'][-1],bed)
   for st in program(sc,'H06')['steps']:
    if st['kind'] in ['place','cargo']:self.assertFalse(st.get('upright',False))
 def test_continuous_axles_and_nonzero_mass(self):
  for sc in ['factory','office']:
   with SceneEnv(sc) as e:
    m=e.model
    for j in range(m.njnt):
     if '_wheel_' in m.joint(j).name:self.assertFalse(m.jnt_limited[j]);self.assertGreater(m.body_mass[m.jnt_bodyid[j]],0)
 def test_retail_bottle_mass_and_friction(self):
  with SceneEnv('retail') as e:
   m=e.model;b=m.body('R10').id;self.assertAlmostEqual(m.body_mass[b],.52)
   gs=np.where((m.geom_bodyid==b)&(m.geom_group==2))[0];self.assertGreater(len(gs),0);self.assertTrue(np.all(m.geom_friction[gs,0]>=1.1))
 def test_letter_marks_and_handleless_washer(self):
  with SceneEnv('office') as e:self.assertGreater(len(e.whiteboard.marks),50)
  for sc in ['reference_apartment','three_bedroom_v10']:
   with SceneEnv(sc) as e:
    m=e.model;b=m.body('washer_door_0').id
    names=[m.geom(i).name for i in range(m.ngeom) if m.geom_bodyid[i]==b];self.assertFalse(any('dex3_grip' in n for n in names))
if __name__=='__main__':unittest.main()
