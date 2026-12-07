"""Current requested doll proportions; continuum compression has been disabled."""
import json,unittest
from pathlib import Path
import numpy as np
from humanoidbench.env import SceneEnv
class DollProportionTests(unittest.TestCase):
 def test_proportions_and_disabled_compression(self):
  root=Path(__file__).resolve().parents[1]
  rows=json.loads((root/'artifacts/doll_proportions/authoring.json').read_text())
  self.assertEqual({r['id'] for r in rows},{'H_doll_bed','H_doll_floor','H_doll_small'})
  for row in rows:
   for part,factor in [('head',.75),('body',1.25)]:
    np.testing.assert_allclose(np.array(row['after'][part])/row['before'][part],factor,atol=2e-6)
   self.assertAlmostEqual(row['support_z_before'],row['support_z_after'],places=5)
  with SceneEnv('reference_apartment',task='H06') as e:
   self.assertEqual(e.model.nflex,0);self.assertEqual(e.model.nskin,0)
   self.assertGreater(e.model.body('H_doll_floor').mass,0)
   for _ in range(round(2/e.model.opt.timestep)):e.step()
   self.assertTrue(np.isfinite(e.data.qpos).all())
   self.assertEqual(sum(w.number for w in e.data.warning),0)
