from pathlib import Path
import sys,unittest,json,types
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
rel=ROOT/'portable/xr1_h01/runtime-template/runtime/xr1-741/active/releases/outcome_compact_v2_20261202'
sys.path.insert(0,str(rel))
from o04_table_support import stable_table_support
from outcome_physics import Physics
from outcome_rules_v1.verdict_reference import VerdictReference
rules=ROOT/'runtime/scene-bundles/xr1-h01-741-v1/runtime/xr1-741/active/releases/outcome_compact_v2_20261202/outcome_rules_v1/terminal_only_rules.json'
rule=next(t for t in json.loads(rules.read_text())['tasks'] if t['id']=='H03')
class TestH03(unittest.TestCase):
 def test_shared_support(self):self.assertTrue(stable_table_support(.95,1.2,2.13,.78,.75))
 def test_indirect_only(self):self.assertTrue(stable_table_support(0,2.13,2.13,.78,.75))
 def test_floor_not_success(self):self.assertFalse(stable_table_support(0,2.13,2.13,.0,.75))
 def test_floating_not_success(self):self.assertFalse(stable_table_support(0,0,2.13,.78,.75))
 def test_boundary_unknown(self):self.assertIsNone(stable_table_support(1,1,2,.748,.75))
 def test_invalid_unknown(self):self.assertIsNone(stable_table_support(1,1,2,float('nan'),.75))
 def test_h03_o04_relaxed_others_unchanged(self):
  for tid,expected in [('H03',True),('O04',True),('O05',None),('H05',None)]:
   p=Physics.__new__(Physics);p.id=tid;p.m=types.SimpleNamespace(geom=lambda _:types.SimpleNamespace(id=10));p.d=types.SimpleNamespace(time=0);p.contacts={'box':{'load':{10:.95,99:1.2}}};p.detail={};p.last_supported={};p.surface=lambda *a:True;p.release=lambda *a:True;p.stable=lambda *a:True;p.weight=lambda *a:2.13;p.ids=lambda *a:[20];p.extent=lambda ids,*a:(np.array([0,0,.78]),np.array([0,0,.8])) if ids==[20] else (np.array([0,0,.7]),np.array([0,0,.75]))
   self.assertIs(p.place('box','S01')['support'],expected)
 def result(self,**changes):
  vals=dict(location=True,support=True,released=True,stable=True);vals.update(changes);facts={k:{'value':v,'evidence':['test://measurement'],'interval_s':[0,1]} for k,v in vals.items()}
  return VerdictReference(rule,deadline_s=40).update(1,facts,initialization_valid=True,bindings_valid=True,execution_valid=True,irreversible_failure=False,guards={'no_prohibited_neighbor_topple':True},trace_coverage_complete=True)['status']
 def test_supported_stable_success(self):self.assertEqual(self.result(),'SUCCESS')
 def test_outside_region_not_success(self):self.assertNotEqual(self.result(location=False),'SUCCESS')
 def test_unreleased_not_success(self):self.assertNotEqual(self.result(released=False),'SUCCESS')
 def test_unstable_not_success(self):self.assertNotEqual(self.result(stable=False),'SUCCESS')
 def test_one_second_required(self):
  facts={k:{'value':True,'evidence':['test://measurement'],'interval_s':[0,.98]} for k in ['location','support','released','stable']};a=VerdictReference(rule,deadline_s=40);r=a.update(.98,facts,initialization_valid=True,bindings_valid=True,execution_valid=True,irreversible_failure=False,guards={'no_prohibited_neighbor_topple':True});self.assertNotEqual(r['status'],'SUCCESS')
if __name__=='__main__':unittest.main()
