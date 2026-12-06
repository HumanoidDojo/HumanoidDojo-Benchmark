"""Regression for the retail R05 preflight rejection and live guard boundaries."""
import contextlib,io,unittest
from g1_humanoidbench_perf import classify_realtime, require_realtime
class PreflightTests(unittest.TestCase):
    def result(self,mean,p95,**kw):
        return dict(mean_cycle_ms=mean,p95_cycle_ms=p95,warnings=0,**kw)
    def test_reported_r05_can_start_with_advisory(self):
        r=self.result(18.1,18.5,passed=False)
        out=io.StringIO()
        with contextlib.redirect_stdout(out):require_realtime(r)
        self.assertTrue(r['passed']);self.assertEqual(r['status'],'limited_headroom')
        self.assertIn('continuing startup',out.getvalue())
    def test_transient_jitter_is_not_sustained_overrun(self):
        self.assertEqual(classify_realtime(self.result(15,24))['status'],'limited_headroom')
    def test_sustained_budget_exhaustion_still_blocks(self):
        for mean in [20,21,93.6]:
            with self.assertRaises(RuntimeError):require_realtime(self.result(mean,mean+1))
    def test_invalid_physics_still_blocks(self):
        for r in [self.result(float('nan'),18),self.result(10,float('inf')),self.result(-1,10),dict(mean_cycle_ms=10,p95_cycle_ms=11,warnings=1)]:
            with self.assertRaises(RuntimeError):require_realtime(r)
    def test_healthy_budget_has_no_advisory(self):
        r=self.result(14,16);out=io.StringIO()
        with contextlib.redirect_stdout(out):require_realtime(r)
        self.assertEqual(r['status'],'ready');self.assertEqual(out.getvalue(),'')
if __name__=='__main__':unittest.main()
