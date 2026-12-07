import unittest,tempfile,json
from pathlib import Path
from types import SimpleNamespace
from humanoidbench.live_reload import Watcher,publish,keep_view,take_view
class ReloadTests(unittest.TestCase):
 def test_commit_and_dirty_guard(self):
  with tempfile.TemporaryDirectory() as root:
   w=Watcher(root,'office');layout=SimpleNamespace(process=None,changes={'poses':{},'deleted':[]})
   self.assertFalse(w.poll(layout));publish(root,'retail');w.next_poll=0;self.assertFalse(w.poll(layout))
   publish(root,'office');layout.changes['deleted']=['x'];w.next_poll=0;self.assertFalse(w.poll(layout))
   layout.changes['deleted']=[];w.next_poll=0;self.assertTrue(w.poll(layout));w.next_poll=0;self.assertFalse(w.poll(layout))
 def test_save_waits_for_validation(self):
  with tempfile.TemporaryDirectory() as root:
   w=Watcher(root,'office');job=Path(root);layout=SimpleNamespace(process=SimpleNamespace(poll=lambda:0),job=job,changes={'poses':{'x':{}},'deleted':[]})
   publish(root,'office');(job/'status.json').write_text('{"state":"failed"}');self.assertFalse(w.poll(layout))
   (job/'status.json').write_text('{"state":"complete"}');w.next_poll=0;self.assertTrue(w.poll(layout))
 def test_camera_handoff(self):
  keep_view('dual','office',matrix=list(range(16)));self.assertEqual(take_view('dual','office')['matrix'],list(range(16)));self.assertEqual(take_view('dual','office'),{})
if __name__=='__main__':unittest.main()
