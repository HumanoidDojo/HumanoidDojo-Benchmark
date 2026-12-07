"""Exercise real Blender saving with deletion-only and pose-only task overrides."""
import unittest,tempfile,subprocess,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
class SparseAuthoringTests(unittest.TestCase):
 def test_scene_and_task_save_preserve_sparse_overrides(self):
  with tempfile.TemporaryDirectory() as td:
   d=Path(td);blend=d/'fixture.blend'
   init=d/'init.py';init.write_text("import bpy,json\nbpy.ops.wm.read_factory_settings(use_empty=True)\no=bpy.data.objects.new('cart',None);bpy.context.scene.collection.objects.link(o);o['sim_body']=True;o['task_instance']='cart'\ns=bpy.context.scene;s['hb_layout_overrides']=json.dumps({'I05':{'deleted':['stock']},'I08':{'poses':{}}})\nbpy.ops.wm.save_as_mainfile(filepath="+repr(str(blend))+")")
   def run(*args):subprocess.run([str(R/'.blender-venv/bin/python'),*map(str,args)],check=True,capture_output=True,text=True)
   run(init)
   for scope in ['scene','task']:
    req=d/'request.json';req.write_text(json.dumps({'scene':'factory','scope':scope,'task':'I05' if scope=='task' else None,'changes':{'poses':{'cart':{'position':[1,2,0],'quaternion':[1,0,0,0]}},'deleted':[]}}))
    run(R/'tools/blender_pipeline/apply_layout_edit.py',req,blend)
   check=d/'check.py';check.write_text("import bpy,json\nbpy.ops.wm.open_mainfile(filepath="+repr(str(blend))+")\ns=bpy.context.scene;d=json.loads(s['hb_layout_overrides']);assert d['I05']['deleted']==['stock'];assert d['I05']['poses']['cart']['position']==[1,2,0];assert d['I08']=={'poses':{},'deleted':[]};assert tuple(bpy.data.objects['cart'].location)==(1,2,0)")
   run(check)
