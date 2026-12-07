"""Give sink door trim a real 12 mm floor clearance, in the Blender source."""
import bpy,json
from pathlib import Path
from mathutils import Matrix,Vector
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/three_bedroom_v10.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
for root in list(bpy.context.scene.objects):
 if 'kitchen_sink_hinge' not in str(root.get('task_instance','')) or root.get('hb_floor_clearance'):continue
 center=root.matrix_world.translation.z;A=Matrix.Identity(4);A[2][2]=.97;A[2][3]=center*.03
 objects=list(root.children_recursive);worlds={o.name:o.matrix_world.copy() for o in objects}
 for ob in objects:
  if ob.type=='MESH':
   ob.data=ob.data.copy();ob.data.transform(worlds[ob.name].inverted()@A@worlds[ob.name])
  if ob.get('hb_seed'):
   d=json.loads(ob['hb_seed']);local=worlds[ob.name].inverted()@A@worlds[ob.name]
   for c in d['collisions']:
    c['pos']=list(local@Vector(c['pos']))
    # Door main/trims are boxes rotated 90 degrees around local X.
    if c['type']=='box':c['size'][1]*=.97
    elif c['type']=='cylinder':c['size'][1]*=.97
   ob['hb_seed']=json.dumps(d)
 root['hb_floor_clearance']='12mm floor allowance; .97 vertical trim fit'
bpy.ops.wm.save_as_mainfile(filepath=str(p))
