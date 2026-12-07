"""Arrange display stock in non-overlapping single-layer grids in Blender."""
import bpy
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/factory.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
s=bpy.context.scene
if not s.get('hb_display_parts_spaced'):
 O={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')}
 for name,o in O.items():
  if not name.startswith('F30_part_'):continue
  a,b,c,d=map(int,name.removeprefix('F30_part_').split('_'));bin=O[f'F30_bin_{a}_{b}'];o.scale*=.5;bpy.context.view_layer.update()
  pts=[ch.matrix_world@Vector(v) for ch in o.children_recursive if ch.type=='MESH' for v in ch.bound_box];lo=Vector([min(v[i] for v in pts) for i in range(3)]);hi=Vector([max(v[i] for v in pts) for i in range(3)])
  target=bin.matrix_world.translation+Vector(((c-1)*.075,(d-1.5)*.075,.018))
  o.location+=target-Vector(((lo.x+hi.x)/2,(lo.y+hi.y)/2,lo.z))
 s['hb_display_parts_spaced']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p))
