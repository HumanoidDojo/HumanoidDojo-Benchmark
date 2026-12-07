"""Reference apartment only: reuse H06 plush for H09, group bin and left lamp table."""
import bpy,json,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/reference_apartment.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if not s.get('hb_shared_h06_h09_v1'):
 backup=R/'source/history/shared_h06_h09_v1'/p.name;backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,backup)
 O={o.get('task_instance'):o for o in s.objects if o.get('sim_body')};old=O['H_doll_large'];removed={o.get('task_instance') for o in [old,*old.children_recursive] if o.get('sim_body')}
 for c in list(old.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
 bpy.data.objects.remove(old,do_unlink=True)
 O['H_toy_bin'].location.x=2.15;O['H_toy_bin'].location.y=7.25
 O['H_doll_small'].location.x=.70;O['H_doll_small'].location.y=7.66
 res=json.loads(s.get('hb_task40_resets','{}'))
 for poses in res.values():
  for n in removed|{'H_toy_bin','H_doll_small','H_doll_floor'}:poses.pop(n,None)
 s['hb_task40_resets']=json.dumps(res)
 layouts=json.loads(s.get('hb_layout_overrides','{}'))
 for entry in layouts.values():
  for n in removed|{'H_toy_bin','H_doll_small','H_doll_floor'}:entry.get('poses',{}).pop(n,None)
  entry['deleted']=[n for n in entry.get('deleted',[]) if n not in removed]
 s['hb_layout_overrides']=json.dumps(layouts)
 ex=json.loads(s.get('hb_contact_exclusions','[]'));s['hb_contact_exclusions']=json.dumps([pair for pair in ex if not removed.intersection(pair)])
 sp=json.loads(s['hb_task40_robot_spawns']);sp['H09']=sp['H06'].copy();s['hb_task40_robot_spawns']=json.dumps(sp)
 if s.get('hb_compliant_plush_v1'):s['hb_compliant_plush_v1']=json.dumps([r for r in json.loads(s['hb_compliant_plush_v1']) if r['id']!='H_doll_large'])
 s['hb_shared_h06_h09_v1']='H09 shares H_doll_floor with H06; bin beside ottoman; small plush on left/south lamp table.'
 bpy.ops.wm.save_as_mainfile(filepath=str(p))
