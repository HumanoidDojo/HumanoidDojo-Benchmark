"""Apply a validated editor request to the authoritative Blender file."""
import bpy,json,sys,re
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
R=Path(__file__).resolve().parents[2];req=json.loads(Path(sys.argv[1]).read_text());source=Path(sys.argv[2]) if len(sys.argv)>2 else R/'source/blender_master'/f"{req['scene']}.blend"
bpy.ops.wm.open_mainfile(filepath=str(source),load_ui=False,use_scripts=False);s=bpy.context.scene
objects={re.sub('[^A-Za-z0-9_]+','_',o.get('task_instance',o.name)):o for o in s.objects if o.get('sim_body')}
changes=req['changes'];overrides=json.loads(s.get('hb_layout_overrides','{}'))
# Task overrides can contain only deletions or only poses. Normalize both scopes.
for entry in overrides.values():
    entry.setdefault('poses',{})
    entry.setdefault('deleted',[])
if req['scope']=='task':
    entry=overrides.setdefault(req['task'],{'poses':{},'deleted':[]})
    entry['poses'].update(changes['poses']);entry['deleted']=sorted(set(entry['deleted'])|set(changes['deleted']))
    for name in changes['deleted']:entry['poses'].pop(name,None)
else:
    for name,pose in changes['poses'].items():
        o=objects[name];scale=o.matrix_world.to_scale();o.matrix_world=Matrix.LocRotScale(Vector(pose['position']),Quaternion(pose['quaternion']),scale)
    removed=set()
    for name in changes['deleted']:
        o=objects[name];family=list(o.children_recursive)+[o]
        removed.update(re.sub('[^A-Za-z0-9_]+','_',c.get('task_instance',c.name)) for c in family if c.get('sim_body'))
        for c in family:bpy.data.objects.remove(c,do_unlink=True)
    changed=set(changes['poses'])|removed
    resets=json.loads(s.get('hb_task40_resets','{}'))
    for reset in resets.values():
        for name in list(reset):
            if re.sub('[^A-Za-z0-9_]+','_',name) in changed:reset.pop(name)
    for entry in overrides.values():
        for name in changed:entry['poses'].pop(name,None)
        entry['deleted']=[n for n in entry['deleted'] if n not in changed]
    s['hb_task40_resets']=json.dumps(resets)
    s['hb_contact_exclusions']=json.dumps([pair for pair in json.loads(s.get('hb_contact_exclusions','[]')) if not removed.intersection(pair)])
    # Removed furniture can own articulated joints with reset entries.
    joints=json.loads(s.get('hb_task40_joint_resets','{}'))
    for reset in joints.values():
        for name in list(reset):
            if any(name.startswith(n+'_') for n in removed):reset.pop(name)
    s['hb_task40_joint_resets']=json.dumps(joints)
s['hb_layout_overrides']=json.dumps(overrides);s['hb_manual_layout_edit']=json.dumps({'scope':req['scope'],'task':req.get('task'),'changes':changes})
bpy.context.view_layer.update();bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(source))
