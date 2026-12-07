"""Author O11 in the original right drawer of the LEFT WALL wooden credenza.

The original oak drawer fronts are preserved. Both charcoal handles become
matching compact rounded U-pulls for Dex3 fingers. A Boolean cavity retains the
carcass outer-face UVs; hidden shell panels preserve its open interior.
"""
from pathlib import Path
import bpy,json,math,hashlib
from mathutils import Matrix,Vector
R=Path(__file__).resolve().parents[2]
p=R/'source/blender_master/office.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
s=bpy.context.scene;TAG='hb_office_o11_20261121'
get=lambda n:next(o for o in s.objects if o.get('task_instance')==n)
credenza=get('Printer credenza');carcass=bpy.data.objects['Counter carcass']
front=bpy.data.objects['Drawer front.001'];handle=bpy.data.objects['Drawer handle.001']
left_handle=bpy.data.objects['Drawer handle']
handle_archive='HB_O11_original_credenza_handle_mesh'
if not bpy.data.meshes.get(handle_archive):
    original_handle=handle.data.copy();original_handle.name=handle_archive;original_handle.use_fake_user=True
# Store and restore original authored panels before deleting replaceable pieces.
key='hb_o11_original_wall_drawer_transforms'
original=json.loads(s[key]) if s.get(key) else {o.name:[list(row) for row in o.matrix_local] for o in [front,handle]}
for o in [left_handle]:
    if o.name not in original:original[o.name]=[list(row)for row in o.matrix_local]
s[key]=json.dumps(original)
for o in [front,handle,left_handle]:
    o.parent=credenza;o.matrix_parent_inverse=Matrix.Identity(4);o.matrix_basis=Matrix(original[o.name])
for o in list(s.objects):
    if o.get(TAG):bpy.data.objects.remove(o,do_unlink=True)
archive='HB_O11_original_credenza_carcass_mesh'
if not bpy.data.meshes.get(archive):
    original_mesh=carcass.data.copy();original_mesh.name=archive;original_mesh.use_fake_user=True
carcass.data=bpy.data.meshes[archive].copy()
carcass['hb_no_collision']=True

def mark(o):o[TAG]=True;return o

def body(name,pos,parent=None,joint=None,mass=1.):
    o=mark(bpy.data.objects.new(name,None));s.collection.objects.link(o);o.parent=parent;o.location=pos
    for k,v in {'sim_body':True,'task_instance':name,'hb_body_id':name,'asset_id':name,'mass':mass}.items():o[k]=v
    if joint:o['sim_joint']=joint
    return o

def material(name,color):
    m=bpy.data.materials.get(name) or bpy.data.materials.new(name);m.use_nodes=True
    b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=.3
    return m
blue=material('O11_stapler_blue',(.025,.18,.32));black=bpy.data.materials['rubber'];metal=bpy.data.materials['aluminum'];oak=bpy.data.materials['oak']
interior=material('O11_cavity_dark_plywood',(.075,.052,.032))
tray_wood=material('O11_drawer_birch_plywood',(.40,.30,.18))
runner=material('O11_drawer_steel_runner',(.32,.35,.38))
for ma in (interior,tray_wood,runner):ma.node_tree.nodes.get('Principled BSDF').inputs['Roughness'].default_value=.65
runner.node_tree.nodes.get('Principled BSDF').inputs['Metallic'].default_value=.75

def box(parent,name,pos,dim,ma,bevel=.002,collision_only=False):
    bpy.ops.mesh.primitive_cube_add(size=1);o=mark(bpy.context.object);o.name=name;o.parent=parent;o.location=pos;o.scale=dim;o.data.materials.append(ma);o['hb_collision_type']='box'
    if bevel:m=o.modifiers.new('Manufactured edge radius','BEVEL');m.width=bevel;m.segments=3
    if collision_only:o['hb_collision_only']=True;o.hide_render=True
    return o
# Cut only the original right-drawer cavity; original exterior material/UVs stay.
cutter=box(credenza,'O11_CavityTool',(.311,-.029,.6215),(.592,.502,.197),oak,0)
bpy.context.view_layer.update();bpy.context.view_layer.objects.active=carcass
mod=carcass.modifiers.new('Right drawer hollow interior','BOOLEAN');mod.operation='DIFFERENCE';mod.solver='EXACT';mod.object=cutter
while carcass.modifiers.find(mod.name)>0:bpy.ops.object.modifier_move_up(modifier=mod.name)
bpy.ops.object.modifier_apply(modifier=mod.name);bpy.data.objects.remove(cutter,do_unlink=True)
# Shell collision reproduces remaining solids; never use the former filled box.
for name,pos,dim in [
    ('lower',(0,0,.2615),(1.25,.48,.523)),
    ('left',(-.305,0,.6415),(.640,.48,.237)),
    ('right',(.616,0,.6415),(.018,.48,.237)),
    ('back',(.311,.231,.6415),(.592,.018,.237)),
    ('roof',(.311,-.009,.740),(.592,.462,.040)),
]:box(credenza,'O11_credenza_collision_'+name,pos,dim,oak,0,True)
# Real 2 mm liners against the Boolean-cut interior, never across the mouth.
for name,pos,dim in [
    ('left',(.016,-.009,.6215),(.002,.462,.197)),
    ('right',(.606,-.009,.6215),(.002,.462,.197)),
    ('back',(.311,.220,.6215),(.588,.002,.197)),
    ('roof',(.311,-.009,.719),(.588,.462,.002)),
    ('base',(.311,-.009,.524),(.588,.462,.002)),
]:box(credenza,'O11_cavity_liner_'+name,pos,dim,interior,.0004)
# Solid, separated fixed/moving steel sections. The slide joint supplies their
# bearing constraint; all sections are included in the explicit geometry sweep.
for x,label in [(.020,'left'),(.6035,'right')]:
    box(credenza,'O11_fixed_runner_'+label,(x,-.0175,.586),(.003,.435,.026),runner,.0007)
drawer=body('O_desk_right_drawer',(.3125,0,.535),credenza,'slide',1.3)
for k,v in {'axis':(0,-1,0),'range':(0,.32),'damping':2.4,'frictionloss':.7,'stiffness':0.,'grasp':(0,-.325,.125),'hb_friction':(.65,.006,.0005),'hb_center_of_mass':(0,-.035,.065),'hb_diagonal_inertia':(.022,.038,.053)}.items():drawer[k]=v
# Preserve the original fascia exactly; retain the handle object and dark shader
# while deliberately replacing its undersized geometry with a graspable U-loop.
bpy.context.view_layer.update()
for o in [front,handle]:
    world=o.matrix_world.copy();o.parent=drawer;o.matrix_world=world
cube_corners=[(-1,-1,-1),(-1,-1,1),(-1,1,-1),(-1,1,1),(1,-1,-1),(1,-1,1),(1,1,-1),(1,1,1)]
cube_faces=[(0,4,6,2),(1,3,7,5),(0,1,5,4),(2,6,7,3),(0,2,3,1),(4,5,7,6)]
def compact_handle(obj,parent,bar_center,prefix):
    obj.parent=parent;obj.matrix_parent_inverse=Matrix.Identity(4);obj.matrix_basis=Matrix.Translation(bar_center)
    obj['hb_no_collision']=True
    obj['hb_o11_handle_revision']='180mm rounded U-pull,20mm grip,140x55mm clear opening'
    cx,cy,cz=bar_center
    members=[('bar',(cx,cy,cz),(.180,.020,.020)),
             ('post_left',(cx-.080,cy+.0325,cz),(.020,.065,.020)),
             ('post_right',(cx+.080,cy+.0325,cz),(.020,.065,.020))]
    vertices=[];faces=[]
    for name,center,dimensions in members:
        offset=len(vertices)
        vertices.extend([tuple(Vector(center)-obj.location+Vector(tuple(a*b*.5 for a,b in zip(corner,dimensions))))for corner in cube_corners])
        faces.extend([tuple(offset+i for i in reversed(face))for face in cube_faces])
        box(parent,prefix+name+'_collision',center,dimensions,bpy.data.materials['dark'],0,True)
    mesh=bpy.data.meshes.new('O11_compact_charcoal_U_handle_mesh');mesh.from_pydata(vertices,[],faces);mesh.materials.append(bpy.data.materials['dark']);mesh.update();obj.data=mesh
    for modifier in obj.modifiers:
        if modifier.type=='BEVEL':modifier.width=.004;modifier.segments=4
    return members
members=compact_handle(handle,drawer,(0,-.325,.125),'O11_handle_')
left_members=compact_handle(left_handle,credenza,(-.3125,-.325,.660),'O11_left_handle_')
box(drawer,'O11_drawer_floor',(0,-.0175,0),(.570,.455,.012),tray_wood)
# Low plywood drawer box behind the taller, completely unchanged oak fascia.
# The 94 mm side/back boards leave a genuine 83 mm opening below the ceiling.
for sign in (-1,1):
    box(drawer,'O11_drawer_side_'+str(sign),(sign*.279,-.0175,.053),(.012,.455,.094),tray_wood)
    box(drawer,'O11_moving_runner_'+str(sign),(sign*.286,-.0175,.051),(.002,.435,.018),runner,.0005)
box(drawer,'O11_drawer_back',(0,.204,.053),(.546,.012,.094),tray_wood)
bpy.context.view_layer.update()
start=credenza.matrix_world@Vector((.3125,0,.5413))
stapler=body('O_stapler',tuple(start),joint='free',mass=.26);stapler.rotation_euler.z=math.pi/2
for k,v in {'grasp':(0,0,.045),'hb_center_of_mass':(.012,0,.025),'hb_diagonal_inertia':(.00011,.00092,.00102),'hb_friction':(.85,.006,.0005),'hb_grasp_width_m':.052,'hb_dimensions_m':(.215,.052,.090)}.items():stapler[k]=v
box(stapler,'O11_stapler_rubber_base',(0,0,.006),(.215,.052,.012),black)
box(stapler,'O11_stapler_anvil_plate',(-.065,0,.014),(.070,.041,.004),metal,.001)
box(stapler,'O11_stapler_base_spine',(.028,0,.016),(.147,.042,.012),blue)
box(stapler,'O11_stapler_magazine',(-.009,0,.033),(.187,.027,.014),metal,.001)
cap=box(stapler,'O11_stapler_top_handle',(.007,0,.058),(.185,.048,.018),blue,.075);cap.rotation_euler.y=-.22
box(stapler,'O11_stapler_rear_hinge',(.086,0,.042),(.032,.052,.065),black)
box(stapler,'O11_stapler_front_striker',(-.086,0,.041),(.013,.031,.025),metal,.001)
resets=json.loads(s.get('hb_task40_resets','{}'));resets['O11']={'O_stapler':{'position':list(start),'quaternion':[2**-.5,0,0,2**-.5]}};s['hb_task40_resets']=json.dumps(resets)
joints=json.loads(s.get('hb_task40_joint_resets','{}'));joints['O11']={'O_desk_right_drawer_joint':0.};s['hb_task40_joint_resets']=json.dumps(joints)
spawns=json.loads(s.get('hb_task40_robot_spawns','{}'));spawns['O11']={'xy':[1.48,3.8625],'yaw':math.pi,'operation_side':'east aisle facing west toward LEFT WALL wooden Printer credenza; right drawer is north/+Y'};s['hb_task40_robot_spawns']=json.dumps(spawns)
goals=json.loads(s.get('hb_task40_goals','{}'));goals['O11']={'drawer_extract':{'drawer':'O_desk_right_drawer','object':'O_stapler','open_distance_m':.24,'local_min':[-.273,-.242,.006],'local_max':[.273,.198,.170],'lift_distance_m':.04,'stable_hold_s':1.,'fixture':'Printer_credenza','description':'Original right oak drawer in the LEFT WALL wooden printer credenza; pull toward east/+X, fully extract enlarged stapler.'}};s['hb_task40_goals']=json.dumps(goals)
changes=[c for c in json.loads(s.get('hb_changes','[]'))if 'office_O11'not in c];changes.append({'office_O11':'Preserve original oak fascias,cavity,runners and inward80mm stapler. Both handles now matching compact charcoal rounded U-pulls:180mm span,20mm grip,140x55mm open aperture; three separate physical members each. Left stays fixed. Other tasks unchanged.'});s['hb_changes']=json.dumps(changes)
s['task_count']=11;s['hb_o11_revision']='20261121-compact-matching-charcoal-handles';bpy.context.view_layer.update();bpy.ops.wm.save_as_mainfile(filepath=str(p))
report={'scene':'office','task':'O11','fixture':'Printer_credenza','blender_fixture':'Printer credenza','drawer':'O_desk_right_drawer','drawer_joint':'O_desk_right_drawer_joint','drawer_origin_world':list(drawer.matrix_world.translation),'axis_world':[1,0,0],'range_m':[0,.32],'original_visible_parts':['Drawer front.001','Drawer handle.001'],'stapler':'O_stapler','stapler_position':list(start),'stapler_quaternion':[2**-.5,0,0,2**-.5],'stapler_nominal_dimensions_m':[.215,.052,.09],'mass_kg':.26,'cavity_local':goals['O11']['drawer_extract'],'source':str(p.relative_to(R)),'scope':'authored object task props; no autonomous robot grasp policy'}
report['construction']={'cavity_raw_width_m':.592,'liner_thickness_m':.002,'cavity_lined_width_m':.588,'drawer_external_width_m':.570,'side_air_gaps_m':[.0105,.0075],'runner_pair_min_air_gap_m':.0025,'drawer_box_side_back_height_m':.094,'clear_air_above_drawer_back_m':.083,'closed_fascia_top_reveal_m':.003,'original_fascia':'unchanged mesh, UV, shader and closed world transform','handle':'Deliberately enlarged three-member U-loop; original object identity and dark material retained. Separate solid members leave actual opening; no overall bounding-box collider.','cavity_repair':'True cut interior, no fixed front face or filled collision box. Solid inner liners and separated fixed/moving steel runners.'}
report['handle']={'original_outer_span_m':.200,'previous_large_outer_span_m':.260,'outer_span_m':.180,'bar_cross_section_m':[.020,.020],'bar_bevel_m':.004,'bar_center_drawer_local_m':[0,-.325,.125],'post_center_x_m':[-.080,.080],'inner_clear_span_m':.140,'inner_front_clearance_m':.055,'physical_members':[{'name':'O11_handle_'+name+'_collision','center_drawer_local_m':list(center),'dimensions_m':list(dimensions)}for name,center,dimensions in members],'original_material':'dark','grasp_site':'O_desk_right_drawer_grasp','material_preserved':True,'adjacent_left_handle':{'object':'Drawer handle','fixed':True,'same_geometry_and_material':True,'bar_center_fixture_local_m':[-.3125,-.325,.660],'physical_members':[{'name':'O11_left_handle_'+name+'_collision','center_fixture_local_m':list(center),'dimensions_m':list(dimensions)}for name,center,dimensions in left_members]}}
report['stapler_inward_displacement_m']=.080
report['original_visible_parts']=['Drawer front','Drawer front.001'];report['modified_original_parts']=['Drawer handle','Drawer handle.001']
report['source_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
out=R/'artifacts/task_expansion_20261121';(out/'office_authoring.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
