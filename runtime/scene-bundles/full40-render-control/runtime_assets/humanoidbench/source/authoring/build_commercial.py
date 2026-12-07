"""Blender: refine commercial scenes, split physical bodies and export MJCF."""
import bpy,sys,math,json,re,hashlib,xml.etree.ElementTree as E
from pathlib import Path
from mathutils import Vector,Matrix
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor';KEY=sys.argv[sys.argv.index('--')+1]
# Reuse the authored furniture vocabulary, then open the existing editable scene.
src=(R/'work/v2/build_real.py').read_text(encoding='utf8').split("exec((Path(__file__).parent/'fast_geometry.py')")[0]
exec(src,globals())
bpy.ops.wm.open_mainfile(filepath=str(R/'outputs/v2/models'/f'{KEY}_v2.blend'))
scene=bpy.context.scene;M={m.name:m for m in bpy.data.materials};GROUP=None
for nam,col in [('screen','#162c36'),('aluminum','#bfc5c3'),('blue','#236db8'),('dark','#252e30'),('rubber','#242929')]:
 if nam not in M:material(nam,col,.35,.6 if nam=='aluminum' else 0)
exec((R/'work/v2/fast_geometry.py').read_text(encoding='utf8'),globals())
OUT=V;layout=json.loads((V/'scenes'/KEY/'layout.json').read_text(encoding='utf8'))
def remove_children(root):
 for ob in list(root.children_recursive):bpy.data.objects.remove(ob,do_unlink=True)
def jointroot(name,pos,axis=(0,0,1),limits=(0,95),mass=.65):
 global GROUP
 old=GROUP;GROUP=group(name,pos);GROUP.parent=old;GROUP['sim_joint']='hinge';GROUP['axis']=axis;GROUP['range']=limits;GROUP['mass']=mass;return old
def grasp(pos):GROUP['grasp']=pos
def handle(x,y,z,length=.16,axis='z'):
 if axis=='z':
  for zz in [z-length/2,z+length/2]:bar('Handle standoff',(x,y+.065,zz),(x,y,zz),.010,'steel')
  bar('Dex3 28mm grip',(x,y,z-length/2),(x,y,z+length/2),.014,'steel')
 else:
  for xx in [x-length/2,x+length/2]:bar('Handle standoff',(xx,y+.065,z),(xx,y,z),.01,'steel')
  bar('Dex3 28mm grip',(x-length/2,y,z),(x+length/2,y,z),.014,'steel')
 grasp((x,y,z))
def doublecab(root,w=1.2,d=.5,h=1.25):
 global GROUP
 remove_children(root);GROUP=root
 for x in [-w/2+.015,w/2-.015]:cube('Powder coated side',(.03,d,h),(x,0,h/2),'white',.006)
 cube('Inset cabinet back',(w-.04,.02,h-.04),(0,d/2-.01,h/2),'white')
 for z in ([.04,.45,.94,h-.02] if root.name.startswith('O03') else [.04,.45,.66,h-.02]):cube('Adjustable steel shelf',(w-.06,d-.045,.022),(0,.005,z-.011),'white',.003)
 for x in [-w/2+.04,w/2-.04]:
  for z in [.20+i*.045 for i in range(int((h-.25)/.045))]:cyl('Shelf pin',.003,.006,(x,.18,z),'steel','x',0)
 for side in [-1,1]:
  prev=jointroot(root.name+('_left' if side==-1 else '_right'),(side*(w/2-.02),-d/2-.022,.02),axis=(0,0,side),mass=.65)
  cx=-side*(w/4-.014);dw=w/2-.032
  cube('Folded door skin',(dw,.028,h-.055),(cx,0,(h-.055)/2),'sage',.006)
  cube('Recessed panel',(dw-.055,.006,h-.13),(cx,-.017,(h-.055)/2),'sage',.003)
  hx=-side*(w/2-.10);handle(hx,-.092,min(.87,h-.17))
  for z in [.19,h-.18]:cyl('Exposed barrel hinge',.009,.06,(0,.002,z),'steel')
  cyl('Cam lock',.008,.007,(hx,-.023,.70),'steel','y')
  GROUP=prev
 root['asset_id']='double_door_cabinet'
def liftbox(root):
 global GROUP
 remove_children(root);GROUP=root;carton(.32,.24,.20)
 # Raised reinforced carry handle leaves 60 mm of finger space above the lid.
 for x in [-.07,.07]:bar('Carry bracket',(x,0,.20),(x,0,.286),.012,'dark')
 bar('Single hand carry grip',(-.07,0,.286),(.07,0,.286),.014,'dark');grasp((0,0,.286));root['mass']=.65
def lightbin(root,w=.36,d=.28,h=.20):
 global GROUP
 remove_children(root);GROUP=root
 cube('Bin solid base',(w,d,.012),(0,0,.006),'blue',.004)
 for x in [-w/2+.007,w/2-.007]:cube('Open bin side',(.014,d,h),(x,0,h/2),'blue',.006)
 cube('Bin rear wall',(w,.014,h),(0,d/2-.007,h/2),'blue',.004)
 lip=min(.14,h-.02);cube('Open top retaining lip',(w,.014,lip),(0,-d/2+.007,lip/2),'blue',.004)
 for x in [-w/2+.03,w/2-.03]:
  for y in [-.08,.02,.10]:cube('Injection rib',(.018,.01,h-.018),(x,y,h/2),'blue',.001)
 # Center bail stays above contents, ample space for Dex3 fingers.
 for x in [-w/2+.015,w/2-.015]:bar('Carry bail upright',(x,.065,h*.6),(x,.065,h+.075),.008,'dark')
 bar('Bin centered carry grip',(-w/2+.015,.065,h+.075),(w/2-.015,.065,h+.075),.014,'dark')
 grasp((0,.065,h+.075));root['mass']=.28
def part(root,kind=0):
 global GROUP
 GROUP=root
 if kind%3==0:
  cyl('Tube shaft',.020,.115,(0,0,.020),'steel','x',.002)
  for x in [-.055,.055]:cyl('Machined tube collar',.027,.009,(x,0,.020),'aluminum','x',.001)
 elif kind%3==1:
  cyl('Thin spindle',.009,.13,(0,0,.014),'steel','x',.001)
  for x in [-.048,.048]:cyl('Shoulder bush',.014,.016,(x,0,.014),'dark','x',.001)
 else:
  cube('L bracket foot',(.08,.04,.012),(0,0,.006),'aluminum',.003)
  cube('L bracket upright',(.018,.04,.055),(-.03,0,.033),'aluminum',.003)
  cyl('Locator stud',.007,.016,(.018,0,.02),'steel',bevel=.001)
 root['mass']=.035 if kind%3==1 else .055;grasp((0,0,.03))

roots=[o for o in scene.objects if o.type=='EMPTY' and not o.parent and o.get('asset_id')]
for root in roots:
 kind=root.get('asset_id');id=root.get('task_instance',root.name.split('__')[0])
 if kind in ['file_cabinet','office_storage']:doublecab(root,h=1.25)
 elif kind=='carton':liftbox(root)
 elif kind=='parts_bin':lightbin(root)
 elif kind in ['thick_pipe','thin_pipe','irregular_part']:
  remove_children(root);part(root,['thick_pipe','thin_pipe','irregular_part'].index(kind))
 elif kind=='file_box':
  GROUP=root;handle(0,-.225,.19,.13);root['mass']=.18
 elif kind in ['shopping_basket','storage_basket']:root['mass']=.32;root['grasp']=(0,0,.41)
 elif kind=='bottle':root['mass']=.22;root['grasp']=(0,0,.13)
 elif kind=='product_box':root['mass']=.12;root['grasp']=(0,0,.13)
 elif kind in ['tape','marker','eraser','cushion','organizer','pen_cup']:root['mass']={'tape':.08,'marker':.025,'eraser':.06,'cushion':.15,'organizer':.12,'pen_cup':.08}[kind]
 elif kind in ['office_chair','tier_cart','flat_cart'] and id in ['O07','F05','F06']:root['mass']=6 if id=='O07' else 7
 if root.get('mass') is not None:root['sim_joint']='free'
 # Original hinged glass fridges and warehouse door become physical assemblies.
 for ob in root.children_recursive:
  if ob.type=='EMPTY' and 'hinge' in ob.name:
   ob.rotation_euler.z=0;ob['sim_joint']='hinge';ob['axis']=(0,0,1 if kind=='warehouse_door' else -1);ob['range']=(0,92);ob['mass']=1.1
   ob['grasp']=(.86,-.07,.88) if kind=='fridge' else (.95,-.08,1.04)
 if kind=='fridge':
  GROUP=root
  # Glass shelves: stable continuous support below the existing wire grid.
  for z in [.30,.75,1.17,1.57]:cube('Clear shelf',(.88,.63,.008),(0,.025,z-.004),'glass',.002)
  cube('Temperature display',(.12,.012,.045),(0,-.384,1.91),'screen',.004)
  text('Cold display','4 C',(0,-.393,1.899),.018,'paper')
  for x in [-.475,.475]:cube('Door seal',(.015,.012,1.68),(x,-.385,1.05),'rubber',.002)
GROUP=None
if KEY=='office':
 bpy.data.objects['O16__file_box'].rotation_euler.y=0
 for id,z in [('O15',.452),('O16',.662)]:
  bpy.data.objects[id+'__file_box'].location.z=z;bpy.data.objects[id+'__file_box'].location.y=5.74
 bpy.data.objects['O07__office_chair'].location.z=.009
 bpy.data.objects['O08__storage_basket'].location.z=.006
 bpy.data.objects['O09__cushion'].location.x=4.10
 # Lower board to suit the 1.32 m G1: main working zone 0.70–1.10 m.
 bpy.data.objects['O05__whiteboard'].location.z=.66
if KEY=='retail':
 bpy.data.objects['R07__shopping_basket'].location.z=.006
 bpy.data.objects['R12__bottle'].location.z=.754
 for ob in scene.objects:
  if ob.type=='EMPTY' and ob.name.startswith('R06_hinge'):ob.location.y-=.02
 # Task items originally on 1.2 m tier move to an accessible lower tier, new unoccupied positions.
 for id,x,y in [('R22',2.62,7.12),('R24',7.92,7.12)]:
  ob=bpy.data.objects[id+('__product_box' if id=='R22' else '__bottle')];ob.location=(x,y,.752)
 # Keep collision-safe separation from static display stock by removing display products in task slots.
 for ob in [o for o in scene.objects if o.type=='EMPTY' and o.name.startswith('Shelf merchandise')]:
  if ob:
   bpy.context.view_layer.update();p=ob.matrix_world.translation
   if any((p-bpy.data.objects[id+('__product_box' if id=='R22' else '__bottle')].location).length<.24 for id in ['R22','R24']):
    remove_children(ob);bpy.data.objects.remove(ob,do_unlink=True)
if KEY=='factory':
 # A full parts picking row on the east wall, away from the central transport aisle.
 GROUP=group('F30__parts_rack',(11.52,2.8,0),-90);GROUP['asset_id']='parts_rack';rackroot=GROUP
 for x in [-1.14,1.14]:
  for y in [-.20,.20]:cube('Rack powder coated upright',(.045,.045,1.45),(x,y,.725),'dark')
 for z in [.28,.61,.94]:
  cube('Rack shelf',(2.28,.43,.025),(0,0,z-.0125),'white',.003)
  cube('Rack fascia',(2.28,.026,.065),(0,-.22,z-.03),'blue',.003)
 for col in range(6):
  for tier,z in enumerate([.28,.61,.94]):
   x=-.95+col*.38;local=Vector((x,0,z+.002));world=rackroot.matrix_world@local if False else Vector((11.52,2.8-x,z+.002))
   GROUP=None;br=group(f'F30_bin_{tier}_{col}',world,-90);br['sim_joint']='free';br['asset_id']='picking_bin';lightbin(br,.34,.28,.12)
   # Twelve individually simulated parts per bin in three interleaved layers.
   for layer in range(3):
    for j in range(4):
     lx=(-.065 if j%2==0 else .065);ly=(-.065 if j<2 else .065)
     p=Vector((world.x+ly,world.y-lx,world.z+.022+layer*.060))
     GROUP=None;pr=group(f'F30_part_{tier}_{col}_{layer}_{j}',p,-90);pr['sim_joint']='free';pr['asset_id']='loose_part';part(pr,(col+layer)%3)
   GROUP=rackroot;text('Bin location label',f'{tier+1}-{col+1}',(x,-.237,z-.044),.025,'paper')
 GROUP=None
 # Only the two lower rows are normal picking targets; high row is reserve stock.
 layout['parts_row']={'id':'F30','bins':18,'parts_per_bin':12,'primary_pick_rows':[0,1,2],'shelf_heights_m':[.28,.61,.94],'position_m':[11.52,2.8,0],'loaded_bin_max_kg':.94}
 bpy.data.objects['F13__thick_pipe'].location.z+=.008
 bpy.data.objects['F07__warehouse_door'].location.x+=.04;bpy.data.objects['F07__warehouse_door'].scale.x=.94

# Wheel axles are genuine hinges, not rigid wheels sliding with the chassis.
for root in roots:
 if root.get('task_instance') not in ['O07','F05','F06']:continue
 for i,ob in enumerate([c for c in root.children_recursive if c.type=='MESH' and c.name.startswith(('Rubber wheel','Twin caster'))]):
  GROUP=root;prev=jointroot(root.get('task_instance')+'_wheel_'+str(i),tuple(ob.location),axis=(1,0,0),limits=(-100000,100000),mass=.12)
  GROUP['damping']=.001;GROUP['frictionloss']=.0002
  ob.parent=GROUP;ob.location=(0,0,0);GROUP=prev
GROUP=None

# Physical body ownership: task roots and articulated nodes. Flatten decorative subgroups.
bpy.context.view_layer.update()
for root in [o for o in scene.objects if o.type=='EMPTY' and not o.parent]:root['sim_body']=True
for ob in scene.objects:
 if ob.get('sim_joint'):ob['sim_body']=True
scene['robot_design']='G1 EDU + Dex3-1; conservative single-hand training props'
scene['version']='3.0 physically interactive indoor'
exec((R/'work/v3/export_blender.py').read_text(encoding='utf8'),globals())
scene.cycles.use_auto_tile=False;scene.render.threads_mode='FIXED';scene.render.threads=8;scene.cycles.samples=24
scene.render.resolution_x=3840;scene.render.resolution_y=2560;scene.render.resolution_percentage=100
scene.render.filepath=str(V/'renders'/f'{KEY}_4k.png')
for im in bpy.data.images:
 if im.source=='FILE':
  try:im.pack()
  except:pass
bpy.ops.wm.save_as_mainfile(filepath=str(V/'models'/f'{KEY}.blend'))
# GLB has native material maps, no generated image approximations.
bpy.ops.export_scene.gltf(filepath=str(V/'models'/f'{KEY}.glb'),export_format='GLB',export_apply=True,export_extras=True,export_lights=False,export_cameras=False)
(V/'scenes'/KEY/'layout.json').write_text(json.dumps(layout,ensure_ascii=False,indent=2),encoding='utf8')
print('V3_BUILT',KEY,flush=True)
