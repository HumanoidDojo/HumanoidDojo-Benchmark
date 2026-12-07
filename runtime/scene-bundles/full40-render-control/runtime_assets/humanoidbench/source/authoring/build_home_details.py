import bpy,sys,math,json,re,hashlib,xml.etree.ElementTree as E
from pathlib import Path
from mathutils import Vector,Matrix
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor';HOME=sys.argv[sys.argv.index('--')+1]
src=(R/'work/v2/build_real.py').read_text(encoding='utf8').split("exec((Path(__file__).parent/'fast_geometry.py')")[0];exec(src,globals())
exec((R/'work/v2/fast_geometry.py').read_text(encoding='utf8'),globals())
KEY=HOME+'_details';(V/'scenes'/KEY).mkdir(exist_ok=True);layout={'room_m':[1,1,1]};GROUP=None
root=E.parse(V/'scenes'/HOME/'scene.xml').getroot();selected=[];changes={};replacement_collisions={}
def num(s):return list(map(float,s.split()))
def grip(x,y,z):
 for zz in [z-.075,z+.075]:bar('Bracket',(x,y+.07,zz),(x,y,zz),.009,'steel')
 bar('Dex3 grip',(x,y,z-.075),(x,y,z+.075),.014,'steel')
for body in root.findall('.//body'):
 name=body.get('name','');geoms=body.findall('geom')
 # Rebuild simple cabinet carcasses and doors. Keep detailed native RoboCasa internals.
 relevant=any(g.get('name','').endswith(('cap0_collision','panel_0_collision','panel_1_collision','door_panel_collision')) for g in geoms)
 if not relevant or name.startswith('washer'):continue
 GROUP=group(name);GROUP['sim_body']=True;selected.append(name)
 isfridge=name.startswith('fridge');isoven=name.startswith('oven');isdoor=('door' in name)
 for g in geoms:
  if g.get('group')!='2' or g.get('type')!='box':continue
  gn=g.get('name','');pos=num(g.get('pos','0 0 0'));size=[2*x for x in num(g.get('size'))]
  if 'handle' in gn:
   pos[1]=-.095;pos[2]=min(pos[2],.93);grip(*pos);changes.setdefault(name,{})['handle']=pos;continue
  mat='steel' if isfridge and isdoor else 'dark' if isoven and isdoor else 'oak' if any(s in name for s in ['wardrobe','bedside','nightstand','console','storage']) else 'white'
  if 'basin' in gn:mat='steel'
  if 'faucet' in gn or 'spout' in gn:
   # Cylindrical plumbing replaces square pipes.
   if 'faucet' in gn:cyl('Mixer tap',.016,size[2],pos,'steel',bevel=.003)
   else:cyl('Curved spout end',.014,size[1],pos,'steel','y',.003)
   continue
  cube('Rebuilt '+gn,size,pos,mat,.008 if 'panel' in gn else .004)
  if isdoor and 'panel' in gn:
   w,d,h=size
   if isfridge:
    for xx in [pos[0]-w/2+.018,pos[0]+w/2-.018]:cube('Magnetic gasket',(.012,.012,h-.025),(xx,.023,pos[2]),'rubber',.003)
    for zz in [pos[2]-h/2+.018,pos[2]+h/2-.018]:cube('Magnetic gasket',(w-.025,.012,.012),(pos[0],.023,zz),'rubber',.003)
    cube('Brushed steel badge',(.09,.004,.02),(pos[0],-.022,h-.13),'dark',.002)
    text('Appliance brand','COLD',(pos[0]-.035,-.026,h-.135),.012,'paper')
   elif isoven:
    cube('Oven glass frame',(w-.08,.012,h-.16),(pos[0],-.023,pos[2]),'dark',.012)
    cube('Oven inspection glass',(w-.14,.008,h-.24),(pos[0],-.031,pos[2]),'glass',.012)
   else:
    for zz in [pos[2]-h/2+.10,pos[2]+h/2-.10]:cyl('Soft close barrel',.009,.055,(0,.025,zz),'steel')
 if not isdoor:
  caps=[g for g in geoms if g.get('name','').endswith('cap1_collision')]
  if caps:
   g=caps[0];sz=num(g.get('size'));pos=num(g.get('pos'));w,d,h=sz[0]*2,sz[1]*2,pos[2]+sz[2]
   cube('Recessed toe kick',(w-.06,.035,.055),(0,-d/2+.04,.045),'dark',.002)
   if isfridge:
    for zz in [.11+i*.018 for i in range(5)]:cube('Compressor ventilation',(w-.10,.012,.004),(0,-d/2-.003,zz),'dark',.001)
    for x in [-w/2+.035,w/2-.035]:cube('Interior LED strip',(.01,.01,h-.30),(x,-d/2+.06,h/2),'lamp',.002)
    for z in [.594,1.188]:
     cube('Glass shelf insert',(w-.055,d-.08,.005),(0,0,z+.013),'glass',.002)
     cube('Shelf aluminum front',(w-.06,.015,.015),(0,-d/2+.05,z),'aluminum',.002)
   if isoven:
    cube('Control fascia',(w-.04,.025,.10),(0,-d/2-.015,h-.055),'steel',.004)
    for x in [-w*.32,w*.32]:cyl('Function selector',.023,.026,(x,-d/2-.045,h-.055),'dark','y',.003)
    cube('Oven display',(.18,.006,.044),(0,-d/2-.031,h-.055),'screen',.003)
    text('Clock','12:00',(-.055,-d/2-.036,h-.065),.025,'paper')
    for x in [-w*.25,w*.25]:
     for y in [-d*.22,d*.22]:torus('Induction zone',.09,.002,(x,y,h+.015),'steel')

# Native front-loading washer: hollow drum, circular door, seal, selector and detergent drawer.
if HOME=='reference_apartment':
 GROUP=group('washer');GROUP['sim_body']=True;selected.append('washer');w=.67;d=.66;h=.88
 for x in [-.3225,.3225]:cube('Washer enamel side',(.025,d,h),(x,0,h/2),'white',.009)
 for z in [.025,.865]:cube('Washer horizontal',(w,d,.025),(0,0,z),'white',.008)
 cube('Washer rear',(w,.025,h),(0,.3175,.44),'white',.006)
 cube('Control fascia',(w-.025,.055,.13),(0,-.316,.795),'white',.008)
 cube('Lower kick panel',(w-.025,.045,.13),(0,-.322,.09),'white',.006)
 # Annular enamel front, rectangular outer boundary and circular opening.
 vs=[];fs=[];N=96;zc=.44;r=.205
 for dep in [-.349,-.327]:
  for outer in [False,True]:
   for i in range(N):
    a=2*math.pi*i/N;cx,sz=math.cos(a),math.sin(a);rr=min(.322/max(abs(cx),1e-8),.285/max(abs(sz),1e-8)) if outer else r
    vs.append((rr*cx,dep,zc+rr*sz))
 for i in range(N):
  j=(i+1)%N
  fs.extend([(i,j,N+j,N+i),(2*N+i,3*N+i,3*N+j,2*N+j),(i,2*N+i,2*N+j,j),(N+i,N+j,3*N+j,3*N+i)])
 primitive('Annular enamel fascia',vs,fs,(0,0,0),'white',.002,key='washerfront')
 torus('Rubber bellows',.205,.021,(0,-.34,.44),'rubber',(math.pi/2,0,0))
 # Drum staves and rear dish leave the loading cavity physically open.
 for i in range(40):
  a=2*math.pi*i/40;x=.207*math.cos(a);z=.44+.207*math.sin(a)
  ob=cube('Stainless drum stave',(.036,.46,.008),(x,-.065,z),'steel',.001);ob.rotation_euler.y=math.pi/2-a
  for y in [-.24,-.14,-.04,.06]:cyl('Drum perforation',.003,.001,(x*.992,y,.44+(z-.44)*.992),'dark','y',0,12)
 cyl('Drum rear',.211,.012,(0,.175,.44),'steel','y',.002)
 for x in [-.23,.23]:
  for y in [-.24,.24]:cyl('Rubber levelling foot',.025,.025,(x,y,.0125),'rubber')
 cube('Detergent drawer',(.19,.015,.075),(-.215,-.352,.793),'white',.004)
 cube('Drawer finger notch',(.11,.008,.012),(-.215,-.363,.776),'dark',.003)
 cyl('Program dial',.033,.026,(-.04,-.36,.795),'steel','y',.003)
 cube('Cycle display',(.18,.009,.055),(.16,-.349,.8),'screen',.004)
 text('Cycle time','0:45',(.105,-.357,.789),.025,'paper')
 for x in [.08,.13,.18,.23]:cyl('Touch control',.006,.003,(x,-.354,.75),'dark','y',.001)
 text('Washer rating','8 kg  /  ECO',(-.29,-.354,.725),.015,'dark')
 GROUP=group('washer_door_0');GROUP['sim_body']=True;selected.append('washer_door_0')
 # Door body origin is its actual hinge pivot; center offset 0.23 m.
 torus('Circular chrome bezel',.221,.018,(.23,0,0),'steel',(math.pi/2,0,0))
 torus('Door black inner frame',.203,.014,(.23,-.012,0),'dark',(math.pi/2,0,0))
 ob=sphere('Convex tempered glass',(.23,.022,0),(.196,.045,.196),'glass')
 grip(.421,-.075,.0);changes['washer_door_0']={'handle':[.421,-.075,0],'new_pos':[-.23,-.374,.44]}
 replacement_collisions={'washer':True,'washer_door_0':True}
GROUP=None;bpy.context.view_layer.update()
exec((R/'work/v3/export_blender.py').read_text(encoding='utf8'),globals())
(V/'reports'/f'{HOME}_detail_manifest.json').write_text(json.dumps({'bodies':selected,'changes':changes,'replace_collision':replacement_collisions},indent=2),encoding='utf8')
print('HOME_DETAILS_BUILT',HOME,len(selected),flush=True)
