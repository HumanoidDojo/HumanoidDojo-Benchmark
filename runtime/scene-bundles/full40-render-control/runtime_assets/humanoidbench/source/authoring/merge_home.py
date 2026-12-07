from pathlib import Path
import json,copy,xml.etree.ElementTree as E
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor'
def vec(v):return ' '.join(map(str,v))
for key in ['reference_apartment','three_bedroom_v10']:
 det=E.parse(V/'scenes'/(key+'_details')/'scene.xml').getroot();mf=json.loads((V/'reports'/f'{key}_detail_manifest.json').read_text())
 for fn in ['scene.xml','scene_g1.xml']:
  rt=E.parse(R/'outputs/mujoco_rebuilt/scenes'/key/fn).getroot();asset=rt.find('asset')
  for a in det.find('asset'):asset.append(copy.deepcopy(a))
  for name in mf['bodies']:
   b=rt.find('.//body[@name="'+name+'"]');nb=det.find('.//body[@name="'+name+'"]')
   for g in list(b.findall('geom')):
    if g.get('group')=='1' or (g.get('contype')=='0' and g.get('conaffinity')=='0') or name in mf['replace_collision']:b.remove(g)
   for g in nb.findall('geom'):
    if g.get('group')=='1':b.append(copy.deepcopy(g))
   if name in mf['replace_collision']:
    # Purpose-authored collisions avoid bounding the hollow front/drum as a solid block.
    def geom(suf,typ,pos,size,**kw):E.SubElement(b,'geom',name=name+'_'+suf,type=typ,pos=vec(pos),size=vec(size),group='2',mass='0',**kw)
    if name=='washer':
     E.SubElement(b,'inertial',pos='0 0 .44',mass='45',diaginertia='4 4 3')
     for x in [-.3225,.3225]:geom('side'+str(x),'box',[x,0,.44],[.0125,.33,.44])
     for z in [.025,.865]:geom('cap'+str(z),'box',[0,0,z],[.335,.33,.0125])
     geom('back','box',[0,.3175,.44],[.335,.0125,.44])
     for z in [.10,.79]:geom('front'+str(z),'box',[0,-.335,z],[.322,.02,.075])
     for x in [-.275,.275]:geom('frame'+str(x),'box',[x,-.335,.44],[.048,.02,.265])
     import math
     for i in range(24):
      a=i*2*math.pi/24;geom('drum'+str(i),'box',[.218*math.cos(a),-.065,.44+.218*math.sin(a)],[.032,.23,.009],euler=vec([0,90-a*180/math.pi,0]))
     geom('drumrear','cylinder',[0,.175,.44],[.213,.008],euler='90 0 0')
    else:
     geom('glass_collision','cylinder',[.23,0,0],[.24,.022],euler='90 0 0')
     for old in list(b.findall('inertial')):b.remove(old)
     E.SubElement(b,'inertial',pos='.23 0 0',mass='.65',diaginertia='.0095 .019 .0095')
   change=mf['changes'].get(name,{})
   if 'new_pos' in change:
    pos=change['new_pos'];pos[1]=-.385;b.set('pos',vec(pos))
   if 'handle' in change:
    x,y,z=change['handle']
    for g in list(b.findall('geom')):
     if g.get('group')=='2' and 'handle' in g.get('name',''):b.remove(g)
    E.SubElement(b,'geom',name=name+'_dex3_grip',type='capsule',fromto=vec([x,y,z-.075,x,y,z+.075]),size='.014',mass='.035',group='2')
    for zz in [z-.075,z+.075]:E.SubElement(b,'geom',type='capsule',fromto=vec([x,y,zz,x,y+.07,zz]),size='.009',mass='.005',group='2')
    for s in b.findall('site'):
     if 'handle' in s.get('name',''):s.set('pos',vec([x,y,z]))
   for j in b.findall('joint'):
    j.set('damping','.15');j.set('frictionloss','.025')
   for g in b.findall('geom'):
    if g.get('group')=='2' and g.get('mass') in ['4','6']:g.set('mass','.75')
  # Decorative plants are mounted fixtures, removing the previous persistent jitter.
  for kf in list(rt.findall('keyframe')):rt.remove(kf)
  for b in rt.findall('.//body'):
   if 'plant' in b.get('name',''):
    for j in list(b.findall('freejoint'))+list(b.findall('joint[@type="free"]')):b.remove(j)
  # Detailed RoboCasa fridge/oven remain; make door resistance appropriate for lightweight training.
  for jn,maxangle in [('oven_door_joint',84),('kitchen_base_0_door_0_joint',82)]:
   j=rt.find('.//joint[@name="'+jn+'"]')
   if j is not None:j.set('range','0 '+str(maxangle))
  for j in rt.findall('.//joint'):
   if 'g1_' not in j.get('name','') and any(s in j.get('name','') for s in ['fridge','oven']):j.set('damping','.20');j.set('frictionloss','.03')
  refs={g.get('mesh') for g in rt.findall('.//geom') if g.get('mesh')}
  for m in list(asset.findall('mesh')):
   if m.get('name') not in refs:asset.remove(m)
  E.indent(rt);E.ElementTree(rt).write(V/'scenes'/key/fn,encoding='utf-8',xml_declaration=True)
 print('MERGED',key)
