from pathlib import Path
import xml.etree.ElementTree as E,math,json
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor'
for fn in ['scene.xml','scene_g1.xml']:
 p=V/'scenes/office'/fn;r=E.parse(p).getroot();b=r.find('.//body[@name="O13"]')
 for x in list(b):
  if x.tag in ['freejoint','joint'] or (x.tag=='geom' and x.get('group')=='2'):b.remove(x)
 E.SubElement(b,'geom',name='O13_cup_floor',type='cylinder',size='.045 .003',pos='0 0 .003',group='2',mass='0')
 for i in range(24):
  a=i*2*math.pi/24;x=.041*math.cos(a);y=.041*math.sin(a)
  E.SubElement(b,'geom',name='O13_cup_wall_'+str(i),type='capsule',fromto=f'{x} {y} .008 {x} {y} .0995',size='.0055',group='2',mass='0')
 E.indent(r);E.ElementTree(r).write(p,encoding='utf-8',xml_declaration=True)
p=V/'scenes/office/interaction_catalog.json';c=json.loads(p.read_text(encoding='utf8'));c['movable']=[r for r in c['movable'] if r['id']!='O13'];c['fixed_open_containers']=[{'id':'O13','opening_diameter_m':.071,'height_m':.105,'purpose':'marker insertion'}];p.write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf8')
print('HOLLOW_PEN_CUP_FIXED')
