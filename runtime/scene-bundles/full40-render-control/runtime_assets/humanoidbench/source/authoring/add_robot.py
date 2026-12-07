from pathlib import Path
import xml.etree.ElementTree as E,copy,json
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor'
src=E.parse(V/'scenes/reference_apartment/scene_g1.xml').getroot()
for key in ['office','retail','factory']:
 p=V/'scenes'/key/'scene.xml';rt=E.parse(p).getroot()
 for a in src.find('asset'):
  if a.get('name','').startswith('g1_'):rt.find('asset').append(copy.deepcopy(a))
 robot=copy.deepcopy(src.find('worldbody/body[@name="g1_pelvis"]'));robot.set('pos',{'office':'3.5 2.7 .79286375','retail':'4.6 2.7 .79286375','factory':'4.5 4 .79286375'}[key]);rt.find('worldbody').append(robot)
 for tag in ['actuator','sensor']:
  if src.find(tag) is not None:rt.append(copy.deepcopy(src.find(tag)))
 contact=E.SubElement(rt,'contact')
 for c in src.findall('contact/exclude'):
  if c.get('body1','').startswith('g1_') and c.get('body2','').startswith('g1_'):contact.append(copy.deepcopy(c))
 E.indent(rt);E.ElementTree(rt).write(p.with_name('scene_g1.xml'),encoding='utf-8',xml_declaration=True)
 print('ROBOT_ADDED',key)
