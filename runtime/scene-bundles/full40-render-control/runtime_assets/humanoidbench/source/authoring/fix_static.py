from pathlib import Path
import xml.etree.ElementTree as E
from PIL import Image
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor'
for p in (V/'textures_v3').glob('*.png'):
 im=Image.open(p)
 if im.format!='PNG':im.load();im.save(p,format='PNG')
for key in ['office','retail','factory']:
 p=V/'scenes'/key/'scene.xml';r=E.parse(p).getroot()
 for b in r.findall('.//body'):
  if b.find('inertial') is None:E.SubElement(b,'inertial',pos='0 0 0',mass='1',diaginertia='.01 .01 .01')
 ct=r.find('contact')
 if ct is None:ct=E.SubElement(r,'contact')
 else:ct.clear()
 if key=='factory':E.SubElement(ct,'exclude',body1='F07',body2='F07_hinge')
 for b in r.findall('.//body'):
  if '_wheel_' in b.get('name',''):E.SubElement(ct,'exclude',body1=b.get('name').split('_wheel_')[0],body2=b.get('name'))
 E.indent(r);E.ElementTree(r).write(p,encoding='utf-8',xml_declaration=True)
