"""Attach the canonical G1/Dex3 component without depending on historical scenes."""
from pathlib import Path
import xml.etree.ElementTree as E,copy,sys,json
R=Path(__file__).resolve().parents[2];key=sys.argv[1];root=E.parse(R/'scenes'/key/'scene.xml').getroot();folder=R/'source/blender_master/robots';robot=E.parse(folder/'g1_dex3.xml').getroot()
for section in ['asset','default','contact','actuator','sensor','equality']:
 for src in robot.findall(section):
  target=root.find(section)
  if target is None:target=E.SubElement(root,section)
  for c in src:target.append(copy.deepcopy(c))
spawn=json.loads((folder/'scene_spawns.json').read_text())[key]
for body in robot.find('worldbody'):
 body=copy.deepcopy(body);body.attrib.update(spawn);root.find('worldbody').append(body)
E.indent(root);E.ElementTree(root).write(R/'scenes'/key/'scene_g1.xml',encoding='utf-8',xml_declaration=True)
